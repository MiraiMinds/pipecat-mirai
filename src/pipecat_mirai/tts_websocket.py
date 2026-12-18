#
# Copyright (c) 2026, Sona Labs Pvt Ltd
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Mirai text-to-speech over one WebSocket per pipeline.

``MiraiTTSService`` keeps a single socket to Mirai's
``/v1/audio/speech/stream`` open for the whole call. Text is sent as Pipecat
produces it, Mirai cuts it into sentences, synthesises the next sentence while
the current one streams, and sends the audio back on the same socket. Nothing
pays a TCP and TLS handshake after the first one.

The protocol, in short. Client: ``session.update`` (voice, model,
response_format, sample_rate, audio_transport), ``text`` {context_id, text,
flush?}, ``flush``, ``cancel``, ``close``. Server: ``session.ready`` /
``session.updated``, ``audio.start`` (the sentence, its rate and encoding),
binary audio frames, ``audio.done`` (chars billed), ``context.done`` (a flush
is fully spoken), ``context.cancelled`` (the cancel ack; nothing for that
context follows it), ``error`` and ``session.closed``. One sentence plays at a
time, so every binary frame belongs to the latest ``audio.start``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import numpy as np
import soxr
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    MetricsFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.metrics.metrics import TTSUsageMetricsData
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService, WebsocketTTSService
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.tracing.service_decorators import traced_tts
from websockets.exceptions import InvalidHandshake
from websockets.protocol import State

from pipecat_mirai._net import websocket_connect_kwargs
from pipecat_mirai.edge import EdgeRoute, edge_mode
from pipecat_mirai.pacing import DEFAULT_LEAD_SECS, ensure_output_lead
from pipecat_mirai.pool import (
    SharedHTTPClient,
    WebsocketPool,
    _retry_after,
    shared_http_client,
    take_websocket,
    websocket_pool,
)
from pipecat_mirai.tts import (
    FRAME_SECS,
    SERVER_SAMPLE_RATES,
    SOURCE_SAMPLE_RATE,
    MiraiTTSSettings,
    _check_server_rate,
    _HTTPSpeech,
    is_known_voice,
    unknown_voice_message,
)

DEFAULT_WEBSOCKET_URL = "wss://sandbox.voice.miraiminds.co/v1/audio/speech/stream"
# A socket refused with 429 (the key's request rate, or the workspace's open-socket
# limit) is retried for this long, waiting Retry-After (at most CONNECT_RETRY_WAIT
# at a time), before the call reports it: the refusal is usually a moment's
# crowding, such as many workers starting at once.
CONNECT_RETRY_SECS = 5.0
CONNECT_RETRY_WAIT = 2.0
_UNSET: Any = object()
# A capacity error is retried once when Mirai asks for a wait no longer than
# this. Longer than that, a caller would sit through the silence; it is
# reported instead.
RETRY_AFTER_LIMIT_SECS = 5.0
# Ceiling on one server message. Audio frames are a few KB; this is headroom.
MAX_MESSAGE_BYTES = 16 * 1024 * 1024

# Mirai's error codes, as Pipecat error categories. An unknown code is SERVER.
_ERROR_CATEGORIES = {
    "unauthorized": ErrorCategory.AUTHENTICATION,
    "forbidden": ErrorCategory.AUTHORIZATION,
    "invalid_request": ErrorCategory.INVALID_REQUEST,
    "model_not_found": ErrorCategory.INVALID_REQUEST,
    "insufficient_balance": ErrorCategory.QUOTA,
    "at_capacity": ErrorCategory.RATE_LIMIT,
    "rate_limited": ErrorCategory.RATE_LIMIT,
    "queue_full": ErrorCategory.RATE_LIMIT,
    "too_many_contexts": ErrorCategory.RATE_LIMIT,
    "session_closing": ErrorCategory.CONNECTIVITY,
}
_HANDSHAKE_CATEGORIES = {
    401: ErrorCategory.AUTHENTICATION,
    402: ErrorCategory.QUOTA,
    403: ErrorCategory.AUTHORIZATION,
    429: ErrorCategory.RATE_LIMIT,
}
# What to do about each, in one line.
_ADVICE = {
    "unauthorized": "Check MIRAI_API_KEY.",
    "forbidden": "The API key is revoked or not allowed this request.",
    "insufficient_balance": "The workspace is out of credit. Top it up in the Mirai console.",
    "at_capacity": "Ask Mirai to raise this workspace's concurrency limit.",
    "rate_limited": "Ask Mirai to raise the API key's request rate limit.",
    "queue_full": "Ask Mirai to raise this workspace's concurrency limit.",
    401: "Check MIRAI_API_KEY.",
    402: "The workspace is out of credit. Top it up in the Mirai console.",
    403: "The API key is revoked or not allowed this request.",
    429: "Ask Mirai to raise the API key's request rate limit.",
}
# Where the HTTP fallback cuts streamed tokens into sentences, as Mirai does.
_SENTENCE_END = re.compile(r"[.?!।॥…][\"')\]]*\s|\n")
# Endpoints already reported as unavailable (the fallback is announced once per process).
_fallback_announced: set[str] = set()


@dataclass
class _Turn:
    """One Pipecat audio context, and the Mirai context that speaks it.

    The Mirai context id is the Pipecat one, until the context has to be
    restarted (a retry, or a new socket); then it gets a fresh id so nothing
    from the old one can be mistaken for the new.
    """

    id: str
    server_id: str
    # Text sent under server_id, and how much of it Mirai has finished speaking.
    sent: str = ""
    cursor: int = 0
    # Flushes sent under server_id that have no context.done yet.
    marks: int = 0
    # Pipecat has flushed the turn: no more text is coming.
    final: bool = False
    # A retry (capacity or reconnect) has been used; there is only one.
    retried: bool = False
    # Text waiting to be sent to server_id (during a retry); None otherwise.
    held: str | None = None
    retry_task: asyncio.Task | None = None
    got_audio: bool = False

    def record_sent(self, text: str, separate: bool):
        # Sentences sent one by one are cut by Mirai one by one; keep a space
        # between them here so a resend of several isn't run together.
        if separate and self.sent and text and not self.sent[-1].isspace() and not text[0].isspace():
            self.sent += " "
        self.sent += text

    def spoken(self, sentence: str):
        """Mirai finished ``sentence``: one of its cuts of ``sent``, trimmed."""
        sentence = sentence.strip()
        at = self.sent.find(sentence, self.cursor) if sentence else -1
        if at >= 0:
            self.cursor = at + len(sentence)

    def unspoken(self, skip: str = "") -> str:
        """Text sent but not finished; past ``skip`` too, if it comes next."""
        cursor = self.cursor
        skip = skip.strip()
        if skip and (at := self.sent.find(skip, cursor)) >= 0:
            cursor = at + len(skip)
        return self.sent[cursor:].lstrip()


@dataclass
class _Sentence:
    """The sentence whose audio is streaming (the latest ``audio.start``)."""

    request_id: str | None
    server_id: str | None
    text: str
    turn: _Turn | None  # None: its audio is dropped (cancelled, or unplayable)
    resampler: Any = None
    carry: bytes = b""
    pending: bytearray = field(default_factory=bytearray)
    playing: bool = False
    pushed: int = 0


class MiraiTTSService(_HTTPSpeech, WebsocketTTSService):
    """Mirai text to speech for Pipecat: one WebSocket for the whole pipeline.

    This is the one service to use. It picks the fastest way to Mirai by
    itself: Mirai's edge next to the speech GPUs, then the API's own streaming
    endpoint, then (if WebSockets can't get through at all) HTTP. Code written
    for the HTTP ``MiraiTTSService`` of 0.4 and earlier keeps working:
    ``base_url``, ``http_client``, ``warm_connection`` and ``keep_warm_secs``
    are still accepted. ``MiraiWebsocketTTSService`` is the same class.

    The socket opens when the pipeline starts and carries every utterance.
    Sockets are opened ahead of need by a pool shared by every service in the
    process (see :mod:`pipecat_mirai.pool`), so a pipeline usually takes one
    that is already open and authenticated and starts without a handshake.
    Each socket opens on Mirai's edge, next to the speech GPUs, when Mirai
    offers one (about half the time to first byte), and on ``url`` otherwise
    (see :mod:`pipecat_mirai.edge`).
    Text goes to Mirai as Pipecat produces it: each sentence as soon as it is
    aggregated (the default), or each LLM token with
    ``text_aggregation_mode=TextAggregationMode.TOKEN``. Mirai cuts sentences
    itself and starts synthesising the next one while the current one plays,
    so there is no gap and no handshake between sentences.

    Audio is asked for at the pipeline's output rate and pushed in 40 ms
    frames after a short first-audio buffer.
    An interruption cancels the reply on the server at once and drops
    whatever of it is still arriving. A dropped connection is reopened, and
    a reply it cut short is resent once. If the streaming endpoint can't be
    reached at all (refused, not found, a proxy that doesn't pass WebSockets),
    the call speaks over Mirai's HTTP endpoint instead (``http_fallback``).
    On a phone call over a websocket transport the service also lets the
    transport send audio a little ahead of real time (``output_lead_secs``).

    Example::

        tts = MiraiTTSService(
            api_key=os.getenv("MIRAI_API_KEY"),
            settings=MiraiTTSService.Settings(voice="shruti"),
        )

    Event handlers (from Pipecat): ``on_connected``, ``on_disconnected``,
    ``on_connection_error``, ``on_tts_request``.
    """

    Settings = MiraiTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        url: str | None = None,
        base_url: str | None = None,
        voice: str | None = None,
        model: str | None = None,
        sample_rate: int | None = None,
        server_sample_rate: int | Literal["auto"] | None = "auto",
        prebuffer_secs: float = 0.15,
        keepalive_secs: float | None = 30.0,
        shared_pool: bool = True,
        output_lead_secs: float | None = DEFAULT_LEAD_SECS,
        http_fallback: bool = True,
        edge: bool | str = "auto",
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
        warm_connection: bool = True,
        keep_warm_secs: float | None | object = _UNSET,
        **kwargs,
    ):
        """Initialize the Mirai TTS service.

        Args:
            api_key: Mirai API key. Defaults to the ``MIRAI_API_KEY`` (or
                ``MIRA_API_KEY``) environment variable. Sent as an
                ``Authorization: Bearer`` header.
            url: The streaming endpoint, ``wss://<host>/v1/audio/speech/stream``.
                Defaults to Mirai's (or to ``base_url``'s, when that is given).
            base_url: The API base URL including ``/v1``, as the HTTP service
                took it (``https://<host>/v1``); the streaming endpoint is
                derived from it. ``url`` wins if both are given.
            voice: Shortcut for ``settings.voice``. Defaults to ``"neha"``.
            model: Shortcut for ``settings.model``. Defaults to ``"mira-tts"``.
            sample_rate: Output sample rate. Defaults to the pipeline's
                ``audio_out_sample_rate``.
            server_sample_rate: The PCM rate to ask Mirai for. ``"auto"`` (the
                default) asks for the output rate when Mirai serves it (8000,
                16000, 24000 or 48000 Hz) and leaves the field out otherwise.
                An ``int`` from that list asks for that rate. ``None`` leaves
                it out, so Mirai sends 48 kHz. Each sentence's ``audio.start``
                says what rate it is in, and audio is resampled locally only
                when that differs from the output rate.
            prebuffer_secs: Audio to collect before the first frame of each
                sentence is pushed, so a short first chunk followed by a
                pause doesn't start playback and then stall. ``0`` pushes a
                frame as soon as 40 ms is in hand. TTFB is still measured at
                the first byte received.
            keepalive_secs: When nothing has been sent for this long, send an
                empty ``session.update`` so Mirai doesn't close the socket as
                idle during a long pause in the call (it closes after 120 s
                without a message). ``None`` turns it off.
            shared_pool: Take a socket the process's pool opened ahead of
                need for this URL and API key when one is waiting (the
                default), and connect only when none is; the first service to
                start sets the pool going (see :mod:`pipecat_mirai.pool`). The
                socket is this pipeline's alone and is closed when it ends.
                ``False`` always connects and starts no pool.
            output_lead_secs: When the pipeline starts, let the first output
                transport after this service run up to this far ahead of real
                time, as :func:`pipecat_mirai.apply_output_lead` does (phone
                calls over Pipecat's websocket transports). ``None`` turns it
                off.
            http_fallback: If the streaming endpoint can't be reached (a
                handshake answered 404, 426 or 5xx, refused, or timed out),
                speak this call over Mirai's HTTP endpoint (``POST
                /v1/audio/speech`` on the same host) instead of failing, and
                log it once. Authentication, credit and rate-limit refusals
                are reported, not worked around. ``False`` reports them all.
            edge: ``"auto"`` (the default): open each socket on Mirai's edge,
                next to the speech GPUs, with the API key (in the header,
                never in a URL). If the edge can't be reached or isn't ready
                within 3 s, the socket opens on ``url`` as before and the edge
                is left alone for a while (60 s, doubling). ``False`` always
                uses ``url``. A ``wss://`` URL uses that edge instead.
                ``MIRAI_TTS_EDGE=off`` turns ``"auto"`` off.
            settings: Runtime-updatable settings; values here win over the
                ``voice``/``model`` shortcuts.
            http_client: An ``httpx.AsyncClient`` for the HTTP fallback, if
                you manage your own; by default the process's shared one.
            warm_connection: Accepted for code written for the HTTP service;
                the socket always opens while the pipeline starts.
            keep_warm_secs: The HTTP service's name for ``keepalive_secs``.
            **kwargs: Passed through to :class:`WebsocketTTSService`, e.g.
                ``text_aggregation_mode`` or ``reconnect_on_error``.
        """
        key = api_key or os.getenv("MIRAI_API_KEY") or os.getenv("MIRA_API_KEY")
        if not key:
            raise ValueError("Set MIRAI_API_KEY or pass api_key to MiraiTTSService.")
        _check_server_rate(server_sample_rate)
        if output_lead_secs is not None and not output_lead_secs >= 0:
            raise ValueError(f"output_lead_secs must be >= 0 or None; got {output_lead_secs!r}")
        if not prebuffer_secs >= 0:
            raise ValueError(f"prebuffer_secs must be >= 0; got {prebuffer_secs!r}")
        if keep_warm_secs is not _UNSET:
            keepalive_secs = keep_warm_secs  # type: ignore[assignment]
        if url is None:
            url = _stream_url(base_url) if base_url else DEFAULT_WEBSOCKET_URL
        if keepalive_secs is not None and not keepalive_secs > 0:
            raise ValueError(f"keepalive_secs must be > 0 or None; got {keepalive_secs!r}")
        if not url.startswith(("ws://", "wss://")):
            raise ValueError(f"url must be a ws:// or wss:// URL; got {url!r}")
        mode = edge_mode(edge)

        default_settings = self.Settings(model="mira-tts", voice="neha", language=None)
        if voice is not None:
            default_settings.voice = voice
        if model is not None:
            default_settings.model = model
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )
        self._url = url
        self._headers = {"Authorization": f"Bearer {key}"}
        self._server_rate_option = server_sample_rate
        self._prebuffer_secs = float(prebuffer_secs)
        self._keepalive_secs = keepalive_secs
        self._shared_pool = shared_pool
        self._output_lead_secs = output_lead_secs
        self._http_fallback = http_fallback
        self._own_http_client = http_client
        self._pool: WebsocketPool | None = None
        # The HTTP fallback: the same host's speech endpoint, and why it is in use (None: it isn't).
        self._init_http_speech()
        self._http_base = _http_base(url)
        self._speech_url = self._http_base + "/audio/speech"
        self._edge = EdgeRoute(url, self._headers, mode, self._http_base) if mode else None
        self._shared_http: SharedHTTPClient | None = None
        self._fallback: str | None = None
        self._fallback_text: dict[str, str] = {}
        self._frame_bytes = 2
        self._prebuffer_bytes = 0

        self._receive_task: asyncio.Task | None = None
        self._keepalive_task: asyncio.Task | None = None
        self._connect_lock = asyncio.Lock()
        self._last_sent = time.monotonic()
        self._idle_timeout_secs: float | None = None

        # Pipecat context id -> turn, and Mirai context id -> turn.
        self._turns: dict[str, _Turn] = {}
        self._by_server: dict[str, _Turn] = {}
        # Mirai context ids used so far (never reused), and those cancelled
        # whose context.cancelled hasn't arrived.
        self._used_ids: set[str] = set()
        self._cancelled: set[str] = set()
        self._sentence: _Sentence | None = None

        self.last_error: str | None = None
        # The rate of the PCM Mirai sent for the latest sentence (audio.start).
        self.last_server_sample_rate: int | None = None
        # The socket's session id (``ttsws_...``), from session.ready.
        self.session_id: str | None = None
        # Where the latest socket was connected: the edge's URL, or ``url``.
        self.connected_url: str | None = None

    def can_generate_metrics(self) -> bool:
        """Mirai TTS reports TTFB and usage metrics."""
        return True

    # Mirai bills each sentence and says how much in audio.done; that is the
    # usage reported. Pipecat's own count (the length of the text it sent) is
    # skipped: in sentence mode through this method, and in token mode, where
    # Pipecat reports the turn's accumulated `_streamed_text` directly, by
    # keeping that accumulator empty.
    async def start_tts_usage_metrics(self, text: str):
        """Usage is reported from Mirai's ``audio.done`` instead."""

    @property
    def _streamed_text(self) -> str:
        return ""

    @_streamed_text.setter
    def _streamed_text(self, value: str):
        pass

    # ---------- lifecycle ----------

    async def start(self, frame: StartFrame):
        """Start the service and open the socket."""
        await super().start(frame)
        rate = self.sample_rate
        self._frame_bytes = max(1, round(rate * FRAME_SECS)) * 2
        self._prebuffer_bytes = round(rate * self._prebuffer_secs) * 2
        if not is_known_voice(self._settings.voice):
            logger.warning(f"{self}: {unknown_voice_message(self._settings.voice)}")
        requested = self._requested_server_rate()
        asked = f"{requested} Hz" if requested else f"its default {SOURCE_SAMPLE_RATE} Hz"
        logger.debug(f"{self}: asking Mirai for {asked} PCM; output {rate} Hz")
        ensure_output_lead(self, self._output_lead_secs)
        if self._shared_pool and self._pool is None:
            self._pool = websocket_pool(self._url, self._headers, MAX_MESSAGE_BYTES, edge=self._edge)
            self._pool.hold(self)  # the first one sets the pool going
        await self._connect()

    def _requested_server_rate(self) -> int | None:
        if self._server_rate_option == "auto":
            return self.sample_rate if self.sample_rate in SERVER_SAMPLE_RATES else None
        return self._server_rate_option

    def _session_update(self) -> dict:
        msg = {
            "type": "session.update",
            "voice": self._settings.voice,
            "model": self._settings.model,
            "response_format": "pcm",
            "audio_transport": "binary",
        }
        rate = self._requested_server_rate()
        if rate is not None:
            msg["sample_rate"] = rate
        return msg

    async def _connect(self):
        await super()._connect()
        if self._fallback:
            return
        try:
            await self._connect_websocket()
        except Exception as exc:
            if self._can_fall_back(exc):
                self._fall_back(exc)
                return
            await self._report_connect_failure(exc)
        if self._websocket is not None:
            task = self._receive_task
            if (
                task is not None
                and task is not asyncio.current_task()
                and not task.done()
                and self._reconnect_in_progress
                and self._is_open()
            ):
                # The receive task is sleeping out a reconnect backoff, but the
                # socket is up again: read it now, not in a few seconds.
                await self.cancel_task(task)
                self._receive_task = None
            if self._receive_task is None or self._receive_task.done():
                self._receive_task = self.create_task(
                    self._receive_task_handler(self._report_error), name="receive"
                )
            if self._keepalive_secs and (self._keepalive_task is None or self._keepalive_task.done()):
                self._keepalive_task = self.create_task(self._keepalive_task_handler(), name="keepalive")

    async def _disconnect(self):
        await super()._disconnect()
        self._closing = True
        for name in ("_keepalive_task", "_receive_task"):
            task = getattr(self, name)
            setattr(self, name, None)
            if task is not None and task is not asyncio.current_task() and not task.done():
                await self.cancel_task(task)
        await self._close_streams()
        await self._disconnect_websocket()
        self._release_shared()

    async def cleanup(self):
        """Release resources at pipeline teardown."""
        try:
            await super().cleanup()
        finally:
            self._release_shared()

    def _release_shared(self):
        if self._pool is not None:
            pool, self._pool = self._pool, None
            pool.release(self)
        if self._shared_http is not None:
            shared, self._shared_http = self._shared_http, None
            shared.release(self)

    # ---------- HTTP fallback ----------

    def _can_fall_back(self, exc: Exception, *, transient: bool = True) -> bool:
        """Whether ``exc`` says the streaming endpoint itself is unavailable.

        Definitive: the endpoint isn't there or doesn't speak WebSocket (404,
        405, 426, a broken handshake). Transient, counted only with
        ``transient``: a 5xx, a refused connection, a timeout.
        """
        if not self._http_fallback:
            return False
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            return status in (404, 405, 426) or (transient and status >= 500)
        if isinstance(exc, InvalidHandshake):
            return True
        return transient and isinstance(exc, OSError | TimeoutError)

    def _fall_back(self, exc: Exception):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        self._fallback = f"HTTP {status}" if status else repr(exc)
        message = (
            f"{self}: Mirai's streaming endpoint {self._url} is unavailable ({self._fallback}); "
            f"speaking over {self._speech_url} instead. Calls work as before, with a TCP and TLS "
            f"handshake now and then; set http_fallback=False to fail instead."
        )
        if self._url in _fallback_announced:
            logger.debug(message)
        else:
            _fallback_announced.add(self._url)
            logger.warning(message)

    def _client(self):
        if self._own_http_client is not None:
            return self._own_http_client
        if self._shared_http is None or self._shared_http.closed:
            if self._shared_http is not None:
                self._shared_http.release(self)
            self._shared_http = shared_http_client(self._http_base)
            self._shared_http.hold(self, warm=True, headers=self._headers)
        return self._shared_http.client

    def _after_cut(self):
        if self._shared_http is not None:
            self._shared_http.nudge()

    async def _count_http_usage(self, text: str):
        await TTSService.start_tts_usage_metrics(self, text)

    async def _speak_over_http(self, text: str, context_id: str):
        """Speak ``text`` over HTTP into the audio context, as the socket would."""
        async for frame in self._speak_http(text, context_id, self._count_http_usage):
            if not self.audio_context_available(context_id):
                return  # interrupted
            await self.append_to_audio_context(context_id, frame)

    async def _fallback_tts(self, text: str, context_id: str):
        if not self._is_streaming_tokens:
            await self._speak_over_http(text, context_id)
            return
        # Tokens: cut sentences here, as Mirai's stream would; flush_audio speaks the rest.
        pending = self._fallback_text.get(context_id, "") + text
        while match := _SENTENCE_END.search(pending):
            sentence, pending = pending[: match.end()], pending[match.end() :]
            if sentence.strip():
                await self._speak_over_http(sentence, context_id)
        self._fallback_text[context_id] = pending

    async def _connect_websocket(self):
        """Open the socket and set up the session. Raises if it can't."""
        async with self._connect_lock:
            if self._is_open():
                return
            if self._websocket is not None:
                # The socket died and this noticed before the receive task did:
                # settle what was on it, so it is resent below.
                dead, self._websocket = self._websocket, None
                await self._abandon_turns(intentional=False)
                await _close_quietly(dead)
            pooled = (
                await take_websocket(self._url, self._headers, edge=self._edge) if self._shared_pool else None
            )
            on_edge = None
            if pooled is None and self._edge is not None:
                on_edge = await self._edge.open(self._connect_to)
            if pooled is not None:
                # Already open and authenticated; nothing else has used it.
                # The session.update below sets this pipeline's voice and rate.
                logger.debug(f"{self}: using waiting socket {pooled.session_id} to {pooled.url or self._url}")
                self._websocket = pooled.websocket
                self.session_id = pooled.session_id
                self.connected_url = pooled.url or self._url
                if pooled.idle_timeout_secs:
                    self._idle_timeout_secs = pooled.idle_timeout_secs
            elif on_edge is not None:
                logger.debug(f"{self}: connected to the edge {on_edge.url}")
                self._websocket = on_edge.websocket
                self.connected_url = on_edge.url
                await self._on_event(on_edge.ready)  # its session id and limits
            else:
                logger.debug(f"{self}: connecting to {self._url}")
                self._websocket = await self._connect_gateway()
                self.connected_url = self._url
            self._cancelled.clear()
            self._sentence = None
            await self._send(self._session_update())
            await self._call_event_handler("on_connected")
        # Replies a dropped socket cut short go out on the new one.
        for turn in list(self._turns.values()):
            if turn.held is not None and turn.retry_task is None:
                await self._send_held(turn)

    async def _connect_gateway(self):
        """Open ``url``, waiting out a 429 for up to ``CONNECT_RETRY_SECS``."""
        deadline = time.monotonic() + CONNECT_RETRY_SECS
        while True:
            extra = await asyncio.wait_for(websocket_connect_kwargs(self._url), 10.0)
            try:
                return await self._connect_to(self._url, self._headers, extra)
            except Exception as exc:
                sock = extra.get("sock")
                if sock is not None:
                    sock.close()
                response = getattr(exc, "response", None)
                if getattr(response, "status_code", None) != 429:
                    raise
                wait = min(CONNECT_RETRY_WAIT, _retry_after(response, 1.0))
                if time.monotonic() + wait > deadline:
                    raise
                logger.debug(f"{self}: Mirai answered 429 to the socket; trying again in {wait:g} s")
                await asyncio.sleep(wait)

    async def _connect_to(self, url: str, headers: dict[str, str], extra: dict[str, Any]):
        return await self._websocket_connect(
            url, additional_headers=headers, max_size=MAX_MESSAGE_BYTES, **extra
        )

    async def _reconnect_websocket(self, attempt_number: int) -> bool:
        if self._fallback or self._is_open():
            return True  # already reopened (by run_tts) while this waited to retry
        try:
            return await super()._reconnect_websocket(attempt_number)
        except Exception as exc:
            # Mid-call: a 5xx or refused connection may be a restart, so
            # Pipecat's reconnect gets a second try before the call moves to HTTP.
            if not self._can_fall_back(exc, transient=attempt_number >= 2):
                raise
            self._fall_back(exc)  # the endpoint is gone: carry on over HTTP
            return True

    # Pipecat 1.13 and later end every audio context when a socket is replaced
    # (``WebsocketTTSService._close_connection_contexts``, on a reconnect and on
    # a disconnect), and move the turn to a new context id, on the view that a
    # provider can't resume a context on a new socket. This service does resume
    # it: ``_abandon_turns`` resends the rest of a reply a drop cut short, once,
    # under a fresh Mirai context id but into the same Pipecat audio context,
    # and ends each context itself (``_maybe_complete``). Letting Pipecat end
    # the context first would drop that resend, so the reply was lost
    # ("completed with no audio"). Before 1.13 nothing calls this.
    async def _close_connection_contexts(self):
        """Leave the audio contexts open: the service settles them itself."""

    # Pipecat 1.19 holds back a handshake after failed ones, counting every
    # attempt the service makes, and after four in a row reports the service
    # unusable. This service has its own policy for each refusal: the edge is
    # left alone for a while and the call opens on ``url``, a 429 is retried for
    # ``CONNECT_RETRY_SECS``, an unreachable endpoint moves the call to HTTP,
    # and the rest are reported once, in Mirai's words. Counting the edge's
    # refusal against the gateway (or each 429) would stop the very attempt
    # that policy makes, so handshakes are neither held back nor counted here,
    # as before 1.19.
    def _check_connect_allowed(self):
        """Every handshake this service asks for is made."""

    async def _record_connect_failure(self, error: Exception):
        """A failed handshake is handled where it is made (see above)."""

    async def _disconnect_websocket(self):
        websocket = self._websocket
        await self._abandon_turns(intentional=self._disconnecting)
        if websocket is None:
            return
        # A plain close: Mirai drops (and doesn't bill) anything unsent. The
        # reference is dropped after the close: Pipecat 1.16 and later abort a
        # socket that is replaced while still open, which would skip it.
        await _close_quietly(websocket)
        if self._websocket is websocket:
            self._websocket = None
        logger.debug(f"{self}: disconnected from Mirai")
        await self._call_event_handler("on_disconnected")

    async def _report_connect_failure(self, exc: Exception):
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if status is not None:
            message = f"Mirai TTS refused the WebSocket: HTTP {status}"
            detail = _error_detail(getattr(response, "body", None))
            if detail:
                message += f": {detail}"
            request_id = getattr(response, "headers", {}).get("x-request-id")
            if request_id:
                message += f" [request {request_id}]"
            if status in _ADVICE:
                message += f". {_ADVICE[status]}"
            category = _HANDSHAKE_CATEGORIES.get(status, ErrorCategory.CONNECTIVITY)
        else:
            message = f"Mirai TTS could not connect to {self._url}: {exc}"
            category = ErrorCategory.CONNECTIVITY
        self.last_error = message
        await self.push_error(error_msg=message, exception=exc, category=category)
        await self._call_event_handler("on_connection_error", message)

    def _is_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    def _get_websocket(self):
        if self._websocket is None:
            raise ConnectionError("not connected to Mirai")
        return self._websocket

    async def _send(self, msg: dict):
        websocket = self._websocket
        if websocket is None or websocket.state is not State.OPEN:
            raise ConnectionError("not connected to Mirai")
        await websocket.send(json.dumps(msg, ensure_ascii=False))
        self._last_sent = time.monotonic()

    async def _keepalive_task_handler(self):
        """Keep an idle socket from being closed by Mirai's idle timeout."""
        while True:
            interval = self._keepalive_secs
            if self._idle_timeout_secs:
                interval = min(interval, self._idle_timeout_secs / 2)
            await asyncio.sleep(max(0.05, self._last_sent + interval - time.monotonic()))
            if time.monotonic() - self._last_sent < interval or not self._is_open():
                continue
            try:
                # Changes nothing; any message resets the server's idle clock.
                await self._send({"type": "session.update"})
            except Exception as exc:
                logger.debug(f"{self}: keepalive failed: {exc!r}")

    # ---------- sending text ----------

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Send ``text`` for ``context_id``; its audio arrives on the receive task."""
        if not self._fallback and not self._is_open():
            await self._connect()
            if not self._fallback and not self._is_open():
                yield ErrorFrame(error=self.last_error or "Mirai TTS: not connected")
                return
        if self._fallback:
            await self._fallback_tts(text, context_id)
            yield None
            return
        turn = self._turns.get(context_id)
        if turn is None:
            self.last_error = None
            turn = _Turn(id=context_id, server_id=self._new_server_id(context_id))
            self._turns[context_id] = turn
            self._by_server[turn.server_id] = turn
        if turn.held is not None:  # a retry is pending: it sends this too
            turn.held += text
            yield None
            return
        flush = not self._is_streaming_tokens
        msg = {"type": "text", "context_id": turn.server_id, "text": text}
        if flush:
            msg["flush"] = True
            turn.marks += 1
        turn.record_sent(text, separate=flush)
        try:
            await self._send(msg)
        except Exception as exc:
            # The socket died under us. Reconnecting settles this turn (the
            # text just recorded is resent once, with the rest of the reply).
            logger.warning(f"{self}: could not send text ({exc!r}); reconnecting")
            await self._connect()
            if not self._is_open():
                yield ErrorFrame(error=self.last_error or f"Mirai TTS: could not send text: {exc}")
                return
        yield None

    async def flush_audio(self, context_id: str | None = None):
        """Pipecat has sent the whole turn: ask Mirai to speak what's left."""
        context_id = context_id or self.get_active_audio_context_id()
        if not context_id:
            return
        if self._fallback and context_id not in self._turns:
            rest = self._fallback_text.pop(context_id, "")
            if rest.strip() and self.audio_context_available(context_id):
                await self._speak_over_http(rest, context_id)
            if self.audio_context_available(context_id):
                await self.remove_audio_context(context_id)
            return
        turn = self._turns.get(context_id)
        if turn is None:
            # Nothing reached Mirai for it (a send failed): end it now rather
            # than leave Pipecat waiting out its stop timeout.
            if self.audio_context_available(context_id):
                await self.remove_audio_context(context_id)
            return
        turn.final = True
        if turn.held is not None:
            return  # the retry flushes
        if self._is_streaming_tokens:
            turn.marks += 1
            try:
                await self._send({"type": "flush", "context_id": turn.server_id})
            except Exception as exc:
                logger.warning(f"{self}: could not flush context {turn.id} ({exc!r}); reconnecting")
                await self._connect()  # resends the rest of the turn, flushed
                return
        await self._maybe_complete(turn)

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta; a new voice or model applies from the next sentence."""
        changed = await super()._update_settings(delta)
        if changed.keys() & {"voice", "model"}:
            if not is_known_voice(self._settings.voice):
                logger.warning(f"{self}: {unknown_voice_message(self._settings.voice)}")
            if self._is_open():
                try:
                    await self._send(self._session_update())
                except Exception as exc:
                    logger.warning(f"{self}: could not update the session: {exc!r}")
        return changed

    def _new_server_id(self, context_id: str) -> str:
        server_id, n = context_id, 0
        while server_id in self._used_ids:
            n += 1
            server_id = f"{context_id}#{n}"
        self._used_ids.add(server_id)
        return server_id

    def _restart(self, turn: _Turn):
        """Move ``turn`` to a fresh Mirai context; the old one is forgotten."""
        self._by_server.pop(turn.server_id, None)
        turn.server_id = self._new_server_id(turn.id)
        turn.sent, turn.cursor, turn.marks = "", 0, 0
        self._by_server[turn.server_id] = turn

    async def _send_held(self, turn: _Turn):
        """Send the text a retry held back, flushed if the turn is over."""
        text, turn.held = turn.held or "", None
        if not self._is_current(turn):
            await self._forget(turn)
            return
        flush = turn.final or not self._is_streaming_tokens
        if text.strip():
            msg = {"type": "text", "context_id": turn.server_id, "text": text}
            if flush:
                msg["flush"] = True
                turn.marks += 1
            turn.record_sent(text, separate=False)
            try:
                await self._send(msg)
            except Exception as exc:
                logger.warning(f"{self}: could not resend context {turn.id}: {exc!r}")
                if flush:
                    turn.marks -= 1
                return
        await self._maybe_complete(turn)

    def _is_current(self, turn: _Turn) -> bool:
        return self._turns.get(turn.id) is turn and self.audio_context_available(turn.id)

    async def _maybe_complete(self, turn: _Turn):
        """End the Pipecat audio context once Mirai has spoken all of the turn."""
        if not turn.final or turn.marks > 0 or turn.held is not None:
            return
        await self._forget(turn)
        if self.audio_context_available(turn.id):
            await self.remove_audio_context(turn.id)

    async def _forget(self, turn: _Turn):
        if self._turns.get(turn.id) is turn:
            del self._turns[turn.id]
        if self._by_server.get(turn.server_id) is turn:
            del self._by_server[turn.server_id]
        task, turn.retry_task = turn.retry_task, None
        if task is not None and task is not asyncio.current_task() and not task.done():
            await self.cancel_task(task)

    # ---------- interruptions ----------

    async def _handle_interruption(self, frame: InterruptionFrame, direction: FrameDirection):
        self._interruptions += 1  # what the HTTP fallback is speaking stops here
        self._fallback_text.clear()
        cut_short = list(self._streams)
        await super()._handle_interruption(frame, direction)
        for response in cut_short:
            await response.aclose()
        # Contexts Pipecat no longer tracks (one that timed out between
        # sentences, say) may still have text at Mirai: cancel those too.
        for turn in list(self._turns.values()):
            await self._cancel_turn(turn)

    async def on_audio_context_interrupted(self, context_id: str):
        """Cancel the interrupted context on the server."""
        turn = self._turns.get(context_id)
        if turn is not None:
            await self._cancel_turn(turn)
        await super().on_audio_context_interrupted(context_id)

    async def _cancel_turn(self, turn: _Turn):
        server_id = turn.server_id
        sent_something = bool(turn.sent) or turn.marks > 0
        await self._forget(turn)
        if self._sentence is not None and self._sentence.turn is turn:
            self._sentence.turn = None  # the rest of its audio is dropped
        if not turn.got_audio:
            await self.cancel_ttfb_metrics()
        if not sent_something:
            return
        # Everything for this context is dropped until Mirai acknowledges.
        self._cancelled.add(server_id)
        try:
            await self._send({"type": "cancel", "context_id": server_id})
        except Exception as exc:
            self._cancelled.discard(server_id)  # that socket is gone, and its audio with it
            logger.debug(f"{self}: could not cancel context {server_id}: {exc!r}")

    # ---------- receiving ----------

    async def _receive_messages(self):
        if self._fallback:
            await asyncio.Event().wait()  # nothing to read: the call is on HTTP now
        async for message in self._get_websocket():
            if isinstance(message, bytes):
                await self._on_audio(message)
                continue
            try:
                event = json.loads(message)
            except ValueError:
                logger.warning(f"{self}: ignoring a message that is not JSON: {message[:200]!r}")
                continue
            if isinstance(event, dict):
                await self._on_event(event)

    async def _on_event(self, event: dict):
        kind = event.get("type")
        context_id = event.get("context_id")
        if kind == "audio.start":
            await self._on_audio_start(event)
        elif kind == "audio.chunk":
            await self._on_audio(base64.b64decode(event.get("data") or ""))
        elif kind == "audio.done":
            await self._on_audio_done(event)
        elif kind == "context.done":
            turn = None if context_id in self._cancelled else self._by_server.get(context_id)
            if turn is not None:
                turn.marks = max(0, turn.marks - 1)
                await self._maybe_complete(turn)
        elif kind == "context.cancelled":
            self._cancelled.discard(context_id)
        elif kind == "error":
            await self._on_error(event)
        elif kind in ("session.ready", "session.updated"):
            self.session_id = event.get("session_id") or self.session_id
            idle = (event.get("limits") or {}).get("idle_timeout_secs")
            if isinstance(idle, int | float) and idle > 0:
                self._idle_timeout_secs = float(idle)
            logger.debug(
                f"{self}: {kind} {self.session_id}: voice {event.get('voice')}, "
                f"{event.get('response_format')} {event.get('sample_rate')} Hz"
            )
        elif kind == "session.closed":
            logger.debug(f"{self}: Mirai is closing the session ({event.get('reason')})")
        else:
            logger.debug(f"{self}: ignoring Mirai event {kind!r}")

    async def _on_audio_start(self, event: dict):
        server_id = event.get("context_id")
        turn = None if server_id in self._cancelled else self._by_server.get(server_id)
        sentence = _Sentence(
            request_id=event.get("request_id"), server_id=server_id, text=event.get("text") or "", turn=turn
        )
        self._sentence = sentence
        if turn is None:
            return
        encoding = str(event.get("encoding") or "pcm_s16le").lower()
        try:
            rate = int(event.get("sample_rate") or SOURCE_SAMPLE_RATE)
        except (TypeError, ValueError):
            rate = 0
        if encoding != "pcm_s16le" or rate <= 0:
            sentence.turn = None
            await self._report(
                f"Mirai TTS sent {encoding} audio at {event.get('sample_rate')!r} Hz; expected pcm_s16le",
                ErrorCategory.SERVER,
            )
            return
        if rate != self.sample_rate:
            sentence.resampler = soxr.ResampleStream(rate, self.sample_rate, 1, dtype="int16", quality="HQ")
        if rate != self.last_server_sample_rate:
            resampling = f", resampling to {self.sample_rate} Hz" if sentence.resampler else ""
            logger.debug(f"{self}: Mirai sent {rate} Hz PCM{resampling}")
        self.last_server_sample_rate = rate

    async def _on_audio(self, data: bytes):
        sentence = self._sentence
        if sentence is None or sentence.turn is None:
            return  # cancelled, or not ours: never pushed
        # Mirai sends whole samples, but be safe if a frame ever ends mid-sample.
        data = sentence.carry + data
        end = len(data) - len(data) % 2
        sentence.carry, data = data[end:], data[:end]
        if not data:
            return
        turn = sentence.turn
        if not turn.got_audio:
            turn.got_audio = True
            await self.stop_ttfb_metrics()  # TTFB = first audio byte received
        if sentence.resampler is not None:
            data = sentence.resampler.resample_chunk(np.frombuffer(data, dtype="<i2")).tobytes()
        sentence.pending += data
        if not sentence.playing:
            if len(sentence.pending) < self._prebuffer_bytes:
                return
            sentence.playing = True
        await self._push_audio(sentence, last=False)

    async def _push_audio(self, sentence: _Sentence, *, last: bool):
        """Push whole 40 ms frames (and, at the end, the remainder)."""
        size = self._frame_bytes
        pending = sentence.pending
        end = len(pending) if last else len(pending) - len(pending) % size
        for offset in range(0, end, size):
            turn = sentence.turn
            if turn is None:
                return
            audio = bytes(pending[offset : offset + size])
            await self.append_to_audio_context(
                turn.id, TTSAudioRawFrame(audio, self.sample_rate, 1, context_id=turn.id)
            )
            sentence.pushed += len(audio)
        del pending[:end]

    async def _on_audio_done(self, event: dict):
        sentence = self._sentence
        request_id = event.get("request_id")
        if sentence is not None and (request_id is None or sentence.request_id == request_id):
            self._sentence = None
            turn = sentence.turn
            if turn is not None:
                if sentence.carry:
                    logger.warning(f"{self}: Mirai's audio ended with half a sample; dropped it")
                if sentence.resampler is not None:
                    tail = sentence.resampler.resample_chunk(np.empty(0, dtype=np.int16), last=True)
                    sentence.pending += tail.tobytes()
                await self._push_audio(sentence, last=True)
                if sentence.server_id == turn.server_id:
                    turn.spoken(sentence.text)
        # Billed whether or not it was heard: report it either way.
        chars = event.get("chars_billed")
        if isinstance(chars, int) and chars > 0:
            await self._report_usage(chars)

    async def _report_usage(self, chars: int):
        if not (self.can_generate_metrics() and self.usage_metrics_enabled):
            return
        logger.debug(f"{self.name} usage characters: {chars}")
        data = TTSUsageMetricsData(processor=self.name, model=self._settings.model, value=chars)
        await self.push_frame(MetricsFrame(data=[data]))

    async def _on_error(self, event: dict):
        code = str(event.get("code") or "error")
        message = str(event.get("message") or "")
        server_id = event.get("context_id")
        request_id = event.get("request_id")
        sentence = self._sentence
        if sentence is not None and request_id and sentence.request_id == request_id:
            self._sentence = None  # that sentence is over; what's buffered of it is dropped
        if server_id and server_id in self._cancelled:
            return  # about a context already cancelled
        turn = self._by_server.get(server_id) if server_id else None
        retry_after = event.get("retry_after_secs") or 0
        if (
            turn is not None
            and isinstance(retry_after, int | float)
            and 0 < retry_after <= RETRY_AFTER_LIMIT_SECS
            and not turn.retried
            and self._is_current(turn)
        ):
            await self._retry_later(turn, float(retry_after), code, message)
            return
        where = f" (context {turn.id})" if turn is not None else ""
        ids = ", ".join(
            f"{name} {value}"
            for name, value in (("session", self.session_id), ("request", request_id))
            if value
        )
        advice = f". {_ADVICE[code]}" if code in _ADVICE else ""
        await self._report(
            f"Mirai TTS error {code}: {message}{where}{f' [{ids}]' if ids else ''}{advice}",
            _ERROR_CATEGORIES.get(code, ErrorCategory.SERVER),
        )
        # The socket stays open and Mirai goes on with the next sentence; the
        # context's flush is still answered with context.done.

    async def _retry_later(self, turn: _Turn, delay: float, code: str, message: str):
        """Cancel what's left of ``turn`` and send it again after ``delay``.

        Mirai goes on to the next sentence after a refused one; cancelling
        keeps it from playing the rest of the reply with a sentence missing.
        """
        turn.retried = True
        old = turn.server_id
        turn.held = turn.unspoken()
        self._restart(turn)
        logger.warning(f"{self}: Mirai {code} ({message}); resending context {turn.id} in {delay:g} s")
        self._cancelled.add(old)
        try:
            await self._send({"type": "cancel", "context_id": old})
        except Exception:
            self._cancelled.discard(old)
        turn.retry_task = self.create_task(self._retry_after(turn, delay), name="retry")

    async def _retry_after(self, turn: _Turn, delay: float):
        deadline = time.monotonic() + delay
        while (left := deadline - time.monotonic()) > 0:
            self._keep_context_open(turn.id)
            await asyncio.sleep(min(left, 1.0))
        turn.retry_task = None
        if self._turns.get(turn.id) is not turn:
            return
        if self._is_open():
            await self._send_held(turn)
        else:
            await self._connect()  # sends it once the socket is up

    def _keep_context_open(self, context_id: str):
        # Pipecat ends an audio context that gets no frame for its stop
        # timeout (3 s); a retry may wait about that long.
        refresh = getattr(self, "_refresh_audio_context", None)
        if refresh is not None and self.audio_context_available(context_id):
            refresh(context_id)

    async def _abandon_turns(self, *, intentional: bool):
        """The socket is gone: settle every turn that was using it.

        On a drop, a turn that still has unspoken text is resent once on the
        next socket, from the first sentence the caller hasn't started
        hearing. A second loss, or a turn no longer current, is reported.
        """
        sentence, self._sentence = self._sentence, None
        self._cancelled.clear()
        for turn in list(self._turns.values()):
            if intentional:
                await self._forget(turn)
                continue
            if turn.held is not None:
                continue  # already waiting to be resent
            heard = (
                sentence.text if sentence is not None and sentence.turn is turn and sentence.pushed else ""
            )
            rest = turn.unspoken(skip=heard)
            outstanding = bool(rest.strip()) or turn.marks > 0
            self._restart(turn)
            if not outstanding:
                await self._maybe_complete(turn)
            elif not turn.retried and self._is_current(turn):
                turn.retried = True
                turn.held = rest
                logger.warning(f"{self}: connection lost; resending the rest of context {turn.id}")
            else:
                await self._report(
                    f"Mirai TTS connection lost; the rest of context {turn.id} was not spoken",
                    ErrorCategory.CONNECTIVITY,
                )
                await self._maybe_complete(turn)

    async def _report(self, message: str, category: ErrorCategory):
        self.last_error = message
        await self.push_error(error_msg=message, category=category)


async def _close_quietly(websocket):
    try:
        await websocket.close()
    except Exception as exc:
        logger.debug(f"error closing a Mirai socket: {exc!r}")


def _http_base(url: str) -> str:
    """``wss://host/v1/audio/speech/stream`` -> ``https://host/v1``."""
    for ws, http in (("wss://", "https://"), ("ws://", "http://")):
        if url.startswith(ws):
            url = http + url[len(ws) :]
    return re.sub(r"/audio/speech/stream/?$", "", url.rstrip("/"))


def _error_detail(body: Any) -> str | None:
    """The ``error.message`` of a JSON error body, if there is one."""
    try:
        detail = json.loads(body).get("error", {}).get("message")
    except (TypeError, ValueError, AttributeError):
        return None
    return detail[:500] if isinstance(detail, str) else None


def _stream_url(base: str) -> str:
    """``https://host/v1`` -> ``wss://host/v1/audio/speech/stream``."""
    base = base.rstrip("/")
    for http, ws in (("https://", "wss://"), ("http://", "ws://")):
        if base.startswith(http):
            return ws + base[len(http) :] + "/audio/speech/stream"
    return base + "/audio/speech/stream"


# The name this service had in 0.3 and 0.4; the same class.
MiraiWebsocketTTSService = MiraiTTSService
