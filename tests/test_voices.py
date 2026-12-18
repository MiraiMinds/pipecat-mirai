"""The voice list the package warns against: every Mirai voice, and custom voices."""

import pipecat_mirai
from pipecat_mirai.tts import VOICES, is_known_voice, unknown_voice_message


def test_every_mirai_voice_is_known():
    # GET /v2/voices, 2026-12-18. `anjali` logged "is not one of ashu, neha,
    # shruti, sameer" before 0.6.3 although Mirai spoke it.
    nine = ("ankit", "anjali", "ami", "ashu", "neha", "shruti", "sameer", "munshi", "tanvi")
    assert set(VOICES) == set(nine)
    assert pipecat_mirai.VOICES == VOICES
    for voice in nine:
        assert is_known_voice(voice)


def test_custom_voice_ids_are_not_warned_about():
    assert is_known_voice("cv_01KABCDEF")
    assert is_known_voice(" anjali ")


def test_unknown_voice_still_warned():
    assert not is_known_voice("anushka")
    assert not is_known_voice("")
    assert not is_known_voice(None)
    message = unknown_voice_message("anushka")
    assert "'anushka'" in message and "anjali" in message and "sending it anyway" in message
