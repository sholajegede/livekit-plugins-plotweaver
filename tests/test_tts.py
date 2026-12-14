from __future__ import annotations

import asyncio

import pytest

from livekit.agents import APIStatusError
from livekit.plugins import plotweaver


async def _collect(stream):
    frames = []
    async for event in stream:
        frames.append(event.frame)
    return frames


def _tts(fake, **kwargs):
    state, base_url, session = fake
    return plotweaver.TTS(api_key="pw_test", base_url=base_url, http_session=session, **kwargs)


async def test_nigerian_language_streams_pcm(fake):
    state, _, _ = fake
    tts = _tts(fake, language="yo", voice="aderonke", mode="speed")
    frames = await _collect(tts.synthesize("Ẹ kú àárọ̀"))
    request = state.requests[0]
    assert request["path"] == "/v1/speech/stream"
    assert request["key"] == "pw_test"
    assert request["json"] == {
        "text": "Ẹ kú àárọ̀",
        "language": "yo",
        "normalize": True,
        "voice_id": "aderonke",
        "mode": "speed",
    }
    duration = sum(f.duration for f in frames)
    assert duration == pytest.approx(0.5, abs=0.05)
    assert all(f.sample_rate == 24_000 for f in frames)


async def test_language_name_is_normalised(fake):
    state, _, _ = fake
    await _collect(_tts(fake, language="Hausa").synthesize("Sannu"))
    assert state.requests[0]["json"]["language"] == "ha"
    assert state.requests[0]["path"] == "/v1/speech/stream"


async def test_other_african_languages_use_whole_file(fake):
    state, _, _ = fake
    frames = await _collect(_tts(fake, language="sw", fast=True).synthesize("Habari yako"))
    request = state.requests[0]
    assert request["path"] == "/v1/speech"
    assert request["json"]["fast"] is True
    assert sum(f.duration for f in frames) == pytest.approx(0.5, abs=0.05)


async def test_update_options_applies_to_next_request(fake):
    state, _, _ = fake
    tts = _tts(fake, language="yo")
    tts.update_options(language="pcm", voice="ovie")
    await _collect(tts.synthesize("How far"))
    assert state.requests[0]["json"]["language"] == "pcm"
    assert state.requests[0]["json"]["voice_id"] == "ovie"


async def test_auth_error_is_not_retried(fake):
    state, _, _ = fake
    state.tts_status = 401
    with pytest.raises(APIStatusError) as err:
        await _collect(_tts(fake).synthesize("Bawo ni"))
    assert err.value.status_code == 401
    assert err.value.retryable is False
    assert len(state.requests) == 1


async def test_rate_limit_is_retryable_and_names_the_code(fake):
    state, _, _ = fake
    state.tts_status = 429
    tts = _tts(fake)
    from livekit.agents import APIConnectOptions

    with pytest.raises(APIStatusError) as err:
        await _collect(tts.synthesize("Bawo ni", conn_options=APIConnectOptions(max_retry=0)))
    assert err.value.status_code == 429
    assert err.value.retryable is True
    assert "rate_limit_exceeded" in str(err.value)


async def test_rate_limit_waits_for_retry_after(fake):
    state, _, _ = fake
    state.tts_status = 429
    state.retry_after = "0.2"
    from livekit.agents import APIConnectOptions

    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(APIStatusError):
        await _collect(
            _tts(fake).synthesize("Bawo ni", conn_options=APIConnectOptions(max_retry=0))
        )
    assert loop.time() - started >= 0.2


async def test_mode_is_only_sent_for_nigerian_languages(fake):
    state, _, _ = fake
    await _collect(_tts(fake, language="sw", mode="speed").synthesize("Habari"))
    assert "mode" not in state.requests[0]["json"]


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("PLOTWEAVER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="PLOTWEAVER_API_KEY"):
        plotweaver.TTS()
