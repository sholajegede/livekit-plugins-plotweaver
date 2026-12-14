from __future__ import annotations

import asyncio

import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError, stt
from livekit.plugins import plotweaver

SR = 16_000


def frame(seconds: float) -> rtc.AudioFrame:
    samples = int(seconds * SR)
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples, sample_rate=SR, num_channels=1, samples_per_channel=samples
    )


def _stt(fake, **kwargs):
    _, base_url, session = fake
    return plotweaver.STT(api_key="pw_test", base_url=base_url, http_session=session, **kwargs)


async def _run_stream(stream, seconds: float = 1.0):
    stream.push_frame(frame(seconds))
    stream.end_input()
    events = []

    async def collect():
        async for event in stream:
            events.append(event)

    await asyncio.wait_for(collect(), timeout=10)
    return events


async def test_stream_emits_partial_final_and_language(fake):
    state, _, _ = fake
    state.ws_script = [
        {
            "after_audio": 3200,
            "send": [
                {"event": "speech_started", "utterance_id": 1, "start_s": 0.1},
                {"event": "partial", "text": "Ẹ kú", "utterance_id": 1},
            ],
        },
        {
            "send": [
                {
                    "event": "final",
                    "text": "Ẹ kú àárọ̀ everyone",
                    "utterance_id": 1,
                    "start_s": 0.1,
                    "end_s": 0.9,
                    "language": "yo",
                    "languages": ["yo", "en"],
                },
            ],
        },
    ]
    events = await _run_stream(_stt(fake, endpoint_ms=500, domain="medical").stream())
    kinds = [e.type for e in events]
    assert kinds[:4] == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    final = events[2].alternatives[0]
    assert final.text == "Ẹ kú àárọ̀ everyone"
    assert final.language == "yo"
    assert [str(code) for code in final.source_languages] == ["yo", "en"]
    assert final.start_time == pytest.approx(0.1)
    usage = [e for e in events if e.type == stt.SpeechEventType.RECOGNITION_USAGE]
    assert usage and usage[0].recognition_usage.audio_duration == pytest.approx(1.0, abs=0.05)
    assert state.ws_query["sample_rate"] == "16000"
    assert state.ws_query["encoding"] == "pcm_s16le"
    assert state.ws_query["endpoint_ms"] == "500"
    assert state.ws_query["domain"] == "medical"
    assert state.requests[0]["key"] == "pw_test"


async def test_audio_is_sent_in_50ms_frames(fake):
    state, _, _ = fake
    await _run_stream(_stt(fake).stream(), seconds=0.5)
    sizes = [n for kind, n in (m for m in state.ws_messages if isinstance(m, tuple))]
    assert sizes and all(n == SR // 20 * 2 for n in sizes)
    assert sum(sizes) == int(0.5 * SR) * 2


async def test_keyterms_sent_as_configure_event(fake):
    state, _, _ = fake
    await _run_stream(_stt(fake, keyterms=["Coartem", "Lonart"]).stream())
    configure = next(
        m for m in state.ws_messages if isinstance(m, dict) and m.get("event") == "configure"
    )
    assert configure["keyterms"] == ["Coartem", "Lonart"]
    assert configure["format"] == "smart"


async def test_server_timeout_reconnects(fake):
    state, _, _ = fake
    state.ws_script = [
        {"after_audio": 3200, "send": [{"event": "error", "status": 408, "detail": "idle"}]},
    ]
    stream = _stt(fake).stream()
    stream.push_frame(frame(0.5))
    await asyncio.sleep(0.5)
    stream.push_frame(frame(0.5))
    stream.end_input()

    async def drain():
        async for _ in stream:
            pass

    await asyncio.wait_for(drain(), timeout=10)
    assert state.ws_connections == 2


async def test_auth_error_surfaces(fake):
    state, _, _ = fake
    state.ws_script = [
        {"after_audio": 3200, "send": [{"event": "error", "status": 401, "detail": "bad key"}]}
    ]
    stream = _stt(fake).stream(conn_options=APIConnectOptions(max_retry=0))
    with pytest.raises(APIStatusError) as err:
        await _run_stream(stream)
    assert err.value.status_code == 401


async def test_recognize_posts_wav_and_reports_languages(fake):
    state, _, _ = fake
    event = await _stt(fake, keyterms=["Coartem"]).recognize([frame(1.0)])
    request = state.requests[0]
    assert request["path"] == "/v1/transcriptions"
    assert request["form"]["file"] == "<file>"
    assert request["form"]["format"] == "smart"
    assert request["form"]["keyterms"] == '["Coartem"]'
    data = event.alternatives[0]
    assert data.text == "Ẹ kú àárọ̀ everyone"
    assert data.language == "yo"
    assert [str(code) for code in data.source_languages] == ["yo", "en"]


def test_options_are_validated():
    with pytest.raises(ValueError):
        plotweaver.STT(api_key="k", sample_rate=4000)
    with pytest.raises(ValueError):
        plotweaver.STT(api_key="k", endpoint_ms=100)


async def test_keyterm_hints_pass_through(fake):
    state, _, _ = fake
    hint = {"term": "Lonart", "sounds_like": ["lo nat"]}
    await _run_stream(_stt(fake, keyterms=["Coartem|ko atem", hint]).stream())
    configure = next(
        m for m in state.ws_messages if isinstance(m, dict) and m.get("event") == "configure"
    )
    assert configure["keyterms"] == ["Coartem|ko atem", hint]


async def test_dropped_connection_resends_audio_after_last_final(fake):
    state, _, _ = fake
    bytes_per_frame = SR // 20 * 2
    state.ws_script = [
        {
            "after_audio": bytes_per_frame * 4,
            "send": [{"event": "final", "text": "Bawo ni", "utterance_id": 1, "end_s": 0.2}],
        },
        {
            "after_audio": bytes_per_frame * 6,
            "send": [{"event": "error", "status": 502, "detail": "dropped"}],
        },
    ]
    stream = _stt(fake).stream()
    stream.push_frame(frame(0.3))
    await asyncio.sleep(0.5)
    stream.end_input()

    async def drain():
        async for _ in stream:
            pass

    await asyncio.wait_for(drain(), timeout=10)
    assert state.ws_connections == 2
    assert state.ws_audio[0] == bytes_per_frame * 6
    assert state.ws_audio[1] == bytes_per_frame * 2


async def test_capacity_error_waits_retry_after_then_retries(fake):
    state, _, _ = fake
    state.ws_script = [
        {
            "after_audio": 3200,
            "send": [{"event": "error", "status": 429, "retry_after_s": 0.2, "detail": "busy"}],
        }
    ]
    stream = _stt(fake).stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    loop = asyncio.get_running_loop()
    started = loop.time()
    stream.push_frame(frame(0.5))
    while state.ws_connections < 2:
        assert loop.time() - started < 5
        await asyncio.sleep(0.02)
    assert loop.time() - started >= 0.2
    stream.push_frame(frame(0.2))
    stream.end_input()

    async def drain():
        async for _ in stream:
            pass

    await asyncio.wait_for(drain(), timeout=10)
    assert state.ws_connections == 2


def test_stream_rejects_recordings_only_languages():
    with pytest.raises(ValueError, match="recognize"):
        plotweaver.STT(api_key="k", language="sw").stream()
