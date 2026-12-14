from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from ._api import (
    DEFAULT_BASE_URL,
    RETRYABLE_STATUS,
    raise_for_status,
    resolve_api_key,
    retry_after_seconds,
    ws_url,
)
from .log import logger
from .models import NIGERIAN_LANGUAGES, Keyterm, STTDomain, STTFormat

_END_MSG = json.dumps({"event": "end"})
_RECONNECT_STATUS = frozenset({408, 413, 502, 504})
_REPLAY_STATUS = frozenset({502, 504})
_REPLAY_SECONDS = 30
_SPEECH_EVENTS = frozenset({"speech_started", "partial", "final"})


@dataclass
class _STTOptions:
    language: LanguageCode | None
    sample_rate: int
    endpoint_ms: int
    domain: STTDomain | None
    format: STTFormat
    keyterms: list[Keyterm] = field(default_factory=list)


def _lang(code: str | None) -> LanguageCode | None:
    return LanguageCode(code) if code else None


def _speech_data(payload: dict[str, Any], fallback: LanguageCode | None) -> stt.SpeechData:
    detected = payload.get("language") or payload.get("detected_language")
    heard = payload.get("languages") or payload.get("languages_detected") or []
    language = _lang(detected) or fallback or LanguageCode("en")
    return stt.SpeechData(
        language=language,
        text=payload.get("text") or "",
        start_time=float(payload.get("start_s") or 0.0),
        end_time=float(payload.get("end_s") or 0.0),
        source_languages=[LanguageCode(code) for code in heard] or None,
    )


class STT(stt.STT):
    def __init__(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: int = 16_000,
        endpoint_ms: int = 700,
        domain: STTDomain | None = None,
        format: STTFormat = "smart",
        keyterms: list[Keyterm] | None = None,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Plotweaver speech-to-text on STORM ASR 2.0.

        Streams in Yoruba, Hausa, Igbo, Nigerian Pidgin and Nigerian English, including speech
        that switches between them. The language is detected for you; every transcript reports
        the language heard.

        Args:
            language: Optional. Recorded with the request; required only for the beta
                languages in non-streaming ``recognize()`` calls (e.g. ``"sw"``).
            sample_rate: Sample rate of the audio sent, 8000 to 48000.
            endpoint_ms: Pause length that ends a sentence, 200 to 5000 ms.
            domain: ``"medical"`` adds drug names, Nigerian brands and prescription short forms.
            format: ``"smart"`` writes numbers, money and dates as digits; ``"verbatim"`` as said.
            keyterms: Words the audio may contain, such as product, brand or place names.
                Add how a term is said as ``"Lonart|lo nat"`` or with a ``KeytermHint``.
            api_key: Defaults to the ``PLOTWEAVER_API_KEY`` environment variable.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript=False,
                offline_recognize=True,
            )
        )
        if not 8_000 <= sample_rate <= 48_000:
            raise ValueError("sample_rate must be between 8000 and 48000")
        if not 200 <= endpoint_ms <= 5_000:
            raise ValueError("endpoint_ms must be between 200 and 5000")
        self._api_key = resolve_api_key(api_key)
        self._base_url = base_url.rstrip("/")
        self._session = http_session
        self._opts = _STTOptions(
            language=LanguageCode(language) if is_given(language) else None,
            sample_rate=sample_rate,
            endpoint_ms=endpoint_ms,
            domain=domain,
            format=format,
            keyterms=list(keyterms or []),
        )
        self._streams: set[SpeechStream] = set()

    @property
    def model(self) -> str:
        return "storm-asr-2.0"

    @property
    def provider(self) -> str:
        return "Plotweaver"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def _sanitize_options(self, *, language: NotGivenOr[str] = NOT_GIVEN) -> _STTOptions:
        opts = dataclasses.replace(self._opts, keyterms=list(self._opts.keyterms))
        if is_given(language) and language:
            opts.language = LanguageCode(language)
        return opts

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        opts = self._sanitize_options(language=language)
        form = aiohttp.FormData()
        form.add_field(
            "file",
            rtc.combine_audio_frames(buffer).to_wav_bytes(),
            filename="audio.wav",
            content_type="audio/wav",
        )
        form.add_field("format", opts.format)
        if opts.language:
            form.add_field("language", opts.language.language)
        if opts.domain:
            form.add_field("domain", opts.domain)
        if opts.keyterms:
            form.add_field("keyterms", json.dumps(opts.keyterms))
        try:
            async with self._ensure_session().post(
                f"{self._base_url}/transcriptions",
                headers={"X-API-Key": self._api_key},
                data=form,
                timeout=aiohttp.ClientTimeout(total=60, sock_connect=conn_options.timeout),
            ) as resp:
                await raise_for_status(resp)
                payload = await resp.json()
        except APIStatusError:
            raise
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"Plotweaver connection failed ({type(e).__name__})") from e

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=payload.get("request_id") or "",
            alternatives=[_speech_data(payload, opts.language)],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        opts = self._sanitize_options(language=language)
        if opts.language and opts.language.language not in NIGERIAN_LANGUAGES:
            raise ValueError(
                f"real-time transcription supports {sorted(NIGERIAN_LANGUAGES)}; "
                f"use recognize() for {opts.language.language!r}"
            )
        stream = SpeechStream(stt=self, opts=opts, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        endpoint_ms: NotGivenOr[int] = NOT_GIVEN,
        domain: NotGivenOr[STTDomain | None] = NOT_GIVEN,
        format: NotGivenOr[STTFormat] = NOT_GIVEN,
        keyterms: NotGivenOr[list[Keyterm]] = NOT_GIVEN,
    ) -> None:
        if is_given(language):
            self._opts.language = LanguageCode(language) if language else None
        if is_given(endpoint_ms):
            self._opts.endpoint_ms = endpoint_ms
        if is_given(domain):
            self._opts.domain = domain
        if is_given(format):
            self._opts.format = format
        if is_given(keyterms):
            self._opts.keyterms = list(keyterms)
        for stream in self._streams:
            stream.update_options(domain=domain, format=format, keyterms=keyterms)


class SpeechStream(stt.SpeechStream):
    def __init__(self, *, stt: STT, opts: _STTOptions, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._stt: STT = stt
        self._opts = opts
        self._speaking = False
        self._request_id = ""
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._configure_pending = bool(opts.keyterms or opts.domain)
        self._unfinished = bytearray()
        self._unfinished_at = 0
        self._replay = False

    def update_options(
        self,
        *,
        domain: NotGivenOr[STTDomain | None] = NOT_GIVEN,
        format: NotGivenOr[STTFormat] = NOT_GIVEN,
        keyterms: NotGivenOr[list[Keyterm]] = NOT_GIVEN,
    ) -> None:
        changed = False
        if is_given(domain):
            self._opts.domain, changed = domain, True
        if is_given(format):
            self._opts.format, changed = format, True
        if is_given(keyterms):
            self._opts.keyterms, changed = list(keyterms), True
        if changed:
            self._configure_pending = True

    def _configure_message(self) -> str:
        message: dict[str, object] = {"event": "configure", "format": self._opts.format}
        if self._opts.keyterms:
            message["keyterms"] = self._opts.keyterms
        if self._opts.domain:
            message["domain"] = self._opts.domain
        return json.dumps(message)

    def _url(self) -> str:
        params: dict[str, object] = {
            "sample_rate": self._opts.sample_rate,
            "encoding": "pcm_s16le",
            "endpoint_ms": self._opts.endpoint_ms,
            "format": self._opts.format,
        }
        if self._opts.domain:
            params["domain"] = self._opts.domain
        if self._opts.language:
            params["language"] = self._opts.language.language
        return ws_url(self._stt._base_url, "/transcriptions/stream") + "?" + urlencode(params)

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        t0 = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._stt._ensure_session().ws_connect(
                    self._url(), headers={"X-API-Key": self._stt._api_key}, autoping=True
                ),
                self._conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APIConnectionError("failed to connect to Plotweaver") from None
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(
                f"Plotweaver refused the stream ({e.status})",
                status_code=e.status,
                retryable=e.status in RETRYABLE_STATUS,
            ) from None
        except aiohttp.ClientError as e:
            raise APIConnectionError(
                f"failed to connect to Plotweaver ({type(e).__name__})"
            ) from None
        self._report_connection_acquired(time.perf_counter() - t0, False)
        self._configure_pending = bool(self._opts.keyterms)
        return ws

    async def _run(self) -> None:
        drain_started = asyncio.Event()
        reconnect = asyncio.Event()

        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            frame_samples = self._opts.sample_rate // 20
            bstream = utils.audio.AudioByteStream(
                sample_rate=self._opts.sample_rate,
                num_channels=1,
                samples_per_channel=frame_samples,
            )

            async def send_audio(chunk: bytes) -> None:
                await ws.send_bytes(chunk)
                self._unfinished += chunk
                overflow = len(self._unfinished) - self._opts.sample_rate * 2 * _REPLAY_SECONDS
                if overflow > 0:
                    self._forget_audio(overflow)

            try:
                if self._replay:
                    self._replay = False
                    pending, self._unfinished = bytes(self._unfinished), bytearray()
                    self._unfinished_at = 0
                    step = frame_samples * 2
                    for i in range(0, len(pending), step):
                        await send_audio(pending[i : i + step])
                async for data in self._input_ch:
                    if self._configure_pending:
                        self._configure_pending = False
                        await ws.send_str(self._configure_message())
                    if isinstance(data, rtc.AudioFrame):
                        for frame in bstream.write(data.data.tobytes()):
                            await send_audio(frame.data.tobytes())
                    elif isinstance(data, self._FlushSentinel):
                        for frame in bstream.flush():
                            await send_audio(frame.data.tobytes())
                        await ws.send_str(_END_MSG)
                drain_started.set()
                for frame in bstream.flush():
                    await send_audio(frame.data.tobytes())
                await ws.send_str(_END_MSG)
            except (aiohttp.ClientError, ConnectionError) as e:
                raise APIConnectionError("Plotweaver stream closed unexpectedly") from e

        async def recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            while True:
                msg = await ws.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    return
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    event = json.loads(msg.data)
                except ValueError:
                    logger.warning("ignored a malformed Plotweaver message")
                    continue
                if event.get("event") in _SPEECH_EVENTS:
                    self._mark_provider_progress()
                if event.get("event") == "error" and event.get("retry_after_s"):
                    await asyncio.sleep(retry_after_seconds(str(event["retry_after_s"])))
                if self._handle_event(event, reconnect):
                    return

        ws: aiohttp.ClientWebSocketResponse | None = None
        while True:
            try:
                ws = await self._connect_ws()
                drain_started.clear()
                self._input_ch.restart_provider_clock()
                should_reconnect = await self._run_connection_tasks(
                    asyncio.create_task(send_task(ws)),
                    asyncio.create_task(recv_task(ws)),
                    reconnect=reconnect,
                    drain_started=drain_started,
                    require_completion=False,
                    drain_quiet_timeout=2.0,
                )
                if not should_reconnect:
                    break
                reconnect.clear()
                self._speaking = False
            finally:
                if ws is not None:
                    await ws.close()

    def _forget_audio(self, nbytes: int) -> None:
        del self._unfinished[:nbytes]
        self._unfinished_at += nbytes

    def _forget_until(self, end_s: object) -> None:
        """Drop the audio a final covered, keeping what was sent after it for a replay."""
        if not isinstance(end_s, int | float):
            self._forget_audio(len(self._unfinished))
            return
        covered = int(end_s * self._opts.sample_rate) * 2 - self._unfinished_at
        if covered > 0:
            self._forget_audio(min(covered, len(self._unfinished)))

    def _handle_event(self, event: dict[str, Any], reconnect: asyncio.Event) -> bool:
        kind = event.get("event")
        if kind == "speech_started":
            if not self._speaking:
                self._speaking = True
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                )
        elif kind == "partial":
            text = event.get("text") or ""
            if text:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                        request_id=str(event.get("utterance_id", "")),
                        alternatives=[_speech_data(event, self._opts.language)],
                    )
                )
        elif kind == "final":
            if not self._speaking:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                )
            data = _speech_data(event, self._opts.language)
            if data.text:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        request_id=str(event.get("utterance_id", "")),
                        alternatives=[data],
                    )
                )
            self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))
            self._speaking = False
            self._forget_until(event.get("end_s"))
        elif kind == "closed":
            seconds = event.get("audio_seconds")
            if seconds:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.RECOGNITION_USAGE,
                        alternatives=[],
                        recognition_usage=stt.RecognitionUsage(audio_duration=float(seconds)),
                    )
                )
            return True
        elif kind == "error":
            status = int(event.get("status") or 0)
            detail = event.get("detail") or "stream error"
            if status in _RECONNECT_STATUS:
                logger.info("Plotweaver stream ended (%s: %s), reconnecting", status, detail)
                self._replay = status in _REPLAY_STATUS
                if not self._replay:
                    self._forget_until(None)
                reconnect.set()
                return True
            raise APIStatusError(
                f"Plotweaver error {status}: {detail}",
                status_code=status,
                body=event,
                retryable=status in RETRYABLE_STATUS,
            )
        return False
