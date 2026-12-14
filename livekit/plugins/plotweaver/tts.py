from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    tts,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from ._api import DEFAULT_BASE_URL, raise_for_status, resolve_api_key
from .models import NIGERIAN_LANGUAGES, TTSMode, TTSModels

SAMPLE_RATE = 24_000
NUM_CHANNELS = 1


@dataclass
class _TTSOptions:
    language: LanguageCode
    voice: str | None
    model: TTSModels | str | None
    mode: TTSMode | None
    normalize: bool
    fast: bool

    @property
    def streams(self) -> bool:
        return self.language.language in NIGERIAN_LANGUAGES


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        language: str = "yo",
        voice: str | None = None,
        model: TTSModels | str | None = None,
        mode: TTSMode | None = None,
        normalize: bool = True,
        fast: bool = False,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Plotweaver text-to-speech.

        Yoruba, Hausa, Igbo, Nigerian Pidgin and Nigerian English stream raw audio as it is
        generated. Other African languages are rendered as whole files per sentence.

        Args:
            language: Language code or name, e.g. ``"yo"``, ``"pcm"``, ``"sw"`` or ``"Hausa"``.
            voice: A built-in voice id (``"aderonke"``), its name, or a cloned voice id.
                Defaults to the language's default voice.
            model: Pin an engine (``"storm-v1"``, ``"storm-gust"``, ``"storm-v3"``).
                Plotweaver picks one when omitted.
            mode: ``"speed"`` for the lowest latency or ``"quality"`` for the most natural
                voice, in the five Nigerian languages. Plotweaver defaults to ``"speed"``
                when streaming.
            normalize: Read numbers, currency, dates and units as words.
            fast: Skip quality retries on whole-file requests for lower latency.
            api_key: Defaults to the ``PLOTWEAVER_API_KEY`` environment variable.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
        )
        self._api_key = resolve_api_key(api_key)
        self._base_url = base_url.rstrip("/")
        self._session = http_session
        self._opts = _TTSOptions(
            language=LanguageCode(language),
            voice=voice,
            model=model,
            mode=mode,
            normalize=normalize,
            fast=fast,
        )

    @property
    def model(self) -> str:
        return self._opts.model or "auto"

    @property
    def provider(self) -> str:
        return "Plotweaver"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        voice: NotGivenOr[str | None] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str | None] = NOT_GIVEN,
        mode: NotGivenOr[TTSMode | None] = NOT_GIVEN,
    ) -> None:
        if is_given(language):
            self._opts.language = LanguageCode(language)
        if is_given(voice):
            self._opts.voice = voice
        if is_given(model):
            self._opts.model = model
        if is_given(mode):
            self._opts.mode = mode

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = dataclasses.replace(tts._opts)

    def _payload(self) -> dict[str, object]:
        body: dict[str, object] = {
            "text": self.input_text,
            "language": self._opts.language.language,
            "normalize": self._opts.normalize,
        }
        if self._opts.voice:
            body["voice_id"] = self._opts.voice
        if self._opts.model:
            body["model"] = self._opts.model
        if self._opts.mode and self._opts.streams:
            body["mode"] = self._opts.mode
        if self._opts.fast and not self._opts.streams:
            body["fast"] = True
        return body

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        streaming = self._opts.streams
        path = "/speech/stream" if streaming else "/speech"
        try:
            async with self._tts._ensure_session().post(
                f"{self._tts._base_url}{path}",
                headers={"X-API-Key": self._tts._api_key},
                json=self._payload(),
                timeout=aiohttp.ClientTimeout(total=120, sock_connect=self._conn_options.timeout),
            ) as resp:
                await raise_for_status(resp)
                output_emitter.initialize(
                    request_id=resp.headers.get("X-Request-ID") or utils.shortuuid(),
                    sample_rate=SAMPLE_RATE,
                    num_channels=NUM_CHANNELS,
                    mime_type="audio/pcm" if streaming else "audio/wav",
                )
                async for chunk in resp.content.iter_chunked(4096):
                    output_emitter.push(chunk)
                output_emitter.flush()
        except APIStatusError:
            raise
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"Plotweaver connection failed ({type(e).__name__})") from e
