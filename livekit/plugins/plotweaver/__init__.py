"""Plotweaver plugin for LiveKit Agents.

Speech-to-text and text-to-speech for Yoruba, Hausa, Igbo, Nigerian Pidgin, Nigerian English
and more African languages, on Plotweaver's STORM models.
"""

from livekit.agents import Plugin

from .log import logger
from .models import (
    NIGERIAN_LANGUAGES,
    Keyterm,
    KeytermHint,
    NigerianLanguage,
    STTDomain,
    STTFormat,
    TTSMode,
    TTSModels,
)
from .stt import STT, SpeechStream
from .tts import TTS, ChunkedStream
from .version import __version__

__all__ = [
    "STT",
    "TTS",
    "SpeechStream",
    "ChunkedStream",
    "NIGERIAN_LANGUAGES",
    "Keyterm",
    "KeytermHint",
    "NigerianLanguage",
    "STTDomain",
    "STTFormat",
    "TTSMode",
    "TTSModels",
    "__version__",
]


class PlotweaverPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(PlotweaverPlugin())
