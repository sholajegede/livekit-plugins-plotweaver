from typing import Literal, TypedDict

from typing_extensions import NotRequired

NigerianLanguage = Literal["yo", "ha", "ig", "pcm", "en"]
TTSModels = Literal["storm-v1", "storm-gust", "storm-v3", "storm-ensemble"]
TTSMode = Literal["quality", "speed"]
STTDomain = Literal["medical"]
STTFormat = Literal["smart", "verbatim"]

NIGERIAN_LANGUAGES: frozenset[str] = frozenset({"yo", "ha", "ig", "pcm", "en"})
"""Languages with streaming speech and real-time transcription."""


class KeytermHint(TypedDict):
    """A word list term with how it is said.

    Example: ``{"term": "Lonart", "sounds_like": ["lo nat"]}``.
    """

    term: str
    sounds_like: NotRequired[list[str]]


Keyterm = str | KeytermHint
"""A term (``"Coartem"``, or ``"Lonart|lo nat"`` with a pronunciation) or a ``KeytermHint``."""
