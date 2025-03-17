"""Type definitions for the tool types used in the application."""

from typing import NotRequired, TypedDict

from .emotion_types import PadValues


class ProcessedInteraction(TypedDict):
    """Type definition for a processed interaction from the database."""

    id: str
    summary: str | None
    time: str | None
    emotionality: NotRequired[PadValues]
    distance: NotRequired[float]


ProcessedResults = list[ProcessedInteraction]
