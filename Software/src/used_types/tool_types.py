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


class PlantInteraction(TypedDict):
    time: str
    emotionality: PadValues
    summary: str


class ApiCredentials(TypedDict):
    grant_type: str
    client_id: str
    client_secret: str
    scope: NotRequired[str]
