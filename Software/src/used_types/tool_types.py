"""Type definitions for the tool types used in the application."""

from datetime import datetime
from typing import NotRequired, TypedDict

from pydantic import BaseModel, Field

from .emotion_types import PadValues

type ProcessedResults = list[ProcessedInteraction]


class ProcessedInteraction(TypedDict):
    """Type definition for a processed interaction from the database.

    Attributes:
        id: Identifier of the record
        summary: Factual account of what happened
        time: When it happened; old records hold a time of day without a date
        emotionality: Mood that belongs to it
        distance: Cosine distance to the text searched for
        felt: How it felt, in the agent's own words
        conditions: Sensor readings at the time
        strength: What was left of the memory when it was found, from 0 to 1
        relevance: How well it fits the present; only set by recall
    """

    id: str
    summary: str | None
    time: str | None
    emotionality: NotRequired[PadValues]
    distance: NotRequired[float]
    felt: NotRequired[str]
    conditions: NotRequired[dict[str, float]]
    strength: NotRequired[float]
    relevance: NotRequired[float]


class ChatSummary(TypedDict):
    """Summary of a stretch of chat history: what happened, and how it felt."""

    summary: str
    felt: str | None


class FlagBasedSensorData(TypedDict):
    """Type definition for sensor data based on flag values."""

    temperature: float
    humidity: float
    soil_moisture: float
    light_level: float
    timestamp: str
    flag: str


class FlagEntry(TypedDict):
    """Type definition for a flag entry with timestamp and flags."""

    flag_time: datetime
    flags: list[str]


class FlagInitialList(TypedDict):
    """Type definition for a list of flags."""

    flags: list[str]
    flag_time: str


class PlantInfoInput(BaseModel):
    """Input schema for plant information lookup."""

    plant_name: str = Field(..., description="Name of the plant to look up (common or Latin name)")


# Add missing tool classes for memory and emotional tools
class RecentInteractionsInput(BaseModel):
    """Input schema for recent interactions."""

    n: int = Field(5, description="Number of recent interactions to retrieve")


class RememberInput(BaseModel):
    """Input schema for remember tool."""

    query: str = Field(..., description="The text to search for in memory")
    n: int = Field(5, description="Maximum number of matching interactions to return")


class RememberAllInput(BaseModel):
    """Input schema for remember all tool."""

    occurrence: str = Field(..., description="occurrence you want to remember")


class MemorizeSomethingInput(BaseModel):
    """Input schema for memorize something tool."""

    text: str = Field(..., description="The text you want to memorize")
