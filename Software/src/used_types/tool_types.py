"""Type definitions for the tool types used in the application."""

from typing import NotRequired, TypedDict

from pydantic import BaseModel, Field

from .emotion_types import PadValues


class ProcessedInteraction(TypedDict):
    """Type definition for a processed interaction from the database."""

    id: str
    summary: str | None
    time: str | None
    emotionality: NotRequired[PadValues]
    distance: NotRequired[float]


ProcessedResults = list[ProcessedInteraction]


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

    occurance: str = Field(..., description="occurance you want to remember")
