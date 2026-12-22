"""Used as a protocol for the database instance."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .tool_types import ProcessedInteraction


class PadValues(TypedDict):
    """PadValues is a TypedDict that represents the PAD (Pleasure-Arousal-Dominance) values.

    Attributes:
        pleasure (float): The pleasure value, typically ranging from -1.0 to 1.0.
        arousal (float): The arousal value, typically ranging from -1.0 to 1.0.
        dominance (float): The dominance value, typically ranging from -1.0 to 1.0.
    """

    pleasure: float
    arousal: float
    dominance: float


class ExchangeFeeling(TypedDict):
    """How one event and its reply felt, kept with the exchange.

    Attributes:
        mood: The mood after the reply
        strongest: The strongest feeling during the exchange
        weighs: What weighed most at the time
    """

    mood: PadValues
    strongest: PadValues
    weighs: str | None


@dataclass
class EmotionalEvent:
    """Represents an emotional event with associated stimulus, PAD values, timestamp, intensity, and importance."""

    stimulus: str
    pad_values: PadValues
    timestamp: datetime
    intensity: float
    importance: float


@dataclass
class EmotionalEpisode:
    """Represents an emotional episode with a specific event, start and end times, duration, and severity."""

    event: EmotionalEvent
    start_time: datetime
    end_time: datetime
    duration: timedelta
    severity: float

    def __lt__(self, other: "EmotionalEpisode") -> bool:
        """Compares two EmotionalEpisode instances based on their severity."""
        return bool(self.severity < other.severity)

    def __gt__(self, other: "EmotionalEpisode") -> bool:
        """Compares two EmotionalEpisode instances based on their severity."""
        return bool(self.severity > other.severity)


@runtime_checkable
class EmotionalResponseProtocol(Protocol):
    """Protocol defining the interface for EmotionalResponse implementations."""

    last_update: datetime

    def appraise(
        self,
        input_text: str,
        recent_occurrence: str | None,
        *,
        conditions: "Mapping[str, float | None] | None" = None,
        recalled: "list[ProcessedInteraction] | None" = None,
    ) -> None:
        """Feels an event through the body, judgement and recalled moods, and updates the mood."""
        ...

    def get_most_severe_episode_description(self) -> str | None:
        """Returns description of most severe emotional episode."""
        ...

    def get_pad(self) -> PadValues:
        """Returns the mood now, after decay."""
        ...

    def get_focused_emotional_state(self) -> dict[str, Any]:
        """Returns focused view of current emotional state."""
        ...

    def get_pad_text(self) -> str:
        """Returns text description of current emotional state."""
        ...

    def get_events(self) -> list[EmotionalEvent]:
        """Returns list of recent emotional events."""
        ...

    def get_highest_severity_pad_episode(self) -> PadValues:
        """Returns PAD values of current most severe emotional episode."""
        ...

    def get_highest_severity_event_pad(self) -> PadValues:
        """Returns PAD values of current most severe emotional event."""
        ...
