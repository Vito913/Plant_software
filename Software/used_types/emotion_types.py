from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol, Any, runtime_checkable, TypedDict


class PadValues(TypedDict):
    """
    PadValues is a TypedDict that represents the PAD (Pleasure-Arousal-Dominance) values.
    Attributes:

        pleasure (float): The pleasure value, typically ranging from -1.0 to 1.0.
        arousal (float): The arousal value, typically ranging from -1.0 to 1.0.
        dominance (float): The dominance value, typically ranging from -1.0 to 1.0.
    """

    pleasure: float
    arousal: float
    dominance: float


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
    severity: float = 0.0

    def __lt__(self, other: "EmotionalEpisode") -> bool:
        return self.severity < other.severity


@runtime_checkable
class EmotionalResponseProtocol(Protocol):
    """Protocol defining the interface for EmotionalResponse implementations."""

    last_update: datetime

    def appraise(self, input_text: str) -> None:
        """Appraises emotional content of input text and updates emotional state."""
        ...

    def get_current_episode_description(self) -> str | None:
        """Returns description of most severe emotional episode."""
        ...

    def get_pad(self) -> PadValues:
        """Returns current PAD values."""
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

    def get_highest_severity_pad_event(self) -> PadValues:
        """Returns PAD values of most severe emotional event."""
        ...

    def get_episode_description(self, episode: EmotionalEpisode) -> str:
        """Returns description of given emotional episode."""
        ...

    def get_last_event(self) -> EmotionalEvent | None:
        """Returns most recent emotional event."""
        ...
