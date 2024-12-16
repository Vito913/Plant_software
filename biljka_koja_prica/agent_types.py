from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Union, Dict, Any, Optional, List


@dataclass
class PadValues:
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
    
    def return_list(self) -> List[float]:
        return [self.pleasure, self.arousal, self.dominance]

    def return_dict(self) -> Dict[str, float]:
        return {
            "pleasure": self.pleasure,
            "arousal": self.arousal,
            "dominance": self.dominance
        }
        
@dataclass
class EmotionalEvent:
    """
    Represents an emotional event with associated stimulus, PAD values, timestamp, intensity, and importance.
    Attributes:
        stimulus (str): The stimulus that triggered the emotional event.
        pad_values (PadValues): The PAD (Pleasure-Arousal-Dominance) values associated with the emotional event.
        timestamp (datetime): The time at which the emotional event occurred.
        intensity (float): The intensity of the emotional event.
        importance (float): The importance of the emotional event.
    """
    
    stimulus: str
    pad_values: PadValues
    timestamp: datetime
    intensity: float
    importance: float

@dataclass()
class EmotionalEpisode:
    """
    Represents an emotional episode with a specific event, start and end times, duration, and severity.
    Attributes:
        event (EmotionalEvent): The emotional event associated with this episode.
        start_time (datetime): The start time of the emotional episode.
        end_time (datetime): The end time of the emotional episode.
        duration (timedelta): The duration of the emotional episode.
        severity (float): The severity of the emotional episode, default is 0.0.
    Methods:
        __lt__(other): Compares the severity of this episode with another EmotionalEpisode.
    """
    event: EmotionalEvent
    start_time: datetime
    end_time: datetime
    duration: timedelta
    severity: float = 0.0
