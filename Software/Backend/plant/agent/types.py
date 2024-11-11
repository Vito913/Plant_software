from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING, TypedDict
from enum import Enum
from langchain_openai import ChatOpenAI
from datetime import datetime, timedelta

if TYPE_CHECKING:
    from agent.emotional_model import EmotionalResponse
    from database.chroma_manager import ChromaManager


class AgentType(str, Enum):
    """Used to determine the type of agent to create"""
    SENSOR_RAW = "sensor_raw"  # Just raw sensor data no appraisal
    SENSOR_PROCESSED = "sensor_processed"  # Processed flags no appraisal
    PAD_BASIC = "pad_basic"  # Basic PAD values + post appraisal
    PAD_TEXT = "pad_text"  # PAD as text + post appraisal
    APPRAISE_BEFORE = "appraise_before"  # Pad Values + pre appraisal
    APPRAISE_BEFORE_TEXT_PAD = "appraise_before_text_pad"  # PAD as text + pre appraisal
    COMPLEX = "complex"  # Full features + pre/post appraisal + memory
    PAD_COMPLEX = (
        "pad_complex"  # Full features + PAD values + pre/post appraisal + memory
    )


@dataclass
class AgentCapabilities:
    """Agent capabilities based on type"""
    input_type: Literal["raw"] | Literal["processed"]
    pad_values: bool
    pad_text: bool
    appraisal_type: Literal["none"] | Literal["post"] | Literal["both"]
    memory_enabled: bool
    emotional_episodes: bool
    agent_type: AgentType

@dataclass
class AgentConfig:
    """
    Configuration for initializing an Agent.

    Attributes:
        plant_id (int): The ID of the plant.
        plant_type (str): The type of the plant.
        llm (ChatOpenAI): The language model to use.
        capabilities (AgentCapabilities): The capabilities of the agent.
        emotional_model (Optional[EmotionalResponse]): The emotional model, if any.
        chroma_manager (Optional[ChromaManager]): The memory manager, if any.
    """
    plant_id: int
    plant_type: str
    llm: ChatOpenAI
    capabilities: AgentCapabilities
    emotional_model: "EmotionalResponse | None" = None
    chroma_manager: "ChromaManager | None" = None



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

@dataclass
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

    def __lt__(self, other):
        if not isinstance(other, EmotionalEpisode):
            return NotImplemented
        return self.severity < other.severity
