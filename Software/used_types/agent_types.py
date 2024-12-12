from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING
from enum import Enum
from langchain_openai import ChatOpenAI
from collections.abc import Callable
if TYPE_CHECKING:
    from agent.emotional_model import EmotionalResponse


class AgentType(str, Enum):
    """Used to determine the type of agent to create"""
    SENSOR_RAW = "sensor_raw"  # Just raw sensor data no appraisal
    SENSOR_PROCESSED = "sensor_processed"  # Processed flags no appraisal
    PAD_BASIC = "pad_basic"  # Basic PAD values + post appraisal
    PAD_TEXT = "pad_text"  # PAD as text + post appraisal
    APPRAISE_BEFORE = "appraise_before"  # Pad Values + pre appraisal
    APPRAISE_BEFORE_TEXT_PAD = "appraise_before_text_pad"  # PAD as text + pre appraisal
    COMPLEX = "complex"  # Full features + pre/post appraisal + memory
    PAD_COMPLEX = "pad_complex"  # Full features + PAD values + pre/post appraisal + memory
    ALEX = "alex" # Audio input + PAD values + pre/post appraisal + memory


@dataclass
class AgentCapabilities:
    """Agent capabilities based on type"""
    input_type: Literal["raw"] | Literal["processed"] | Literal["audio"]
    audio_input: bool
    pad_values: bool
    pad_text: bool
    appraisal_type: Literal["none"] | Literal["post"] | Literal["both"]
    memory_enabled: bool
    emotional_episodes: bool


@dataclass
class AgentConfig:
    """
    Configuration for initializing an Agent.

    Attributes:
        
        plant_type (str): The type of the plant.
        llm (ChatOpenAI): The language model to use.
        capabilities (AgentCapabilities): The capabilities of the agent.
        emotional_model (Optional[EmotionalResponse]): The emotional model, if any.
        chroma_manager (Optional[ChromaManager]): The memory manager, if any.
    """
    agent_id: int
    plant_type: str
    llm: ChatOpenAI
    capabilities: AgentCapabilities
    tools: list[Callable]
    emotional_model: "EmotionalResponse | None" = None
    

