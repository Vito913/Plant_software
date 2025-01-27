from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING, TypedDict
from enum import Enum
from langchain_openai import ChatOpenAI
from collections.abc import Callable
if TYPE_CHECKING:
    from agent import EmotionalResponse


class AgentType(str, Enum):
    """Used to determine the type of agent to create"""
    SENSOR_RAW = "sensor_raw"  # Just raw sensor data no appraisal
    BASIC_AGENT = "basic_agent"  # Processed flags no appraisal
    POST_BASIC = "post_basic"  # Basic PAD values + post appraisal
    POST_BASIC_TEXT = "post_basic_text"  # PAD as text + post appraisal
    PRE_BASIC = "pre_basic"  # Pad Values + pre appraisal
    PRE_BASIC_TEXT = "pre_basic_text"  # PAD as text + pre appraisal
    BOTH_BASIC = "both_basic"  # PAD values + pre/post appraisal
    BOTH_BASIC_TEXT = "both_basic_text"  # PAD as text + pre/post appraisal
    ADVANCE_EMOTIONAL = "advance_emotional"  # Emotional episodes+ pre/post appraisal 
    ADVANCE_EMOTIONAL_TEXT = "advance_emotional_text"  # Emotional episodes + PAD values + pre/post appraisal + memory
    COMPLEX = "complex"  # Emotional episodes + pre/post appraisal + memory
    COMPLEX_TEXT = "complex_text"  # Emotional episodes + pre/post appraisal + memory + PAD as text


@dataclass
class AgentCapabilities:
    """Agent capabilities based on type"""
    raw_input: bool
    emodel: bool
    pad_text: bool
    appraisal_type: Literal["none"] | Literal["post"] | Literal["both"] | Literal["pre"]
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
    emotional_model: "EmotionalResponse | None"


class PlantInfo(TypedDict):
    """Information about a plant"""
    agent_id: int
    plant_type: str
    agent_type: str
