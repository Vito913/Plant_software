from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages

from .emotion_types import EmotionalResponseProtocol, PadValues



class AgentType(str, Enum):
    """Used to determine the type of agent to create."""

    SENSOR_RAW = "sensor_raw"  # Just raw sensor data no appraisal
    BASIC_AGENT = "basic_agent"  # Processed flags no appraisal
    POST_BASIC = "post_basic"  # Basic PAD values + post appraisal
    POST_BASIC_TEXT = "post_basic_text"  # PAD as text + post appraisal
    PRE_BASIC = "pre_basic"  # Pad Values + pre appraisal
    PRE_BASIC_TEXT = "pre_basic_text"  # PAD as text + pre appraisal
    BOTH_BASIC = "both_basic"  # PAD values + pre/post appraisal
    BOTH_BASIC_TEXT = "both_basic_text"  # PAD as text + pre/post appraisal
    ADVANCE_EMOTIONAL = "advance_emotional"  # Emotional episodes + pre/post appraisal
    ADVANCE_EMOTIONAL_TEXT = "advance_emotional_text"  # Emotional episodes + PAD values + pre/post appraisal + memory
    COMPLEX = "complex"  # Emotional episodes + pre/post appraisal + memory
    COMPLEX_TEXT = (
        "complex_text"  # Emotional episodes + pre/post appraisal + memory + PAD as text
    )


@dataclass
class AgentCapabilities:
    """
    Agent capabilities configuration based on type.

    Attributes:
        raw_input: Whether the agent processes raw sensor data
        emodel: Whether emotional modeling is enabled
        pad_text: Whether PAD values are represented as text
        appraisal_type: The type of emotional appraisal used
        memory_enabled: Whether memory/history is enabled
        emotional_episodes: Whether emotional episodes are tracked
    """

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
        agent_id: Unique identifier for the agent
        plant_type: The type/species of the plant
        llm: The language model to use
        capabilities: The capabilities configuration for the agent
        tools: List of tool functions available to the agent
        emotional_model: The emotional model instance if enabled
    """

    agent_id: int
    plant_type: str
    llm: ChatOpenAI
    capabilities: AgentCapabilities
    tools: list[Callable]
    emotional_model: EmotionalResponseProtocol | None




class PlantInfo(TypedDict):
    """
    Information about a plant agent instance.

    Attributes:
        agent_id: Unique identifier for the agent
        plant_type: The type/species of the plant
        agent_type: The type of agent implementation used
    """

    agent_id: int
    plant_type: str
    agent_type: str
    
class BasePlantState(TypedDict):
    """
    Base state type for plant agents.

    This represents the minimum required state for a plant agent
    to function, containing the plant type and message history.

    Attributes:
        plant_type: The type/species of the plant being simulated
        messages: List of messages in the conversation history,
            annotated with add_messages for LangGraph compatibility
    """

    plant_type: str
    messages: Annotated[list[BaseMessage], add_messages]


class EmotionalPlantState(TypedDict):
    """
    Extended state type for emotional plant agents.

    Includes all base state fields plus additional fields
    needed for emotional processing and tracking.

    Attributes:
        plant_type: The type/species of the plant being simulated
        messages: List of messages in the conversation history
        pad_before: The PAD values before the most recent update
        emotional_model: Reference to the emotional model instance
        first_appraisal: Whether this is the first emotional appraisal
    """

    plant_type: str
    messages: Annotated[list[BaseMessage], add_messages]
    pad_before: PadValues
    emotional_model: EmotionalResponseProtocol
    first_appraisal: bool


# Type alias for union of possible plant states
PlantState = BasePlantState | EmotionalPlantState


class PlantInformation(TypedDict):
    """Type definition for plant information sent to the microcontroller."""

    plant_id: int
    plant_name: str
    plant_species: str

