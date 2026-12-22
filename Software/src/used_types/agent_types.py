"""Agent Types and Capabilities."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages

from .emotion_types import EmotionalResponseProtocol, PadValues
from .tool_types import ProcessedInteraction

if TYPE_CHECKING:
    from src.agent.tools import ToolManager
    from src.database import ChromaManager

type SensorData = dict[str, str]
type PlantState = BasePlantState | EmotionalPlantState


class AgentType(StrEnum):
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
    ADVANCE_EMOTIONAL_TEXT = "advance_emotional_text"  # Emotional episodes + pre/post appraisal + PAD as text
    COMPLEX = "complex"  # Emotional episodes + pre/post appraisal + memory
    COMPLEX_TEXT = "complex_text"  # Emotional episodes + pre/post appraisal + memory + PAD as text


class AgentCapabilityDict(TypedDict):
    """TypedDict defining the capability structure for agents."""

    raw_input: bool
    emodel: bool
    pad_text: bool
    appraisal_type: Literal["none", "pre", "post", "both"]
    memory_enabled: bool
    emotional_episodes: bool


class PlantInfo(TypedDict):
    """Information about a plant agent instance.

    Attributes:
        agent_id: Unique identifier for the agent
        plant_type: The type/species of the plant
        agent_type: The type of agent implementation used
    """

    agent_id: int
    plant_type: str
    agent_type: str


class BasePlantState(TypedDict):
    """Base state type for plant agents.

    This represents the minimum required state for a plant agent
    to function, containing the plant type and message history.

    Attributes:
        plant_type: The type/species of the plant being simulated
        messages: List of messages in the conversation history,
            annotated with add_messages for LangGraph compatibility
    """

    plant_type: str
    messages: Annotated[list, add_messages]


class EmotionalPlantState(TypedDict):
    """Extended state type for emotional plant agents.

    Includes all base state fields plus additional fields
    needed for emotional processing and tracking.

    Attributes:
        plant_type: The type/species of the plant being simulated
        messages: List of messages in the conversation history
        pad_before: The PAD values before the most recent update
        emotional_model: Reference to the emotional model instance
        first_appraisal: Whether this is the first emotional appraisal
        step_count: The current step count in the conversation history
        recent_interaction: The most recent interaction string or None
        conditions: Sensor readings at the event
        recalled: Memories that the event brought back
        appraised_by: Which appraiser judged each appraisal, in order
    """

    plant_type: str
    messages: Annotated[list, add_messages]
    pad_before: PadValues
    pad_after: PadValues
    emotional_model: EmotionalResponseProtocol
    first_appraisal: bool
    recent_interaction: str | None
    conditions: dict[str, float]
    recalled: list[ProcessedInteraction]
    appraised_by: list[str]


@dataclass
class AgentCapabilities:
    """Agent capabilities configuration based on type.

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
    appraisal_type: Literal["none", "pre", "post", "both"]
    memory_enabled: bool
    emotional_episodes: bool


@dataclass
class AgentConfig:
    """Configuration for initializing an Agent.

    Attributes:
        agent_id: Unique identifier for the agent
        plant_type: The type/species of the plant
        llm: The language model to use
        capabilities: The capabilities configuration for the agent
        tools: List of tool functions available to the agent
        emotional_model: The emotional model instance if enabled
    """

    agent_type: AgentType
    agent_id: int
    plant_type: str
    llm: ChatOpenAI
    capabilities: AgentCapabilities
    tools: list[Callable]
    emotional_model: EmotionalResponseProtocol | None


@dataclass
class AgentProfile:
    """Combined agent configuration class that handles agent type, capabilities, and configuration.

    This class replaces the separate AgentType, AgentCapabilities, and AgentConfig classes
    while maintaining backward compatibility.

    Attributes:
        agent_type: The type of agent to create
        agent_id: Unique identifier for the agent
        plant_type: The type/species of the plant
        llm: The language model to use (optional at initialization)
        tools: List of tool functions available to the agent (optional at initialization)
        emotional_model: The emotional model instance if enabled (optional at initialization)
        capabilities: Dictionary containing all capability flags
    """

    agent_type: AgentType
    plant_id: int
    agent_id: int
    plant_type: str
    llm: ChatOpenAI
    tools: Sequence[Callable] = field(default_factory=list)
    emotional_model: EmotionalResponseProtocol | None = None
    chroma: "ChromaManager | None" = None
    tool_manager: "ToolManager | None" = None
    _capabilities: AgentCapabilityDict = field(init=False)

    # Class variable for capability mappings
    _capabilities_map: ClassVar[dict[AgentType, AgentCapabilityDict]] = {
        AgentType.SENSOR_RAW: {
            "raw_input": True,
            "emodel": False,
            "pad_text": False,
            "appraisal_type": "none",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.BASIC_AGENT: {
            "raw_input": False,
            "emodel": False,
            "pad_text": False,
            "appraisal_type": "none",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.POST_BASIC: {
            "raw_input": False,
            "emodel": True,
            "pad_text": False,
            "appraisal_type": "post",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.POST_BASIC_TEXT: {
            "raw_input": False,
            "emodel": True,
            "pad_text": True,
            "appraisal_type": "post",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.PRE_BASIC: {
            "raw_input": False,
            "emodel": True,
            "pad_text": False,
            "appraisal_type": "pre",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.PRE_BASIC_TEXT: {
            "raw_input": False,
            "emodel": True,
            "pad_text": True,
            "appraisal_type": "pre",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.BOTH_BASIC: {
            "raw_input": False,
            "emodel": True,
            "pad_text": False,
            "appraisal_type": "both",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.BOTH_BASIC_TEXT: {
            "raw_input": False,
            "emodel": True,
            "pad_text": True,
            "appraisal_type": "both",
            "memory_enabled": False,
            "emotional_episodes": False,
        },
        AgentType.ADVANCE_EMOTIONAL: {
            "raw_input": False,
            "emodel": True,
            "pad_text": False,
            "appraisal_type": "both",
            "memory_enabled": False,
            "emotional_episodes": True,
        },
        AgentType.ADVANCE_EMOTIONAL_TEXT: {
            "raw_input": False,
            "emodel": True,
            "pad_text": True,
            "appraisal_type": "both",
            "memory_enabled": False,
            "emotional_episodes": True,
        },
        AgentType.COMPLEX: {
            "raw_input": False,
            "emodel": True,
            "pad_text": False,
            "appraisal_type": "both",
            "memory_enabled": True,
            "emotional_episodes": True,
        },
        AgentType.COMPLEX_TEXT: {
            "raw_input": False,
            "emodel": True,
            "pad_text": True,
            "appraisal_type": "both",
            "memory_enabled": True,
            "emotional_episodes": True,
        },
    }

    def __post_init__(self) -> None:
        """Initialize capabilities based on agent_type after instance creation."""
        self._capabilities = self._get_capabilities(self.agent_type)

    def _get_capabilities(self, agent_type: AgentType) -> AgentCapabilityDict:
        """Get capabilities dictionary for a specific agent type."""
        return self._capabilities_map[agent_type].copy()

    @property
    def raw_input(self) -> bool:
        """Whether the agent processes raw sensor data."""
        return self._capabilities["raw_input"]

    @property
    def emodel(self) -> bool:
        """Whether emotional modeling is enabled."""
        return self._capabilities["emodel"]

    @property
    def pad_text(self) -> bool:
        """Whether PAD values are represented as text."""
        return self._capabilities["pad_text"]

    @property
    def appraisal_type(self) -> Literal["none", "pre", "post", "both"]:
        """The type of emotional appraisal used."""
        return self._capabilities["appraisal_type"]

    @property
    def memory_enabled(self) -> bool:
        """Whether memory/history is enabled."""
        return self._capabilities["memory_enabled"]

    @property
    def emotional_episodes(self) -> bool:
        """Whether emotional episodes are tracked."""
        return self._capabilities["emotional_episodes"]

    # For backward compatibility with AgentCapabilities
    @property
    def capabilities(self) -> AgentCapabilityDict:
        """Return capabilities as a dictionary for compatibility."""
        return {
            "raw_input": self.raw_input,
            "emodel": self.emodel,
            "pad_text": self.pad_text,
            "appraisal_type": self.appraisal_type,
            "memory_enabled": self.memory_enabled,
            "emotional_episodes": self.emotional_episodes,
        }

    def to_dict(self) -> dict[str, str | int | AgentCapabilityDict]:
        """Convert the agent profile to a dictionary."""
        return {
            "agent_type": self.agent_type.value,
            "agent_id": self.agent_id,
            "plant_type": self.plant_type,
            "capabilities": self.capabilities,
        }

    @classmethod
    def get_capabilities_for_type(cls, agent_type: AgentType) -> AgentCapabilityDict:
        """Get capabilities dictionary for a specific agent type."""
        return cls._capabilities_map[agent_type].copy()
