"""Used to create different agents"""
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Literal
from langchain_openai import ChatOpenAI
from agent.agent import PlantAgent
from agent.tool_management import get_tools, basic_tools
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
    available_tools: list[Callable]
    agent_type: AgentType


def get_agent_tools(agent_type: AgentType) -> list[Callable]:
    """Progressive tool access based on agent type"""
    tool_map = {
        AgentType.SENSOR_RAW: basic_tools(),
        AgentType.SENSOR_PROCESSED: basic_tools(),
        AgentType.PAD_BASIC: basic_tools(),
        AgentType.PAD_TEXT: basic_tools(),
        AgentType.APPRAISE_BEFORE: basic_tools(),
        AgentType.APPRAISE_BEFORE_TEXT_PAD: basic_tools(),
        AgentType.COMPLEX: get_tools(),
        AgentType.PAD_COMPLEX: get_tools(),
    }
    return tool_map[agent_type]


def get_agent_capabilities(agent_type: AgentType) -> AgentCapabilities:
    """Progressive capabilities based on agent type"""
    capabilities_map = {
        AgentType.SENSOR_RAW: AgentCapabilities(
            input_type="raw",
            pad_values=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            available_tools=get_agent_tools(AgentType.SENSOR_RAW),
            agent_type=AgentType.SENSOR_RAW,
        ),
        AgentType.SENSOR_PROCESSED: AgentCapabilities(
            input_type="processed",
            pad_values=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            available_tools=get_agent_tools(AgentType.SENSOR_PROCESSED),
            agent_type=AgentType.SENSOR_PROCESSED,
        ),
        AgentType.PAD_BASIC: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            appraisal_type="post",
            memory_enabled=False,
            available_tools=get_agent_tools(AgentType.PAD_BASIC),
            agent_type=AgentType.PAD_BASIC,
        ),
        AgentType.PAD_TEXT: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="post",
            memory_enabled=False,
            available_tools=get_agent_tools(AgentType.PAD_TEXT),
            agent_type=AgentType.PAD_TEXT,
        ),
        AgentType.COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            available_tools=get_agent_tools(AgentType.COMPLEX),
            agent_type=AgentType.COMPLEX,
        ),
        AgentType.APPRAISE_BEFORE: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            appraisal_type="both",
            memory_enabled=False,
            available_tools=get_agent_tools(AgentType.APPRAISE_BEFORE),
            agent_type=AgentType.APPRAISE_BEFORE,
        ),
        AgentType.APPRAISE_BEFORE_TEXT_PAD: AgentCapabilities(
            input_type="processed",
            pad_text=True,
            pad_values=False,
            appraisal_type="both",
            memory_enabled=False,
            available_tools=get_agent_tools(AgentType.APPRAISE_BEFORE_TEXT_PAD),
            agent_type=AgentType.APPRAISE_BEFORE_TEXT_PAD,
        ),
        AgentType.PAD_COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            available_tools=get_agent_tools(AgentType.PAD_COMPLEX),
            agent_type=AgentType.PAD_COMPLEX,
        ),
    }
    return capabilities_map[agent_type]


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for creating agents"""
    plant_id: int
    plant_type: str
    llm: ChatOpenAI
    capabilities: AgentCapabilities
    emotional_model: EmotionalResponse | None = None
    chroma_manager: ChromaManager | None = None
    selected_tools: list[Callable] | None = None


def create_agent(config: AgentConfig) -> "PlantAgent":
    """Creates progressively capable agents based on configuration"""
    # Get default tools based on agent type if none specified
    tools = config.selected_tools or config.capabilities.available_tools

    base_params = {
        "plant_id": config.plant_id,
        "plant_type": config.plant_type,
        "llm": config.llm,
        "capabilities": config.capabilities,
        "emotional_model": None,
        "chroma_manager": None,
        "tools": tools,
    }

    match config.capabilities.agent_type:
        case AgentType.SENSOR_RAW:
            return PlantAgent(**base_params)

        case AgentType.SENSOR_PROCESSED:
            if config.capabilities.input_type != "processed":
                raise ValueError("Processed input capability required")
            return PlantAgent(**base_params)

        case AgentType.PAD_BASIC:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.emotional_model,
                ]
            ):
                raise ValueError("PAD values and emotional model required")
            base_params["emotional_model"] = config.emotional_model
            return PlantAgent(**base_params)

        case AgentType.PAD_TEXT:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.pad_text,
                    config.emotional_model,
                ]
            ):
                raise ValueError("PAD text capabilities required")
            base_params["emotional_model"] = config.emotional_model
            return PlantAgent(**base_params)

        case AgentType.COMPLEX:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.pad_text,
                    config.capabilities.memory_enabled,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Complex agent requires all capabilities")
            base_params.update(
                {
                    "emotional_model": config.emotional_model,
                    "tools": config.selected_tools
                    if config.selected_tools
                    else get_tools(),
                }
            )
            return PlantAgent(**base_params)

        case AgentType.APPRAISE_BEFORE:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Pre-appraisal capabilities required")
            base_params["emotional_model"] = config.emotional_model
            return PlantAgent(**base_params)

        case AgentType.APPRAISE_BEFORE_TEXT_PAD:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_text,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Pre-appraisal text PAD capabilities required")
            base_params["emotional_model"] = config.emotional_model
            return PlantAgent(**base_params)

        case AgentType.PAD_COMPLEX:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.memory_enabled,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("PAD Complex agent requires all capabilities")
            base_params.update(
                {
                    "emotional_model": config.emotional_model,
                    "tools": config.selected_tools
                    if config.selected_tools
                    else get_tools(),
                }
            )
            return PlantAgent(**base_params)
