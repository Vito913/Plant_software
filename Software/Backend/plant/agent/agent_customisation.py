"""Used to create different agents"""

from agent.agent import PlantAgent
from agent.agent_types import AgentType, AgentCapabilities, AgentConfig

def get_agent_capabilities(agent_type: AgentType) -> AgentCapabilities:
    """Define agent capabilities based on agent type."""
    capabilities_map = {
        AgentType.SENSOR_RAW: AgentCapabilities(
            input_type="raw",
            pad_values=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            available_tools=[],  # Remove tools from capabilities
            agent_type=AgentType.SENSOR_RAW,
        ),
        AgentType.SENSOR_PROCESSED: AgentCapabilities(
            input_type="processed",
            pad_values=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            available_tools=[],
            agent_type=AgentType.SENSOR_PROCESSED,
        ),
        AgentType.PAD_BASIC: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            appraisal_type="post",
            memory_enabled=False,
            available_tools=[],
            agent_type=AgentType.PAD_BASIC,
        ),
        AgentType.PAD_TEXT: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="post",
            memory_enabled=False,
            available_tools=[],
            agent_type=AgentType.PAD_TEXT,
        ),
        AgentType.COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            available_tools=[],
            agent_type=AgentType.COMPLEX,
        ),
        AgentType.APPRAISE_BEFORE: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            appraisal_type="both",
            memory_enabled=False,
            available_tools=[],
            agent_type=AgentType.APPRAISE_BEFORE,
        ),
        AgentType.APPRAISE_BEFORE_TEXT_PAD: AgentCapabilities(
            input_type="processed",
            pad_text=True,
            pad_values=False,
            appraisal_type="both",
            memory_enabled=False,
            available_tools=[],
            agent_type=AgentType.APPRAISE_BEFORE_TEXT_PAD,
        ),
        AgentType.PAD_COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            available_tools=[],
            agent_type=AgentType.PAD_COMPLEX,
        ),
    }
    return capabilities_map[agent_type]


def create_agent(config: AgentConfig) -> "PlantAgent":
    """Creates progressively capable agents based on configuration"""
    base_params = {
        "plant_id": config.plant_id,
        "plant_type": config.plant_type,
        "llm": config.llm,
        "capabilities": config.capabilities,
        "emotional_model": config.emotional_model,
        "chroma_manager": config.chroma_manager,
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
            return PlantAgent(**base_params)
