
from typing import Any
from agent.agent import PlantAgent
from used_types.agent_types import AgentConfig, AgentType

def create_agent(config: AgentConfig, agent_type: AgentType) -> PlantAgent:
    """Creates progressively capable agents based on configuration"""
    base_params: dict[str, Any] = {
        "plant_type": config.plant_type,
        "llm": config.llm,
        "agent_id": config.agent_id,
        "tools": config.tools,
        "capabilities": config.capabilities,
        "emotional_model": config.emotional_model,
    }

    match agent_type:
        case AgentType.SENSOR_RAW:
            if config.capabilities.input_type != "raw":
                raise ValueError("Raw input capability required")
            return PlantAgent(**base_params)

        case AgentType.BASIC_AGENT:
            if config.capabilities.input_type != "processed":
                raise ValueError("Processed input capability required") 
            return PlantAgent(**base_params)

        case AgentType.POST_BASIC:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal_type == "post",
                config.emotional_model
            ]):
                raise ValueError("Post-appraisal PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.POST_BASIC_TEXT:
            if not all([
                config.capabilities.input_type == "processed", 
                config.capabilities.pad_values,
                config.capabilities.appraisal,
                config.capabilities.appraisal_type == "post",
                config.emotional_model
            ]):
                raise ValueError("Post-appraisal text PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.PRE_BASIC:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal_type == "pre",
                config.emotional_model
            ]):
                raise ValueError("Pre-appraisal PAD capabilities required") 
            return PlantAgent(**base_params)

        case AgentType.PRE_BASIC_TEXT:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal,
                config.capabilities.appraisal_type == "pre",
                config.emotional_model
            ]):
                raise ValueError("Pre-appraisal text PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.BOTH_BASIC:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal_type == "both",
                config.emotional_model
            ]):
                raise ValueError("Both pre/post appraisal PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.BOTH_BASIC_TEXT:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal,
                config.capabilities.appraisal_type == "both",
                config.emotional_model
            ]):
                raise ValueError("Both pre/post appraisal text PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.ADVANCE_EMOTIONAL:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal_type == "both",
                config.capabilities.emotional_episodes,
                config.emotional_model
            ]):
                raise ValueError("Advanced emotional capabilities required")
            return PlantAgent(**base_params)

        case AgentType.ADVANCE_EMOTIONAL_TEXT:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal,
                config.capabilities.appraisal_type == "both",
                config.capabilities.emotional_episodes,
                config.capabilities.memory_enabled,
                config.emotional_model
            ]):
                raise ValueError("Advanced emotional text capabilities required")
            return PlantAgent(**base_params)

        case AgentType.COMPLEX:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal_type == "both",
                config.capabilities.emotional_episodes,
                config.capabilities.memory_enabled,
                config.emotional_model
            ]):
                raise ValueError("Complex agent capabilities required")
            return PlantAgent(**base_params)

        case AgentType.COMPLEX_TEXT:
            if not all([
                config.capabilities.input_type == "processed",
                config.capabilities.pad_values,
                config.capabilities.appraisal,
                config.capabilities.appraisal_type == "both",
                config.capabilities.emotional_episodes,
                config.capabilities.memory_enabled,
                config.emotional_model
            ]):
                raise ValueError("Complex text agent capabilities required")
            return PlantAgent(**base_params)