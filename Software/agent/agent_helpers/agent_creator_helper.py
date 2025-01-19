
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