from used_types import AgentCapabilities, AgentType

def get_agent_capabilities(agent_type: AgentType) -> AgentCapabilities:
    """Define agent capabilities based on agent type."""
    capabilities_map = {
        AgentType.SENSOR_RAW: AgentCapabilities(
            input_type="raw",
            pad_values=False,
            audio_input=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.SENSOR_PROCESSED: AgentCapabilities(
            input_type="processed",
            pad_values=False,
            audio_input=False,
            pad_text=False,
            appraisal_type="none",
            emotional_episodes=False,
            memory_enabled=False,
        ),
        AgentType.PAD_BASIC: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            audio_input=False,
            appraisal_type="post",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.PAD_TEXT: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="post",
            audio_input=False,
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            audio_input=False,
            appraisal_type="both",
            memory_enabled=True,
            emotional_episodes=True,
        ),
        AgentType.APPRAISE_BEFORE: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            audio_input=False,
            appraisal_type="both",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.APPRAISE_BEFORE_TEXT_PAD: AgentCapabilities(
            input_type="processed",
            pad_text=True,
            pad_values=False,
            audio_input=False,
            appraisal_type="both",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.PAD_COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            audio_input=False,
            appraisal_type="both",
            memory_enabled=True,
            emotional_episodes=True,
        )
    }
    return capabilities_map[agent_type]

