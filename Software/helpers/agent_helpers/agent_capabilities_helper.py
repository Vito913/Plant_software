from used_types import AgentCapabilities, AgentType

def get_agent_capabilities(agent_type: AgentType) -> AgentCapabilities:
    """Define agent capabilities based on agent type."""
    capabilities_map = {
        AgentType.SENSOR_RAW: AgentCapabilities(
            raw_input=True,
            emodel=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.BASIC_AGENT: AgentCapabilities(
            raw_input=False,
            emodel=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.POST_BASIC: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=False,
            appraisal_type="post",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.POST_BASIC_TEXT: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=True,
            appraisal_type="post",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.PRE_BASIC: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=False,
            appraisal_type="pre",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.PRE_BASIC_TEXT: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=True,
            appraisal_type="pre",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.BOTH_BASIC: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=False,
            appraisal_type="both",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.BOTH_BASIC_TEXT: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=False,
            emotional_episodes=False,
        ),
        AgentType.ADVANCE_EMOTIONAL: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=False,
            appraisal_type="both",
            memory_enabled=False,
            emotional_episodes=True,
        ),
        AgentType.ADVANCE_EMOTIONAL_TEXT: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            emotional_episodes=True,
        ),
        AgentType.COMPLEX: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=False,
            appraisal_type="both",
            memory_enabled=True,
            emotional_episodes=True,
        ),
        AgentType.COMPLEX_TEXT: AgentCapabilities(
            raw_input=False,
            emodel=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            emotional_episodes=True,
        ),
    }
    return capabilities_map[agent_type]

