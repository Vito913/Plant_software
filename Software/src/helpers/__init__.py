"""This module provides various helper functions and constants for the project."""

from pathlib import Path

from .emotion_helpers import ekman_to_pad, pad_to_text
from .flagger_helper import (
    calculate_vpd,
    check_compound_conditions,
    check_draft,
    check_humidity,
    check_humidity_spike,
    check_light_levels,
    check_soil_moisture,
    check_temperature,
    process_flags,
    update_average_soil_moisture,
)
from .memory_helper import (
    manage_chat_history,
    save_data_to_file,
    save_flags_to_file,
    summarize_chat_history,
)
from .time_helpers import (
    get_formatted_time,
    get_time,
    get_time_of_day,
    set_current_time,
    reset_time_override,
    ensure_timezone_aware,
)
from .tool_helper import (
    format_interactions,
    get_access_token,
    get_plant_details,
    search_plants,
    SensorDataTool,
    TimeNowTool,
    PlantInformationTool,
    RecentInteractionsTool,
    RememberTool,
    EmotionalSearchTool,
    EmotionalStateTool,
    CheckLightColoursTool,
    FullSearchTool,
    FlagBasedSensorDataTool,
)


# Time helpers
__all__ = [
    "ensure_timezone_aware",
    "get_formatted_time",
    "get_time",
    "get_time_of_day",
    "reset_time_override",
    "set_current_time",
]

# Emotion helpers
__all__ += [
    "ekman_to_pad",
    "pad_to_text",
]

# Environment monitoring and flagging
__all__ += [
    "calculate_vpd",
    "check_compound_conditions",
    "check_draft",
    "check_humidity",
    "check_humidity_spike",
    "check_light_levels",
    "check_soil_moisture",
    "check_temperature",
    "process_flags",
    "update_average_soil_moisture",
]

# File operation helpers
__all__ += [
    "save_data_to_file",
    "save_flags_to_file",
]
# Tool helpers
__all__ += [
    "format_interactions",
    "get_access_token",
    "get_plant_details",
    "search_plants",
]

# Tools
__all__ += [
    "CheckLightColoursTool",
    "EmotionalSearchTool",
    "EmotionalStateTool",
    "FlagBasedSensorDataTool",
    "FullSearchTool",
    "PlantInformationTool",
    "RecentInteractionsTool",
    "RememberTool",
    "SensorDataTool",
    "TimeNowTool",
]

# Memory management
__all__ += [
    "manage_chat_history",
    "summarize_chat_history",
]
