"""
Helper functions package initialization.
Exposes all helper functions organized by their modules.
"""
from .database_helper import (add_message_to_db_with_pad, get_average_sensor_reading,
                              get_current_readings, get_latest_sensor_reading,
                              get_light_quality_readings, check_shock_events, add_simple_message_to_db)
from .flagger_helper import (  # Environmental checks; Light specific checks; Calculations; Flag processing
    calculate_vpd, check_color_temperature, check_compound_conditions,
    check_draft, check_humidity, check_humidity_shock, check_light_levels,
    check_light_quality, check_rgb_balance, check_soil_moisture,
    check_temperature, get_messages_from_flags, process_flags)
from .initialization_helper import initialize_main
from .memory_helper import (manage_memory, summarize_chat,
                            summarize_chat_history, manage_chat_history)
from .time_helpers import check_if_night, get_time, get_time_of_day
from .tool_helper import get_access_token, get_plant_details, search_plants, format_interactions
from .emotion_helpers import ekman_to_pad, pad_to_text

__all__ = [
    # Memory management
    "summarize_chat",
    "summarize_chat_history",
    "manage_memory",
    "add_message_to_db_with_pad",
    "add_simple_message_to_db",
    "manage_chat_history",
    # Initialization
    "initialize_main",

    # Tool related
    "get_access_token",
    "search_plants",
    "get_plant_details",
    # Time related
    "get_time",
    "get_time_of_day",
    "check_if_night",
    # Sensor readings
    "get_latest_sensor_reading",
    "get_average_sensor_reading",
    "get_current_readings",
    "get_light_quality_readings",
    # Environmental checks
    "check_temperature",
    "check_humidity",
    "check_light_levels",
    "check_light_quality",
    "check_soil_moisture",
    "check_shock_events",
    "check_humidity_shock",
    "check_draft",
    "check_compound_conditions",
    # Light specific checks
    "check_color_temperature",
    "check_rgb_balance",
    # Calculations
    "calculate_vpd",
    # Flag processing
    "process_flags",
    "get_messages_from_flags",
    "format_interactions",
    # Emotion helpers
    "ekman_to_pad",
    "pad_to_text",
]
