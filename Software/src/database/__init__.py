"""Database package for managing plant data, MQTT connections, and vector storage."""

# Core database components
from .chroma_manager import ChromaManager

# Helper functions
from .database_getters import (
    get_all_chat_history,
    get_all_sensor_information,
    get_average_sensor_reading,
    get_current_readings,
    get_formatted_sensor_data,
    get_full_average_reading,
    get_individual_sensor_reading,
    get_specific_agent_chat,
    get_trend_data,
    get_light_color_data,
)
from .database_instance import Database
from .database_setters import (
    add_message_to_db,
    add_sensors_to_plant,
    update_shock,
)
from .mqtt_manager import MQTTService

# Core classes
__all__ = [
    "ChromaManager",
    "Database",
    "MQTTService",
]
# Plant management functions
__all__ += [
    "add_sensors_to_plant",
]
# Message helper functions
__all__ += [
    "add_message_to_db",
    "get_all_chat_history",
    "update_shock",
]
# Sensor reading functions
__all__ += [
    "get_all_sensor_information",
    "get_average_sensor_reading",
    "get_current_readings",
    "get_formatted_sensor_data",
    "get_full_average_reading",
    "get_individual_sensor_reading",
    "get_light_color_data",
    "get_specific_agent_chat",
    "get_trend_data",
]
