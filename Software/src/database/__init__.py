"""Database package for managing plant data, MQTT connections, and vector storage."""

# Core database components
from .chroma_manager import ChromaManager

# Helper functions
from .database_getters import (
    get_all_chat_history,
    get_all_sensor_information,
    get_average_sensor_reading,
    get_current_readings,
    get_full_average_reading,
    get_individual_sensor_reading,
    get_specific_agent_chat,
    get_trend_data,
)
from .database_instance import Database
from .database_setters import (
    add_message_to_db,
    add_sensors_to_plant,
    update_shock,
)
from .mqtt_manager import MQTTService

__all__ = [
    # Core classes
    "Database",
    "ChromaManager",
    "MQTTService",
    # Plant management functions
    "add_sensors_to_plant",
    # Message helper functions
    "add_message_to_db",
    "update_shock",
    "get_all_chat_history",
    # Sensor reading functions
    "get_individual_sensor_reading",
    "get_average_sensor_reading",
    "get_current_readings",
    "get_full_average_reading",
    "get_all_sensor_information",
    "get_specific_agent_chat",
    "get_trend_data",
]
