"""Database package for managing plant data, MQTT connections, and vector storage."""

# Core database components
from .database_instance import Database
from .chroma_manager import ChromaManager
from .mqtt_manager import MQTTService

# Helper functions
from .database_getters import (
    get_light_quality_readings,
    get_individual_sensor_reading,
    get_average_sensor_reading,
    get_current_readings,
    check_shock_events,
    get_full_average_reading,
    get_all_sensor_information,
    get_specific_agent_chat,
    get_all_chat_history
)

from .database_setters import (
    add_message_to_db,
    update_shock,
    add_sensors_to_plant,
)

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
    "get_light_quality_readings",
    "get_individual_sensor_reading",
    "get_average_sensor_reading",
    "get_current_readings",
    "check_shock_events",
    "get_full_average_reading",
    "get_all_sensor_information",
    "get_specific_agent_chat",
]
