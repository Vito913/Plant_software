"""Database package for managing plant data, MQTT connections, and vector storage."""

# Core database components
from .database import Database
from .chroma_manager import ChromaManager
from .mqtt_manager import (
    MQTTService,
    add_new_plant,
    add_sensors_to_plant,
)

# Helper functions
from .database_helper import (
    add_message_to_db_with_pad,
    add_simple_message_to_db,
    get_light_quality_readings,
    get_latest_sensor_reading,
    get_average_sensor_reading,
    get_current_readings,
    check_shock_events,
)

__all__ = [
    # Core classes
    "Database",
    "ChromaManager",
    "MQTTService",
    
    # Plant management functions
    "add_new_plant",
    "add_sensors_to_plant",
    
    # Message helper functions
    "add_message_to_db_with_pad",
    "add_simple_message_to_db",
    
    # Sensor reading functions
    "get_light_quality_readings",
    "get_latest_sensor_reading",
    "get_average_sensor_reading",
    "get_current_readings",
    "check_shock_events",
]