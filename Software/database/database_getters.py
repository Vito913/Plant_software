"""Database getter functions for retrieving sensor and chat data from the database.

This module provides a collection of functions for retrieving various types of data
from the database, including sensor readings, chat history, and plant information.
"""

import logging
from datetime import datetime
from typing import TypedDict, Literal, cast

from .database_instance import Database
from .database_setters import update_shock

logger = logging.getLogger(__name__)

# Custom Types
class LightQualityReading(TypedDict):
    sensor_type: Literal['light_red', 'light_green', 'light_blue', 'light_clear', 'color_temperature']
    value: float
    timestamp: datetime

class ChatMessage(TypedDict):
    chat_id: int
    agent_id: int
    message_type: str
    content: str
    timestamp: datetime
    emotionality: float | None

class SensorInfo(TypedDict):
    sensor_id: int
    sensor_type: str
    value: float
    timestamp: datetime

########## Database getters ##########

def get_individual_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float:
    """Get the latest sensor reading for a given plant and sensor type.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        sensor_type: Type of sensor to query
        minutes: Time window in minutes to look back (default: 5)

    Returns:
        The most recent sensor reading value

    Raises:
        ValueError: If no sensor readings are found for the given parameters
    """
    query = """
        SELECT r.value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
        AND r.timestamp = (
            SELECT MAX(r2.timestamp)
            FROM reading r2
            JOIN sensor s2 ON r2.sensor_id = s2.sensor_id
            WHERE s2.sensor_type = s.sensor_type
            AND s2.plant_id = s.plant_id
            AND r2.timestamp >= NOW() - INTERVAL %s MINUTE
        )
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes, minutes))
    if not result:
        raise ValueError(f"No sensor readings found for plant_id {plant_id} and sensor_type {sensor_type}")
    return result[0]["value"]

def get_full_average_reading(db: Database, plant_id: int) -> dict[str, float]:
    """Get the average reading for all sensors for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        Dictionary mapping sensor types to their average values

    Raises:
        ValueError: If no average sensor readings are found
    """
    query = """
        SELECT s.sensor_type, AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        GROUP BY s.sensor_type
    """
    result = db.execute_query(query, (plant_id,))
    if not result:
        return {}
    return {row["sensor_type"]: row["avg_value"] for row in result}

def get_average_sensor_reading(
    db: Database,
    plant_id: int,
    sensor_type: str,
    minutes: int = 5
) -> float | None:
    """Get the average sensor reading for a given plant and sensor type.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        sensor_type: Type of sensor to query
        minutes: Time window in minutes to look back (default: 5)

    Returns:
        Average sensor value or None if no readings found
    """
    query = """
        SELECT AVG(r.value) as avg_value
        FROM (
            SELECT r2.value
            FROM reading r2
            JOIN sensor s2 ON r2.sensor_id = s2.sensor_id
            WHERE s2.sensor_type = %s AND s2.plant_id = %s
            AND r2.timestamp >= NOW() - INTERVAL %s MINUTE
        ) r
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    logger.debug("Average readings: %s", result)
    
    # Explicitly handle all possible cases
    if result is None:
        return None
    if len(result) == 0:
        return None
    if result[0]["avg_value"] is None:
        return None
        
    return float(result[0]["avg_value"])

def get_current_readings(
    db: Database,
    plant_id: int,
    interval: int = 5
) -> dict[str, float]:
    """Get current sensor readings for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        interval: Time window in minutes to look back (default: 5)

    Returns:
        Dictionary mapping sensor types to their current values
    """
    query = """
        SELECT s.sensor_type, r.value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
        AND r.timestamp = (
            SELECT MAX(r2.timestamp)
            FROM reading r2
            JOIN sensor s2 ON r2.sensor_id = s2.sensor_id
            WHERE s2.sensor_type = s.sensor_type
            AND s2.plant_id = s.plant_id
            AND r2.timestamp >= NOW() - INTERVAL %s MINUTE
        )
    """
    result = db.execute_query(query, (plant_id, interval, interval))
    logger.debug("Current readings: %s", result)
    if result is None:
        return {}
    readings: dict[str, float] = {}
    for row in result:
        readings[row["sensor_type"]] = row["value"]
    return readings

def check_shock_events(
    current_shock: int | float,
    db: Database,
    plant_id: int
) -> bool:
    """Check for sudden movements or vibrations.

    Args:
        current_shock: Current shock value to check
        db: Database connection instance
        plant_id: ID of the plant to check

    Returns:
        True if shock event detected, False otherwise
    """
    shock_count = current_shock if current_shock else 0
    if shock_count > 0:
        update_shock(db, plant_id)
        return True
    return False

def get_light_quality_readings(
    db: Database,
    plant_id: int
) -> list[LightQualityReading]:
    """Retrieve the latest light quality readings for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        List of light quality readings including red, green, blue, clear, and color temperature
    """
    # Use a subquery to get latest timestamp for each sensor type
    query = """
        SELECT s.sensor_type, r.value, r.timestamp
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s 
        AND s.sensor_type IN (
            'light_red', 'light_green', 'light_blue',
            'light_clear', 'color_temperature'
        )
        AND r.timestamp = (
            SELECT MAX(r2.timestamp)
            FROM reading r2
            JOIN sensor s2 ON r2.sensor_id = s2.sensor_id
            WHERE s2.sensor_type = s.sensor_type
            AND s2.plant_id = s.plant_id
        )
    """
    result = db.execute_query(query, (plant_id,))
    return cast(list[LightQualityReading], result if result else [])

def get_all_chat_history(
    db: Database,
    plant_id: int
) -> list[ChatMessage]:
    """Get the complete chat history for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        List of chat messages in chronological order
    """
    query = """
        SELECT chat_id, agent_id, message_type, content,
               timestamp, emotionality
        FROM chat_history
        WHERE plant_id = %s
        ORDER BY timestamp DESC
    """
    try:
        response = db.execute_query(query, (plant_id,))
        return cast(list[ChatMessage], response if response else [])
    except Exception as e:
        logger.error("Error retrieving chat history: %s", e)
        return []

def get_specific_agent_chat(
    db: Database,
    plant_id: int,
    agent_id: int
) -> list[ChatMessage]:
    """Get chat history for a specific agent.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        agent_id: ID of the agent to query

    Returns:
        List of chat messages from the specified agent
    """
    query = """
        SELECT chat_id, message_type, content, timestamp, emotionality
        FROM chat_history
        WHERE plant_id = %s AND agent_id = %s
        ORDER BY timestamp DESC
    """
    result = db.execute_query(query, (plant_id, agent_id))
    return cast(list[ChatMessage], result if result else [])

def get_all_sensor_information(
    db: Database,
    plant_id: int
) -> list[SensorInfo]:
    """Get all sensor information for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        List of dictionaries containing sensor information and most recent readings
    """
    query = """
        SELECT s.sensor_id, s.sensor_type, r.value, r.timestamp
        FROM sensor s
        LEFT JOIN reading r ON s.sensor_id = r.sensor_id
        AND r.timestamp = (
            SELECT MAX(r2.timestamp)
            FROM reading r2
            WHERE r2.sensor_id = s.sensor_id
        )
        WHERE s.plant_id = %s
    """
    result = db.execute_query(query, (plant_id,))
    return cast(list[SensorInfo], result if result else [])