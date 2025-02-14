"""Database getter functions for retrieving sensor and chat data from the database.

This module provides a collection of functions for retrieving various types of data
from the database, including sensor readings, chat history, and plant information.
"""

import logging
from typing import cast

from used_types import ChatMessage, SensorInfo, SensorResults

from .database_instance import Database
from .database_setters import update_shock

logger = logging.getLogger(__name__)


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
        ORDER BY r.timestamp DESC
        LIMIT 1
    """
    try:
        result = db.execute_query(query, (sensor_type, plant_id, minutes))
        if not result:
            logger.warning("reading not found for plant_id %s and sensor_type %s", plant_id, sensor_type)
            return 0.0
        return float(result[0]["value"])
    except Exception as e:
        logger.error("Error retrieving individual sensor reading: %s", e)
        raise


def get_full_average_reading(db: Database, plant_id: int) -> SensorResults | None:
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
    try:
        result = db.execute_query(query, (plant_id,))
        if not result:
            logger.warning("No average sensor readings found for plant_id %s", plant_id)
            return None

        return cast(SensorResults, {row["sensor_type"]: float(row["avg_value"]) for row in result})

    except Exception as e:
        logger.error("Error retrieving average readings: %s", e)
        raise


def get_average_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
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
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    try:

        result = db.execute_query(query, (sensor_type, plant_id, minutes))
        logger.debug("Average readings: %s", result)
        if not result:
            logger.warning("No average sensor readings found for plant_id %s and sensor_type %s", plant_id, sensor_type)
            return None
        return float(result[0]["avg_value"])
    except Exception as e:
        logger.error("Error retrieving average sensor reading: %s", e)
        return None

def get_current_reading(
    db: Database, plant_id: int, interval: int = 5
) -> SensorInfo | None:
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
        FROM sensor s
        LEFT JOIN reading r ON s.sensor_id = r.sensor_id
        AND r.reading_id IN (
            SELECT MAX(reading_id)
            FROM reading r2
            WHERE r2.timestamp >= NOW() - INTERVAL %s MINUTE
            GROUP BY sensor_id
        )
        WHERE s.plant_id = %s
    """
    
    try:
        result = db.execute_query(query, (interval, plant_id))
        
        if not result:
            logger.warning("No current sensor readings found for plant_id %s", plant_id)
            return None

        readings = {}
        for row in result:
            if row["value"] is not None:
                readings[row["sensor_type"]] = float(row["value"])
        
        logger.debug("Current readings: %s", readings)
        return cast(SensorInfo, readings) if readings else None
            
    except Exception as e:
        logger.error("Error retrieving current readings: %s", e)
        return None


def check_shock_events(current_shock: int | float, db: Database, plant_id: int) -> bool:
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


def get_all_chat_history(db: Database, plant_id: int) -> list[ChatMessage]:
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
        return cast(list[ChatMessage], response)
    except Exception as e:
        logger.error("Error retrieving chat history: %s", e)
        return []


def get_specific_agent_chat(
    db: Database, plant_id: int, agent_id: int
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
    try:
        response = db.execute_query(query, (plant_id, agent_id))
        return cast(list[ChatMessage], response)

    except Exception as e:
        logger.error("Error retrieving specific agent chat history: %s", e)
        return []


def get_all_sensor_information(db: Database, plant_id: int) -> list[SensorInfo]:
    """Get all sensor information for a given plant.


    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        List of dictionaries containing sensor information and readings
    """
    query = """
        SELECT s.sensor_id, s.sensor_type, r.value, r.timestamp
        FROM sensor s
        JOIN reading r ON s.sensor_id = r.sensor_id
        WHERE s.plant_id = %s
        ORDER BY r.timestamp DESC
    """
    result = db.execute_query(query, (plant_id,))
    if not result:
        logger.warning("No sensor information found for plant_id %s", plant_id)
        return []
    return cast(list[SensorInfo], result)

def get_trend_data(db: Database, plant_id: int, hours: int) -> list[dict]:
    query = """
        SELECT 
            s.sensor_type,
            AVG(r.value) as avg_value,
            STDDEV(r.value) as std_dev,
            MIN(r.value) as min_value,
            MAX(r.value) as max_value,
            COUNT(*) as reading_count
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s 
        AND r.timestamp >= NOW() - INTERVAL %s HOUR
        GROUP BY s.sensor_type
    """
    result = db.execute_query(query, (plant_id, hours))
    if not result:
        logger.debug("No sensor trend data found for plant_id %s in the last %s hours", plant_id, hours)
        return []
    return result