import json
import logging
from typing import Any
from agent.types import PadValues
from database.database import Database
from errors.custom_errors import DatabaseError

logger = logging.getLogger(__name__)


def get_latest_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float | None:
    """Get the latest sensor reading for a given plant and sensor type."""
    query = """
        SELECT r.value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
        ORDER BY r.timestamp DESC
        LIMIT 1
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["value"] if result else None


def get_average_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float | None:
    """Get the average sensor reading for a given plant and sensor type."""
    query = """
        SELECT AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["avg_value"] if result else None


def add_message_to_db_with_pad(
    db: Database,
    plant_id: int,
    content: str,
    sender: str,
    pad_values: PadValues,
    summary: bool = False,
) -> None:
    """
    Add a message to the database.

    Args:
    db (Database): The database object.
    plant_id (int): The ID of the plant.
    content (str): The content of the message.
    sender (str): The sender of the message ('human', 'ai', or 'system').
    pad_values (Dict[str, float]): The PAD (Pleasure, Arousal, Dominance) values.
    summary (bool): Whether the message is a summary of the chat history.

    """
    query = """
        INSERT INTO chat_history (plant_id, message_type, content, emotionality, processed, summary)
        VALUES (%s, %s, %s, %s, TRUE, %s)
        """
    try:
        emotionality_json = json.dumps(pad_values)
        params = (plant_id, sender, content, emotionality_json, summary)
        db.execute_query(query, params)
        logger.info(
            "Added message to database: sender=%s, content=%s...", sender, content[:50]
        )
    except Exception as e:
        logger.error("Error adding message to database: %s", e)
        raise DatabaseError(
            message=f"Error adding message to database: {e}", query=query
        ) from e


def add_simple_message_to_db(
    db: Database,
    plant_id: int,
    content: str,
    sender: str,
) -> None:
    query = """
        INSERT INTO chat_history (plant_id, message_type, content, processed)
        VALUES (%s, %s, %s, TRUE)
        """
    try:
        params = (plant_id, sender, content)
        db.execute_query(query, params)
        logger.info(
            "Added message to database: sender=%s, content=%s...", sender, content[:50]
        )
    except Exception as e:
        logger.error("Error adding message to database: %s", e)
        raise DatabaseError(
            message=f"Error adding message to database: {e}", query=query
        ) from e

def get_current_readings(db: Database, plant_id: int) -> dict[str, float] | None:
    """Get current sensor readings for a given plant."""
    query = """
        SELECT s.sensor_type, AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL 5 MINUTE
        GROUP BY s.sensor_type
    """
    result = db.execute_query(query, (plant_id,))
    return {row["sensor_type"]: row["avg_value"] for row in result} if result else None


def check_shock_events(db: Database, plant_id: int) -> bool:
    """Check for sudden movements or vibrations"""
    # Get shock count in last 5 minutes
    shock_query = """
        SELECT COUNT(*) as shock_count
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = 'shock' 
        AND r.value = 1 
        AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL 1 MINUTE
    """
    shock_result = db.execute_query(shock_query, (plant_id,))
    shock_count = shock_result[0]["shock_count"] if shock_result else 0

    if shock_count > 0:
        # Reset shock values to 0
        update_query = """
            UPDATE reading
            JOIN sensor ON reading.sensor_id = sensor.sensor_id  
            SET reading.value = 0
            WHERE sensor.sensor_type = 'shock' 
            AND sensor.plant_id = %s
            AND reading.timestamp >= NOW() - INTERVAL 2 MINUTE
        """
        db.execute_query(update_query, (plant_id,))
        return True
    return False


def get_light_quality_readings(db: Database, plant_id: int) -> list[dict[str, Any]]:
    """
    Retrieves the last 10 light quality readings for a given plant.

    Args:
        db: DatabaseConnection object.
        plant_id: The ID of the plant.

    Returns:
        A list of dictionaries containing the light quality reading.
    """
    query = """
    SELECT s.sensor_type, r.value, r.timestamp
    FROM reading r
    JOIN sensor s ON r.sensor_id = s.sensor_id
    WHERE s.plant_id = %s 
    AND s.sensor_type IN ('light_red', 'light_green', 'light_blue', 'light_clear', 'color_temperature')
    ORDER BY r.timestamp DESC
    LIMIT 1
    """
    return db.execute_query(query, (plant_id,))
