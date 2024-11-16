import json
import logging
from typing import Any
from agent.agent_types import PadValues
from database import Database
from errors.custom_errors import DatabaseError

logger = logging.getLogger(__name__)

########## Database getters ##########
def get_latest_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float | None:
    """Get the latest sensor reading for a given plant and sensor type.
    Output can look like this based on the sensor type:
        {'light': 450.0,
        'humidity': 65.5,
        'temperature': 22.3,
        'soil_moisture': 75.0,
        'shock': 0.0,
        'light_red': 245.5,
        'light_green': 300.2,
        'light_blue': 190.8,
        'light_clear': 400.0,
        'color_temperature': 5500.0}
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
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["value"] if result else None



def get_average_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float | None:
    """Get the average sensor reading for a given plant and sensor type over a specified time period.
    Output can look like this based on the sensor type:
        {'light': 450.0,
        'humidity': 65.5,
        'temperature': 22.3,
        'soil_moisture': 75.0,
        'shock': 0.0,
        'light_red': 245.5,
        'light_green': 300.2,
        'light_blue': 190.8,
        'light_clear': 400.0,
        'color_temperature': 5500.0}    
        """
    query = """
        SELECT AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["avg_value"] if result else None


def get_current_readings(db: Database, plant_id: int, interval:int=5) -> dict[str, float] | None:
    """Get current sensor readings for a given plant.
    
    """
    query = f"""
        SELECT s.sensor_type, AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL {interval} MINUTE
        GROUP BY s.sensor_type
    """
    result = db.execute_query(query, (plant_id,))
    if not result:
        logger.warning("No sensor readings found for plant_id %s", plant_id)
        return None

    readings = {}
    for row in result:
        if "sensor_type" in row and "avg_value" in row:
            readings[row["sensor_type"]] = row["avg_value"]
        else:
            logger.error("Unexpected query result format: %s", row)
            raise KeyError("Missing expected keys in query result")

    return readings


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
    Retrieves the latest light quality reading for a given plant from all light-related sensors.
        db (Database): The database connection object.
        plant_id (int): The ID of the plant to get readings for.
        list[dict[str, Any]]: A list of dictionaries containing the most recent light quality readings.
            Each dictionary has the following structure:
            {
                'sensor_type': str,  # One of: 'light_red', 'light_green', 'light_blue', 'light_clear', 'color_temperature'
                'value': float,      # The sensor reading value
                'timestamp': datetime # When the reading was taken
            }
    Example return value:
        [
            {'sensor_type': 'light_red', 'value': 245.5, 'timestamp': '2023-07-21 10:30:45'},
            {'sensor_type': 'light_green', 'value': 300.2, 'timestamp': '2023-07-21 10:30:45'},
            {'sensor_type': 'light_blue', 'value': 190.8, 'timestamp': '2023-07-21 10:30:45'},
            {'sensor_type': 'light_clear', 'value': 400.0, 'timestamp': '2023-07-21 10:30:45'},
            {'sensor_type': 'color_temperature': 5500.0, 'timestamp': '2023-07-21 10:30:45'}
        ]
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


########## Database setters ##########
def add_message_to_db_with_pad(
    db: Database,
    agent_id: int,
    content: str,
    sender: str,
    plant_id: int,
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
        INSERT INTO chat_history (agent_id, message_type, content, emotionality, summary, plant_id)
        VALUES (%s, %s, %s, %s, %s, %s)
        """
    try:
        emotionality_json = json.dumps(pad_values)
        params = (agent_id, sender, content, emotionality_json, summary, plant_id)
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
    agent_id: int,
    content: str,
    plant_id: int,
    sender: str,
) -> None:
    query = """
        INSERT INTO chat_history (agent_id, message_type, content, plant_id)
        VALUES (%s, %s, %s, %s)
        """
    try:
        params = (agent_id, sender, content, plant_id)
        db.execute_query(query, params)
        logger.info(
            "Added message to database: sender=%s, content=%s...", sender, content[:50]
        )
    except Exception as e:
        logger.error("Error adding message to database: %s", e)
        raise DatabaseError(
            message=f"Error adding message to database: {e}", query=query
        ) from e
