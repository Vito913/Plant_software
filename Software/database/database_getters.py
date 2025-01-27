import logging
from typing import Any
from .database_instance import Database
from .database_setters import update_shock
logger = logging.getLogger(__name__)

########## Database getters ##########
def get_individual_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float:
    """Get the latest sensor reading for a given plant and sensor type.
    Output can look like this based on the sensor type:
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
    return result[0]["value"]

def get_full_average_reading(db: Database, plant_id: int) -> dict[str, float]:
    """Get the average reading for all sensors for a given plant."""
    query = """
        SELECT s.sensor_type, AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        GROUP BY s.sensor_type
    """
    result = db.execute_query(query, (plant_id,))
    return {row["sensor_type"]: row["avg_value"] for row in result}

def get_average_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float | None:
    """Get the average sensor reading for a given plant and sensor type over a specified time period.
    Output can look like this based on the sensor type:
        {'light': 450.0}
        """
    query = """
        SELECT AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    logger.debug("Current readings: %s", result)
    if not result:
        logger.debug("No sensor readings found for plant_id %s", plant_id)
        return None

    return result[0]["avg_value"] 


def get_current_readings(db: Database, plant_id: int, interval:int=5) -> dict[str, float]:
    """Get current sensor readings for a given plant."""
    query = f"""
        SELECT s.sensor_type, r.value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL {interval} MINUTE
        ORDER BY r.timestamp DESC
        LIMIT 1
    """
    result = db.execute_query(query, (plant_id,))
    logger.debug("Current readings: %s", result)
    if not result:
        logger.debug("No sensor readings found for plant_id %s", plant_id)
        return {}

    readings:dict[str,float] = {}
    for row in result:
        if "sensor_type" in row and "value" in row:
            readings[row["sensor_type"]] = row["value"]
        else:
            raise KeyError("Missing expected keys in query result")
    return readings


def check_shock_events(current_shock: int | float,db: Database, plant_id: int) -> bool:
    """Check for sudden movements or vibrations"""

    shock_count = current_shock if current_shock else 0

    if shock_count > 0:
        # Reset shock values to 0
        update_shock(db, plant_id)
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

def get_all_chat_history(db: Database, plant_id: int) -> list[dict[str, Any]]:
    """Get the full chat history for a given plant."""
    query = """
        SELECT chat_id, agent_id, message_type, content, timestamp, emotionality
        FROM chat
        WHERE plant_id = %s
        ORDER BY timestamp DESC
    """
    return db.execute_query(query, (plant_id,))

def get_specific_agent_chat(db:Database,plant_id:int, agent_id:int):
    """Get the full chat history for a given agent."""
    query = """
        SELECT chat_id, message_type, content, timestamp, emotionality
        FROM chat
        WHERE plant_id = %s AND agent_id = %s
        ORDER BY timestamp DESC
    """
    return db.execute_query(query, (plant_id, agent_id))

def get_all_sensor_information(db:Database, plant_id:int):
    """Get all sensor information for a given plant."""
    query = """
        SELECT s.sensor_id, s.sensor_type, r.value, r.timestamp
        FROM sensor s
        JOIN reading r ON s.sensor_id = r.sensor_id
        WHERE s.plant_id = %s
        ORDER BY r.timestamp DESC
    """
    return db.execute_query(query, (plant_id,))