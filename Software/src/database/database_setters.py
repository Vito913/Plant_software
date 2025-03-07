"""Database setter functions for adding and updating data in the database."""

import json
import logging

from src.errors import DatabaseError
from src.used_types import PadValues
from src.utils.logging_config import get_component_logger

from .database_instance import Database

logger = get_component_logger("database", "setters", level=logging.INFO)


def add_message_to_db(
    db: Database,
    agent_id: int,
    plant_id: int,
    content: str,
    sender: str,
    used_tools: list[str] | None = None,
    pad_values: PadValues | None = None,
    pre_pad_values: PadValues | None = None,
    summary: bool = False,
) -> None:
    """Add a message to the chat history database with optional metadata."""
    data = {
        "agent_id": agent_id,
        "message_type": sender,
        "content": content,
        "plant_id": plant_id,
        "summary": summary,
    }

    if pad_values is not None:
        data["emotionality"] = json.dumps(pad_values)
    if used_tools is not None:
        data["tools_used"] = json.dumps(used_tools)
    if pre_pad_values is not None:
        data["pre_emotionality"] = json.dumps(pre_pad_values)
    try:
        db.insert_data("chat_history", data)
        logger.info("Added message to database: sender=%s, content=%s...", sender, content[:50])
    except Exception as e:
        logger.error("Error adding message to database: %s", e)
        raise DatabaseError(f"Error adding message to database: {e}") from e


def update_shock(db: Database, plant_id: int) -> None:
    update_query = """
            UPDATE reading
            JOIN sensor ON reading.sensor_id = sensor.sensor_id  
            SET reading.value = 0
            WHERE sensor.sensor_type = 'shock' 
            AND sensor.plant_id = %s
            AND reading.timestamp >= NOW() - INTERVAL 2 MINUTE
        """
    db.execute_query(update_query, (plant_id,))


def add_sensors_to_plant(db: Database, plant_id: int, sensor_types: list[str]) -> None:
    """Add sensors to a plant in the database"""
    query = """
        INSERT IGNORE INTO sensor (plant_id, sensor_type)
        VALUES (%s, %s)
    """
    for sensor_type in sensor_types:
        db.execute_query(query, (plant_id, sensor_type))
