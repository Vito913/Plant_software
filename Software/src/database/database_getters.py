"""Database getter functions for retrieving sensor and chat data from the database."""

import json

from src.errors import DatabaseError
from src.used_types import (
    ChatMessage,
    FormattedSensorData,
    SensorInfo,
    SensorReadings,
    SensorTrend,
)

from .database_instance import Database


class TimedSensorInfo(SensorInfo):
    """The latest reading of a sensor and when it was taken, in ISO format."""

    timestamp: str


# ---------- ONLY ONE SENSOR ----------


def get_individual_sensor_reading(
    db: Database,
    plant_id: int,
    sensor_type: str,
    minutes: int = 5,
) -> float | None:
    """Get the latest sensor reading for a given plant and sensor type.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        sensor_type: Type of sensor to query
        minutes: Time window in minutes to look back (default: 5)

    Returns:
        The most recent sensor reading value or None if not found

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting individual reading for plant_id=%s, sensor_type=%s, minutes=%s", plant_id, sensor_type, minutes)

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
        if not result or result[0]["value"] is None:
            db.logger.error("Reading not found for plant_id %s and sensor_type %s", plant_id, sensor_type)
            return None
        value = float(result[0]["value"])
        db.logger.debug("Found individual sensor reading: %s", value)
    except Exception as e:
        raise DatabaseError(message=f"Failed to get sensor reading: {e}") from e
    else:
        return value


def get_light_color_data(db: Database, plant_id: int, minutes: int = 5) -> dict:
    """Get light color data for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        minutes: Time window in minutes to look back (default: 5)

    Returns:
        Dictionary containing light and color data

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting light color data for plant_id=%s, minutes=%s", plant_id, minutes)

    query = """
        SELECT rd.metadata
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        JOIN reading_details rd ON r.reading_id = rd.reading_id
        WHERE s.sensor_type = 'light' AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
        ORDER BY r.timestamp DESC
        LIMIT 1
    """
    try:
        result = db.execute_query(query, (plant_id, minutes))

        if not result or not result[0]["metadata"]:
            db.logger.warning("No light color data found for plant_id %s", plant_id)
            return {}

        metadata = result[0]["metadata"]

        # If metadata is stored as string, parse it
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                db.logger.exception("Invalid JSON in light sensor metadata")
                return {}

        light_data = {}

        # Extract basic light data
        if "light_lux" in metadata:
            light_data["lux"] = metadata["light_lux"]

        if "color_temperature" in metadata:
            light_data["color_temperature"] = metadata["color_temperature"]

        if "dominant_color" in metadata:
            light_data["dominant_color"] = metadata["dominant_color"]

        if "light_status" in metadata:
            light_data["light_status"] = metadata["light_status"]

        # Extract RGB data if available
        if "light_rgb" in metadata:
            light_data["rgb"] = metadata["light_rgb"]

    except Exception as e:
        db.logger.exception("Error retrieving light color data")
        raise DatabaseError(message=f"Error retrieving light color data: {e}") from e
    else:
        db.logger.debug("Retrieved light color data: %s", light_data)
        return light_data


def get_average_sensor_reading(
    db: Database,
    sensor_type: str,
    plant_id: int,
    minutes: int = 5,
) -> float | None:
    """Get the average sensor reading for a given plant and sensor type.

    Args:
        db: Database connection instance
        sensor_type: Type of sensor to query
        plant_id: ID of the plant to query
        minutes: Time window in minutes to look back (default: 5)

    Returns:
        Average sensor value or None if no readings found

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug(
        "Getting average reading for plant_id=%s, sensor_type=%s, minutes=%s",
        plant_id,
        sensor_type,
        minutes,
    )

    query = """
        SELECT AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    try:
        result = db.execute_query(query, (sensor_type, plant_id, minutes))
        db.logger.debug("Average readings: %s", result)
        if not result or "avg_value" not in result[0] or result[0]["avg_value"] is None:
            db.logger.error(
                "No average sensor readings found for plant_id %s and sensor_type %s",
                plant_id,
                sensor_type,
            )
            return None
        return float(result[0]["avg_value"])
    except Exception as e:
        raise DatabaseError(message=f"Error retrieving average sensor reading: {e}") from e


def get_sensor_id(db: Database, sensor_type: str, plant_id: int) -> int | None:
    """Returns the id of a sensor.

    Args:
        db: Database connection instance
        sensor_type: Type of sensor to query
        plant_id: ID of the plant to query

    Returns:
        The sensor ID or None if no sensor found

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting sensor_id for plant_id=%s, sensor_type=%s", plant_id, sensor_type)
    try:
        query = "SELECT sensor_id FROM sensor WHERE sensor_type = %s AND plant_id = %s"
        result = db.execute_query(
            query=query,
            params=(sensor_type, plant_id),
        )
        if not result:
            db.logger.warning("No sensor found for plant_id %s and sensor_type %s", plant_id, sensor_type)
            return None
        sensor_id = int(result[0]["sensor_id"])
        db.logger.debug("Found sensor_id: %s", sensor_id)
    except Exception as e:
        db.logger.exception("Error retrieving sensor_id")
        raise DatabaseError(message=f"Failed to get sensor ID: {e}") from e
    else:
        return sensor_id


# ---------- ALL SENSORS ----------


def get_current_readings(db: Database, plant_id: int, interval: int = 5) -> SensorReadings:
    """Get current sensor readings for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        interval: Time window in minutes to look back (default: 5)

    Returns:
        Dictionary mapping sensor types to their current values,
        omitting sensors with no readings

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting current readings for plant_id=%s with interval=%s minutes", plant_id, interval)
    query = """
        SELECT s.sensor_type, r.value
        FROM sensor s
        LEFT JOIN (
            SELECT r1.*
            FROM reading r1
            INNER JOIN (
                SELECT sensor_id, MAX(timestamp) as max_time
                FROM reading
                WHERE timestamp >= NOW() - INTERVAL %s MINUTE
                GROUP BY sensor_id
            ) r2 ON r1.sensor_id = r2.sensor_id AND r1.timestamp = r2.max_time
        ) r ON s.sensor_id = r.sensor_id
        WHERE s.plant_id = %s
    """

    readings: SensorReadings = {}

    try:
        result = db.execute_query(query, (interval, plant_id))

        if not result:
            db.logger.warning("No current sensor readings found for plant_id %s", plant_id)
            return {}

        for row in result:
            sensor_type = row["sensor_type"]
            value = row["value"]

            if value is not None:
                if sensor_type == "shock":
                    readings["shock"] = value
                elif sensor_type == "light":
                    readings["light"] = value
                elif sensor_type == "humidity":
                    readings["humidity"] = value
                elif sensor_type == "temperature":
                    readings["temperature"] = value
                elif sensor_type == "soil_moisture":
                    readings["soil_moisture"] = value
                else:
                    db.logger.warning("Ignoring unknown sensor type: %s", sensor_type)

        db.logger.debug("Found %d sensor readings: %s", len(readings), readings)
    except Exception as e:
        db.logger.exception("Error retrieving current readings")
        raise DatabaseError(message=f"Error retrieving current readings: {e}") from e
    else:
        return readings


def get_full_average_reading(db: Database, plant_id: int) -> dict[str, float]:
    """Get the average reading for all sensors for a given plant.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        Dictionary mapping sensor types to their average values,
        omitting sensors with null values

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting full average readings for plant_id=%s", plant_id)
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
            db.logger.warning("No average sensor readings found for plant_id %s", plant_id)
            return {}

        readings: dict[str, float] = {}
        for row in result:
            if row["avg_value"] is not None:
                readings[row["sensor_type"]] = float(row["avg_value"])
            else:
                db.logger.warning("No value found for sensor type %s", row["sensor_type"])
        db.logger.debug("Average readings: %s", readings)
    except Exception as e:
        db.logger.exception("Error retrieving average sensor readings")
        raise DatabaseError(message=f"Error retrieving average sensor readings: {e}") from e
    else:
        return readings


def get_all_sensor_information(db: Database, plant_id: int) -> list[TimedSensorInfo]:
    """Get the latest reading of every sensor of a given plant, with the time it was taken.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        List of dictionaries containing sensor information and readings

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting all sensor information for plant_id=%s", plant_id)
    query = """
        SELECT s.sensor_id, s.sensor_type, r.value, r.timestamp
        FROM sensor s
        LEFT JOIN (
            SELECT r1.*
            FROM reading r1
            INNER JOIN (
                SELECT sensor_id, MAX(timestamp) as max_time
                FROM reading
                GROUP BY sensor_id
            ) r2 ON r1.sensor_id = r2.sensor_id AND r1.timestamp = r2.max_time
        ) r ON s.sensor_id = r.sensor_id
        WHERE s.plant_id = %s
    """
    try:
        result = db.execute_query(query, (plant_id,))
        sensor_info_list: list[TimedSensorInfo] = []

        if not result:
            db.logger.warning("No sensor information found for plant_id %s", plant_id)
            return []

        for row in result:
            # Only add sensors with actual readings
            if row["value"] is not None:
                sensor_info: TimedSensorInfo = {
                    "sensor_id": int(row["sensor_id"]),
                    "sensor_type": row["sensor_type"],
                    "value": float(row["value"]),
                    "timestamp": row["timestamp"].isoformat() if hasattr(row["timestamp"], "isoformat") else row["timestamp"],
                }
                sensor_info_list.append(sensor_info)

        db.logger.debug("Found %d sensors with readings", len(sensor_info_list))
    except Exception as e:
        raise DatabaseError(message=f"Error retrieving all sensor information: {e}") from e
    else:
        return sensor_info_list


def get_trend_data(db: Database, plant_id: int, hours: int) -> list[SensorTrend]:
    """Get trend data for sensors over a specified time period.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        hours: Number of hours to look back

    Returns:
        List of dictionaries containing trend data

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting trend data for plant_id=%s over %s hours", plant_id, hours)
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
    try:
        result = db.execute_query(query, (plant_id, hours))

        if not result:
            db.logger.debug("No sensor trend data found for plant_id %s in the last %s hours", plant_id, hours)
            return []

        trend_data: list[SensorTrend] = []
        for row in result:
            # Only add entries with valid average values
            if row["avg_value"] is not None:
                trend: SensorTrend = {
                    "sensor_type": row["sensor_type"],
                    "avg_value": float(row["avg_value"]),
                    "std_dev": float(row["std_dev"]) if row["std_dev"] is not None else None,
                    "min_value": float(row["min_value"]) if row["min_value"] is not None else 0.0,
                    "max_value": float(row["max_value"]) if row["max_value"] is not None else 0.0,
                    "reading_count": int(row["reading_count"]),
                }
                trend_data.append(trend)

        db.logger.debug("Found trend data for %d sensor types", len(trend_data))
    except Exception as e:
        raise DatabaseError(message=f"Error retrieving trend data: {e}") from e
    else:
        return trend_data


# CHAT HISTORY #########


def _parse_emotionality(db: Database, value: object) -> dict | list | float | str | None:
    """Decode a stored emotionality value: a JSON object, or a plain number in older rows.

    Args:
        db: Database connection instance, used for logging
        value: The value of an emotionality column

    Returns:
        The decoded value, or its text if it cannot be decoded
    """
    if value is None or isinstance(value, dict | list):
        return value
    text = str(value)
    try:
        return json.loads(text) if text.startswith(("{", "[")) else float(text)
    except ValueError:
        db.logger.warning("Could not parse emotionality value: %s", text)
        return text


def get_specific_agent_chat(db: Database, plant_id: int, agent_id: int) -> list[ChatMessage]:
    """Get chat history for a specific agent.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query
        agent_id: ID of the agent to query

    Returns:
        List of chat messages from the specified agent

    Raises:
        DatabaseError: If a database-related error occurs
    """
    db.logger.debug("Getting chat history for plant_id=%s, agent_id=%s", plant_id, agent_id)
    query = """
        SELECT chat_id, agent_id, message_type, content, timestamp,
               emotionality, summary, interaction_time, pre_emotionality, tools_used
        FROM chat_history
        WHERE plant_id = %s AND agent_id = %s
        ORDER BY timestamp DESC
    """
    try:
        response = db.execute_query(query, (plant_id, agent_id))
        chat_messages: list[ChatMessage] = []

        if not response:
            db.logger.warning("No chat history found for agent_id %s in plant_id %s", agent_id, plant_id)
            return []

        for row in response:
            chat_message: ChatMessage = {
                "chat_id": int(row["chat_id"]),
                "agent_id": int(row["agent_id"]),
                "message_type": row["message_type"],
                "content": row["content"],
                "timestamp": row["timestamp"],
                "emotionality": _parse_emotionality(db, row["emotionality"]),
            }

            # Add optional fields if they exist
            if "summary" in row and row["summary"] is not None:
                chat_message["summary"] = row["summary"]
            if "interaction_time" in row and row["interaction_time"] is not None:
                chat_message["interaction_time"] = float(row["interaction_time"])
            if "pre_emotionality" in row and row["pre_emotionality"] is not None:
                chat_message["pre_emotionality"] = _parse_emotionality(db, row["pre_emotionality"])
            if "tools_used" in row and row["tools_used"] is not None:
                chat_message["tools_used"] = row["tools_used"]

            chat_messages.append(chat_message)

        db.logger.debug("Retrieved %d chat messages for agent %s", len(chat_messages), agent_id)
    except Exception as e:
        raise DatabaseError(message=f"Error retrieving specific agent chat history: {e}") from e
    else:
        return chat_messages


def get_all_chat_history(db: Database, agent_id: int) -> list[dict]:
    """Get the complete chat history for a given agent.

    Args:
        db: Database connection instance
        agent_id: ID of the agent to query (previously plant_id)

    Returns:
        List of chat messages in chronological order

    Raises:
        DatabaseError: If a database-related error occurs
    """
    response = None
    chat_messages = []

    db.logger.debug("Getting all chat history for agent_id=%s", agent_id)
    query = """
        SELECT chat_id, agent_id, message_type, content,
               timestamp, emotionality, summary, interaction_time,
               pre_emotionality, tools_used
        FROM chat_history
        WHERE agent_id = %s
        ORDER BY timestamp DESC
    """
    try:
        response = db.execute_query(query, (agent_id,))
    except DatabaseError:
        db.logger.exception("Error retrieving chat history")

    if not response:
        db.logger.warning("No chat history found for agent_id %s", agent_id)
        return []

    for row in response:
        # Base chat message with required fields
        chat_message = {
            "chat_id": int(row["chat_id"]),
            "agent_id": int(row["agent_id"]),
            "message_type": row["message_type"],
            "content": row["content"],
            "timestamp": row["timestamp"].isoformat() if hasattr(row["timestamp"], "isoformat") else row["timestamp"],
            "emotionality": _parse_emotionality(db, row["emotionality"]),
        }

        # Add other optional fields
        if "summary" in row and row["summary"] is not None:
            chat_message["summary"] = row["summary"]

        if "interaction_time" in row and row["interaction_time"] is not None:
            chat_message["interaction_time"] = float(row["interaction_time"])

        if "pre_emotionality" in row and row["pre_emotionality"] is not None:
            chat_message["pre_emotionality"] = _parse_emotionality(db, row["pre_emotionality"])

        if "tools_used" in row and row["tools_used"] is not None:
            chat_message["tools_used"] = row["tools_used"]

        chat_messages.append(chat_message)

    db.logger.debug("Retrieved %d total chat messages for agent_id %s", len(chat_messages), agent_id)
    return chat_messages


def get_formatted_sensor_data(db: Database, plant_id: int) -> FormattedSensorData:
    """Get the current sensor data of a given plant with unit annotations and average soil moisture.

    Uses the same recent readings as the events do, so a sensor that went silent is left out.

    Args:
        db: Database connection instance
        plant_id: ID of the plant to query

    Returns:
        Dictionary mapping sensor types to a dictionary containing:
            - value: The current sensor reading
            - unit: Unit of measurement (e.g., lux, %, °C)
        For soil_moisture the value is the recent average, if available. Empty without recent readings.

    Raises:
        DatabaseError: If a database-related error occurs.
    """
    db.logger.debug("Getting formatted sensor data for plant_id=%s", plant_id)
    try:
        readings = get_current_readings(db, plant_id)
        formatted_data: dict[str, dict] = {}

        units = {
            "shock": "g",
            "light": "lux",
            "humidity": "%",
            "temperature": "°C",
            "soil_moisture": "%",
        }

        for sensor_type, value in readings.items():
            unit = units.get(sensor_type, "")
            formatted_sensor = {"value": value, "unit": unit}

            # If the sensor is soil_moisture, also get its average value
            if sensor_type == "soil_moisture":
                avg_value = get_average_sensor_reading(db, sensor_type, plant_id)
                if avg_value is not None:
                    formatted_sensor["value"] = avg_value

            formatted_data[sensor_type] = formatted_sensor

        db.logger.debug("Formatted sensor data: %s", formatted_data)
    except Exception as e:
        raise DatabaseError(message=f"Error retrieving formatted sensor data: {e}") from e
    else:
        return formatted_data
