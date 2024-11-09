"""This module provides functionality for monitoring 
and flagging conditions of plants based on sensor data.
Classes:
    Priority: Enum class used to determine the priority of the flag message.
    SensorData: TypedDict for sensor data.
    Flags: TypedDict class representing a collection of flags.
Functions:
    get_sensor_data() -> SensorData:
        Get sensor data with caching.
    get_all_flags() -> list[Flags]:
        Get all flags with caching.
    check_immediate_conditions(db: Database, plant_id: int) -> list[Flags]:
    check_environmental_status() -> list[Flags]:
        Monitor current environmental conditions using cached sensor data.
    check_trends(db: Database, plant_id: int, hours: int = 1) -> list[Flags]:
        Analyze sensor patterns over time."""
from enum import Enum
import json
import logging
from typing import TypedDict, Optional, Dict
from datetime import datetime, timedelta
from helpers import (
    get_current_readings,
    get_average_sensor_reading,
    check_shock_events,
    check_humidity_shock,
    check_draft,
    check_soil_moisture,
    check_temperature,
    check_humidity,
    check_light_levels,
    check_if_night,
    calculate_vpd,
)
from database.database import Database

logger = logging.getLogger(__name__)

# Load config
with open("./json/plant.json", "r",encoding="utf-8") as f:
    OPTIMAL_STATS = json.load(f)


class Priority(str, Enum):
    """Used to determine the priority of the flag message."""
    IMMEDIATE = "immediate"
    NORMAL = "normal"
    MONITORING = "monitoring"


class SensorData(TypedDict):
    """
    TypedDict for sensor data.
    Attributes:
        temperature (Optional[float]): The temperature reading from the sensor.
        humidity (Optional[float]): The humidity reading from the sensor.
        soil_moisture (Optional[float]): The soil moisture reading from the sensor.
        light (Optional[float]): The light level reading from the sensor.
        shock (Optional[float]): The shock event reading from the sensor.
    """
    temperature: Optional[float]
    humidity: Optional[float]
    soil_moisture: Optional[float]
    light: Optional[float]
    shock: Optional[float]


class Flags(TypedDict):
    """
    A TypedDict class representing a collection of flags.

    Attributes:
        flag (list[str]): A list of string flags.
    """
    flag: list[str]


# Cache for sensor readings
_sensor_cache: Dict[int, tuple[SensorData, datetime]] = {}
_flag_cache: Dict[int, tuple[list[Flags], datetime]] = {}
CACHE_DURATION = timedelta(minutes=10)


def get_sensor_data(db: Database, plant_id: int) -> SensorData:
    """Get sensor data with caching."""
    current_time = datetime.now()

    # Check cache first
    if plant_id in _sensor_cache:
        cached_data, cache_time = _sensor_cache[plant_id]
        if current_time - cache_time < CACHE_DURATION:
            return cached_data

    # Get fresh readings if cache expired
    readings = get_current_readings(db, plant_id)
    if not readings:
        sensor_data = SensorData(
            temperature=None, humidity=None, soil_moisture=None, light=None, shock=None
        )
    else:
        sensor_data = SensorData(
            temperature=readings.get("temperature"),
            humidity=readings.get("humidity"),
            soil_moisture=readings.get("soil_moisture"),
            light=readings.get("light"),
            shock=readings.get("shock", 0),
        )

    # Update cache
    _sensor_cache[plant_id] = (sensor_data, current_time)
    return sensor_data


def get_all_flags(
    db: Database,
    plant_id: int,
    last_watered: datetime,
    recent_flags: list[tuple[list[str], datetime]],
) -> list[Flags]:
    """Get all flags with caching."""
    current_time = datetime.now()

    # Check cache first
    if plant_id in _flag_cache:
        cached_flags, cache_time = _flag_cache[plant_id]
        if current_time - cache_time < CACHE_DURATION:
            return cached_flags

    all_flags = []

    # Check immediate conditions
    immediate = check_immediate_conditions(db, plant_id)
    if immediate:
        all_flags.extend(immediate)

    # Check environmental status
    env_status = check_environmental_status(
        db, plant_id, last_watered, recent_flags
    )
    if env_status:
        all_flags.extend(env_status)

    # Check trends
    trends = check_trends(db, plant_id)
    if trends:
        all_flags.extend(trends)

    # Update cache
    _flag_cache[plant_id] = (all_flags, current_time)
    return all_flags


def check_immediate_conditions(
    db: Database,
    plant_id: int,
) -> list[Flags]:
    """
    Check immediate conditions for a plant and generate flags based on sensor readings.
    Args:
        db (Database): The database connection object.
        plant_id (int): The ID of the plant to check conditions for.
    Returns:
        list[Flags]: A list of flags indicating various conditions that require attention.
    Flags:
        - "wat": Significant increase in soil moisture over the last 5 minutes.
        - "mv": Shock events detected.
        - Additional flags from humidity shock and draft checks.
    """
    flags = []
    current_readings = get_current_readings(db, plant_id)
    if current_readings and (moisture := current_readings.get("soil_moisture")):
        previous_moisture = get_average_sensor_reading(
            db, plant_id, "soil_moisture", minutes=5
        )
        if previous_moisture and (moisture - previous_moisture) > 15:
            flags.append({"flag": ["wat"]})
    if check_shock_events(db, plant_id):
        flags.append({"flag": ["mv"]})
    if humidity_flags := check_humidity_shock(db, plant_id):
        flags.extend(humidity_flags)
    if draft := check_draft(db, plant_id):
        flags.append(draft)
    return flags


def check_environmental_status(
    db: Database,
    plant_id: int,
    last_watered: datetime,
    recent_flags: list[tuple[list[str], datetime]],
) -> list[Flags]:
    """Monitor current environmental conditions using cached sensor data"""
    sensor_data = get_sensor_data(db, plant_id)
    optimal_stats = OPTIMAL_STATS
    flags = []

    # Soil moisture check
    if soil_flags := check_soil_moisture(
        moisture=sensor_data["soil_moisture"],
        watered_time=last_watered,
        optimal_stats=optimal_stats,
        recent_flags=recent_flags,
    ):
        flags.extend(soil_flags)
    # Temperature check
    if temp_flags := check_temperature(sensor_data["temperature"], optimal_stats):
        flags.append(temp_flags)

    # Humidity check
    if humidity_flags := check_humidity(sensor_data["humidity"], optimal_stats):
        flags.append(humidity_flags)

    # Light check
    if light_flags := check_light_levels(sensor_data["light"]):
        flags.append(light_flags)

    return flags


def check_trends(db: Database, plant_id: int, hours: int = 1) -> list[Flags]:
    """Analyze sensor patterns over time"""
    flags = []

    # Get statistical data for sensors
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

    if result:
        for row in result:
            sensor_type = row["sensor_type"]
            std_dev = row["std_dev"] if row["std_dev"] else 0
            avg_value = row["avg_value"] if row["avg_value"] else 0

            # Check humidity fluctuations (draft detection)
            if sensor_type == "humidity" and std_dev > 2.0:
                flags.append(
                    {
                        "flag": ["dr"],
                    }
                )

            # Check temperature stability
            if sensor_type == "temperature" and std_dev > 1.5:
                flags.append(
                    {
                        "flag": ["temp_unstable"],
                    }
                )

            # Check light pattern consistency
            if sensor_type == "light" and not check_if_night():
                if std_dev > (avg_value * 0.3):  # 30% variation
                    flags.append(
                        {
                            "flag": ["light_unstable"],
                        }
                    )

            # Check soil moisture trends
            if sensor_type == "soil_moisture":
                if std_dev < 0.5 and row["reading_count"] > 10:
                    flags.append(
                        {
                            "flag": ["moisture_stagnant"],
                        }
                    )

        # Check compound trends
        temp_row = next((r for r in result if r["sensor_type"] == "temperature"), None)
        humidity_row = next((r for r in result if r["sensor_type"] == "humidity"), None)

        if temp_row and humidity_row:
            avg_temp = temp_row["avg_value"]
            avg_humidity = humidity_row["avg_value"]

            vpd = calculate_vpd(avg_temp, avg_humidity)
            if vpd < 0.5:
                flags.append(
                    {
                        "flag": ["vpd_low"],
                    }
                )
            elif vpd > 2.0:
                flags.append(
                    {
                        "flag": ["vpd_high"],
                    }
                )

    return flags
