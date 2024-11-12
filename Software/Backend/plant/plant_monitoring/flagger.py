"""This module provides functionality for monitoring 
and flagging conditions of plants based on sensor data.
"""
import json
import logging
from .types import SensorData, Flags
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
    get_time_of_day,
    calculate_vpd,
)
from database.database import Database

logger = logging.getLogger(__name__)

# Load config
with open("./json/plant.json", "r",encoding="utf-8") as f:
    OPTIMAL_STATS = json.load(f)

# Cache for sensor readings
_sensor_cache: dict[int, tuple[SensorData, datetime]] = {}
_flag_cache: dict[int, tuple[Flags, datetime]] = {}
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
        logger.warning(f"No sensor data found for plant {plant_id}")
        return SensorData({
            "timestamp": current_time,
            "temperature": None,
            "humidity": None,
            "soil_moisture": None,
            "light": None,
            "shock": None,
            "light_red": None,
            "light_green": None,
            "light_blue": None,
            "light_clear": None,
            "color_temperature": None,
        })
    else:
        sensor_data = SensorData(
            {
                "timestamp": current_time,
                "temperature": readings["temperature"],
                "humidity": readings["humidity"],
                "soil_moisture": readings["soil_moisture"],
                "light": readings["light"],
                "shock": readings["shock"],
                "light_red": readings["light_red"],
                "light_green": readings["light_green"],
                "light_blue": readings["light_blue"],
                "light_clear": readings["light_clear"],
                "color_temperature": readings["color_temperature"],
            })

    # Update cache
    _sensor_cache[plant_id] = (sensor_data, current_time)
    return sensor_data


def get_all_flags(
    db: Database,
    plant_id: int,
    last_watered: datetime,
    recent_flags: list[tuple[Flags, datetime]],
) -> Flags | None:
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
        all_flags.extend(immediate["flag"])

    # Check environmental status
    env_status = check_environmental_status(
        db, plant_id, last_watered, recent_flags
    )
    if env_status:
        all_flags.extend(env_status["flag"])

    # Check trends
    trends = check_trends(db, plant_id)
    if trends:
        all_flags.extend(trends["flag"])
    if all_flags == []:
        return None
    # Update cache
    else:
        _flag_cache[plant_id] = (Flags({"flag":all_flags}), current_time)
        return Flags({"flag": all_flags})

def check_immediate_conditions(
    db: Database,
    plant_id: int,
) -> Flags | None:
    """
    Check immediate conditions for a plant and generate flags based on sensor readings.
    Args:
        db (Database): The database connection object.
        plant_id (int): The ID of the plant to check conditions for.
    Returns:
        Flags: A dictionary of flags indicating various conditions that require attention.
    Flags:
        - "wat": Significant increase in soil moisture over the last 5 minutes.
        - "mv": Shock events detected.
        - Additional flags from humidity shock and draft checks.
    """
    all_flags = []
    current_readings = get_current_readings(db, plant_id)
    if current_readings and (moisture := current_readings.get("soil_moisture")):
        previous_moisture = get_average_sensor_reading(
            db, plant_id, "soil_moisture", minutes=5
        )
        if previous_moisture and (moisture - previous_moisture) > 15:
            all_flags.append("wat")
    if check_shock_events(db, plant_id):
        all_flags.append("mv")
    if humidity_flags := check_humidity_shock(db, plant_id):
        all_flags.extend(humidity_flags["flag"])
    if draft := check_draft(db, plant_id):
        all_flags.append(draft["flag"])
        
    return Flags({"flag": all_flags}) if all_flags  else None


def check_environmental_status(
    db: Database,
    plant_id: int,
    last_watered: datetime,
    recent_flags: list[tuple[Flags, datetime]],
) -> Flags | None:
    """Monitor current environmental conditions using cached sensor data"""
    sensor_data = get_sensor_data(db, plant_id)
    optimal_stats = OPTIMAL_STATS
    all_flags = []

    # Soil moisture check
    if soil_flags := check_soil_moisture(
        moisture=sensor_data["soil_moisture"],
        watered_time=last_watered,
        optimal_stats=optimal_stats,
        recent_flags=recent_flags,
    ):
        all_flags.extend(soil_flags["flag"])
    # Temperature check
    if temp_flags := check_temperature(sensor_data["temperature"], optimal_stats):
        all_flags.append(temp_flags["flag"])

    # Humidity check
    if humidity_flags := check_humidity(sensor_data["humidity"], optimal_stats):
        all_flags.append(humidity_flags["flag"])

    # Light check
    if light_flags := check_light_levels(sensor_data["light"]):
        all_flags.append(light_flags["flag"])

    return Flags({"flag": all_flags}) if all_flags  else None


def check_trends(db: Database, plant_id: int, hours: int = 1) -> Flags | None:
    """Analyze sensor patterns over time"""
    all_flags = []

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
                all_flags.append(
                    "dr"
                )

            # Check temperature stability
            if sensor_type == "temperature" and std_dev > 1.5:
                all_flags.append(
                   "temp_unstable"
                )

            # Check light pattern consistency
            if sensor_type == "light" and not get_time_of_day() == "night":
                if std_dev > (avg_value * 0.3):  # 30% variation
                    all_flags.append(
                        "light_unstable"
                    )

            # Check soil moisture trends
            if sensor_type == "soil_moisture":
                if std_dev < 0.5 and row["reading_count"] > 10:
                    all_flags.append(
                        "moisture_stagnant"
                    )

        # Check compound trends
        temp_row = next((r for r in result if r["sensor_type"] == "temperature"), None)
        humidity_row = next((r for r in result if r["sensor_type"] == "humidity"), None)

        if temp_row and humidity_row:
            avg_temp = temp_row["avg_value"]
            avg_humidity = humidity_row["avg_value"]

            vpd = calculate_vpd(avg_temp, avg_humidity)
            if vpd < 0.5:
                all_flags.append(
                   "vpd_low"
                )
            elif vpd > 2.0:
                all_flags.append(
                   "vpd_high"
                )

    return Flags({"flag": all_flags}) if all_flags  else None
