"""This module provides functionality for monitoring 
and flagging conditions of plants based on sensor data.
"""

import json
import logging
from used_types import FlagList
from datetime import datetime, timedelta
from helpers import get_time_of_day
from database import Database, get_current_readings, get_average_sensor_reading, check_shock_events
from .plant_monitoring_helpers import (
    check_humidity_shock,
    check_draft,
    check_humidity,
    check_light_levels,
    check_soil_moisture,
    check_temperature,
    calculate_vpd,
)

logger = logging.getLogger(__name__)

# Load config
with open("./json/plant.json", "r", encoding="utf-8") as f:
    OPTIMAL_STATS = json.load(f)

class Cache:
    def __init__(self,duration:timedelta) -> None:
        self.duration = duration
        self.sensor_data: dict[int, tuple[dict[str, float| int], datetime]] = {}
        self.flag_data: dict[int, tuple[FlagList,datetime]] = {}
    
    def get_sensor_data(self, plant_id:int) -> dict[str, float | int] | None:
        if plant_id in self.sensor_data:
            data,timestamp = self.sensor_data[plant_id]
            if datetime.now() -  timestamp < self.duration:
                return data
        return None
    def set_sensor_data(self, plant_id:int, data:dict[str, float | int]) -> dict[str, float | int] |None:
        self.sensor_data[plant_id] = (data, datetime.now())
    
    def get_flag_data(self, plant_id:int) -> FlagList | None:
        if plant_id in self.flag_data:
            data,timestamp = self.flag_data[plant_id]
            if datetime.now() -  timestamp < self.duration:
                return data
        return None

    def set_flag_data(self, plant_id:int, data:FlagList) -> FlagList | None:
        self.flag_data[plant_id] = (data, datetime.now())
    
    def cleanup(self) -> None:
        current_time = datetime.now()
        self.sensor_data = {
            k: v for k, v in self.sensor_data.items() 
            if current_time - v[1] < self.duration
        }
        self.flag_data = {
            k: v for k, v in self.flag_data.items() 
            if current_time - v[1] < self.duration
        }
    
cache = Cache(timedelta(minutes=5))

def get_sensor_data(db: Database, plant_id: int) -> dict[str, float | int]:
    """Get sensor data with caching."""
    # Try to get from cache first
    if cached_data := cache.get_sensor_data(plant_id):
        return cached_data

    # Get fresh readings if cache missed
    sensor_data = get_current_readings(db, plant_id) or {}
    cache.set_sensor_data(plant_id, sensor_data)
    return sensor_data

def get_all_flags(
    db: Database,
    plant_id: int,
    last_watered: datetime,
    recent_flags: list[tuple[FlagList, datetime]],
) -> FlagList | None:
    """Get all flags with caching."""
    # Try cache first
    if cached_flags := cache.get_flag_data(plant_id):
        return cached_flags

    all_flags = FlagList()

    # Check immediate conditions
    if immediate := check_immediate_conditions(db, plant_id):
        all_flags.merge(immediate)

    # Check environmental status
    if env_status := check_environmental_status(db, plant_id, last_watered, recent_flags):
        all_flags.merge(env_status)

    # Check trends
    if trends := check_trends(db, plant_id):
        all_flags.merge(trends)

    if not all_flags:
        return None


    cache.set_flag_data(plant_id, all_flags)
    return all_flags



def check_immediate_conditions(
    db: Database,
    plant_id: int,
) -> FlagList | None:
    """Check immediate conditions for a plant."""
    combined_flags = FlagList()

    # Get current sensor readings for the plant
    current_readings = get_current_readings(db, plant_id)

    # Check soil moisture average value
    previous_moisture = get_average_sensor_reading(
        db, plant_id, "soil_moisture", minutes=5
    )

    if current_readings and previous_moisture:
        current_moisture = current_readings["soil_moisture"]
        logger.debug(f"Current moisture: {current_moisture}")
        if previous_moisture and (current_moisture - previous_moisture) > 20:
            combined_flags.add_flag("wat")

    if check_shock_events(db, plant_id):
        combined_flags.add_flag("mv")
    if humidity_flags := check_humidity_shock(db, plant_id):
        combined_flags.merge(humidity_flags)
    if draft := check_draft(db, plant_id):
        combined_flags.merge(draft)
    if combined_flags.flags:
        return combined_flags
    else:
        return None

   


def check_environmental_status(
    db: Database,
    plant_id: int,
    last_watered: datetime,
    recent_flags: list[tuple[FlagList, datetime]],
) -> FlagList | None:
    """Monitor current environmental conditions."""
    combined_flags = FlagList()
    sensor_data = get_sensor_data(db, plant_id)
    optimal_stats:dict[str,int] = OPTIMAL_STATS


    # Soil moisture check
    if soil_flags := check_soil_moisture(
        moisture=sensor_data.get("soil_moisture"),
        watered_time=last_watered,
        optimal_stats=optimal_stats,
        recent_flags=recent_flags,
    ):
        combined_flags.merge(soil_flags)
    # Temperature check
    if temp_flags := check_temperature(sensor_data.get("temperature"), optimal_stats):
        combined_flags.merge(temp_flags)

    # Humidity check
    if humidity_flags := check_humidity(sensor_data.get("humidity"), optimal_stats):
        combined_flags.merge(humidity_flags)

    # Light check
    if light_flags := check_light_levels(sensor_data.get("light")):
        combined_flags.merge(light_flags)

    if combined_flags.flags:
        return combined_flags
    else:
        return None



def check_trends(db: Database, plant_id: int, hours: int = 1) -> FlagList | None:
    """Analyze sensor patterns over time"""
    all_flags:FlagList = FlagList()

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
                all_flags.add_flag("dr")

            # Check temperature stability
            if sensor_type == "temperature" and std_dev > 1.5:
                all_flags.add_flag("temp_unstable")

            # Check light pattern consistency
            if sensor_type == "light" and not get_time_of_day() == "night":
                if std_dev > (avg_value * 0.3):  # 30% variation
                    all_flags.add_flag("light_unstable")

            # Check soil moisture trends
            if sensor_type == "soil_moisture":
                if std_dev < 0.5 and row["reading_count"] > 10:
                    all_flags.add_flag("moisture_stagnant")

        # Check compound trends
        temp_row = next((r for r in result if r["sensor_type"] == "temperature"), None)
        humidity_row = next((r for r in result if r["sensor_type"] == "humidity"), None)

        if temp_row and humidity_row:
            avg_temp = temp_row["avg_value"]
            avg_humidity = humidity_row["avg_value"]

            vpd = calculate_vpd(avg_temp, avg_humidity)
            if vpd < 0.5:
                all_flags.add_flag("vpd_low")
            elif vpd > 2.0:
                all_flags.add_flag("vpd_high")
    if all_flags == []:
        return None
    return all_flags
