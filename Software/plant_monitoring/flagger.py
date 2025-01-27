"""This module provides functionality for monitoring 
and flagging conditions of plants based on sensor data.
"""

import json
import logging
from datetime import datetime, timedelta
from used_types import FlagList
from helpers import get_time_of_day
from database import (
    Database,
    get_current_readings,
    check_shock_events,
    get_full_average_reading,
)
from .plant_monitoring_helpers import (
    check_humidity_shock,
    check_draft,
    check_humidity,
    check_light_levels,
    check_soil_moisture,
    check_temperature,
    calculate_vpd,
    check_compound_conditions,
    Cache,
)

logger = logging.getLogger(__name__)

# Load config


class Flagger:
    def __init__(self, db: Database, plant_id: int):
        self.db = db
        self.plant_id = plant_id
        self.last_watered = datetime.now() - timedelta(hours=1)
        self.recent_flags = []
        self.actual_data_cache = Cache(timedelta(minutes=2))
        self.immediate_cache = Cache(timedelta(seconds=3))
        self.average_cache = Cache(timedelta(minutes=5))
        self.logger = logging.getLogger(__name__)
        self.OPTIMAL_STATS = self._load_config()

    def _load_config(self) -> dict[str, int]:
        with open("./json/plant.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def get_cached_sensor_data(self, cache: Cache) -> dict[str, float | int]:
        """Get sensor data with caching.
        Args:
            use_immediate: If True, uses immediate cache (3s), else uses actual cache (2m)
        """
        if cached_data := cache.get_sensor_data(self.plant_id):
            return cached_data

        sensor_data = get_current_readings(self.db, self.plant_id)
        cache.set_sensor_data(self.plant_id, sensor_data)
        return sensor_data

    def average_cached_sensor_data(self) -> dict[str, float | int]:
        """Get average sensor data with caching."""
        if cached_data := self.average_cache.get_sensor_data(self.plant_id):
            return cached_data

        sensor_data = get_full_average_reading(self.db, self.plant_id)
        self.average_cache.set_sensor_data(self.plant_id, sensor_data)
        return sensor_data

    def check_immediate_conditions(self) -> FlagList:
        """Check immediate conditions for a plant."""
        combined_flags = FlagList()

        # Get current sensor readings for the plant
        current_readings = self.get_cached_sensor_data(self.immediate_cache)

        # Check soil moisture average value
        avg_readings = self.average_cached_sensor_data()
        if not avg_readings or not current_readings:
            logger.debug("No average readings found")
            return combined_flags

        # Check if the plant was watered
        current_moisture = current_readings["soil_moisture"]
        average_moisture = avg_readings["soil_moisture"]
        logger.debug(f"Current moisture: {current_moisture}")
        if average_moisture and (current_moisture - average_moisture) > 15:
            combined_flags.add_flag("wat")

        # Check for movement
        current_shock = current_readings.get("shock", 0)
        if check_shock_events(current_shock,self.db, self.plant_id):
            combined_flags.add_flag("mv")

        current_humidity = current_readings["humidity"]
        average_humidity = avg_readings["humidity"]
        # Check for humidity shock
        humidity_flags = check_humidity_shock(
            average_humidity, current_humidity
        ) 
        combined_flags.merge(humidity_flags)
        # Check for drafts
        current_temperature = current_readings["temperature"]
        average_temperature = avg_readings["temperature"]
        draft = check_draft(
            current_temperature, average_temperature, current_humidity, average_humidity
        ) 
        combined_flags.merge(draft)

        return combined_flags

    def check_environmental_status(self) -> FlagList:
        """Monitor current environmental conditions."""
        combined_flags = FlagList()
        sensor_data = self.get_cached_sensor_data(self.actual_data_cache)
        optimal_stats: dict[str, int] = self.OPTIMAL_STATS

        # Soil moisture check
        soil_moisture = sensor_data.get("soil_moisture")
        soil_flags = check_soil_moisture(
            moisture=soil_moisture,
            watered_time=self.last_watered,
            optimal_stats=optimal_stats,
            recent_flags=self.recent_flags,
        )
        combined_flags.merge(soil_flags)

        temperature = sensor_data.get("temperature")
        # Temperature check
        temp_flags = check_temperature(temperature, optimal_stats)
        combined_flags.merge(temp_flags)

        # Humidity check
        humidity = sensor_data.get("humidity")
        humidity_flags = check_humidity(humidity, optimal_stats)
        combined_flags.merge(humidity_flags)

        # Light check
        light_flags = check_light_levels(sensor_data.get("light"))
        combined_flags.merge(light_flags)

        compound_flags = check_compound_conditions(temperature, humidity, soil_moisture)
        combined_flags.merge(compound_flags)
        return combined_flags

    def check_trends(self, hours: int = 1) -> FlagList:
        """Analyze sensor patterns over time"""
        all_flags: FlagList = FlagList()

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

        result = self.db.execute_query(query, (self.plant_id, hours))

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
            temp_row = next(
                (r for r in result if r["sensor_type"] == "temperature"), None
            )
            humidity_row = next(
                (r for r in result if r["sensor_type"] == "humidity"), None
            )

            if temp_row and humidity_row:
                avg_temp = temp_row["avg_value"]
                avg_humidity = humidity_row["avg_value"]

                vpd = calculate_vpd(avg_temp, avg_humidity)
                if vpd < 0.5:
                    all_flags.add_flag("vpd_low")
                elif vpd > 2.0:
                    all_flags.add_flag("vpd_high")
        return all_flags


#### UNUSED BUT COULD BE USEFUL ####

# def get_all_flags(self) -> FlagList:
#     """Get all flags with caching."""
#     # Try cache first
#     if cached_flags := self.cache.get_flag_data(self.plant_id):
#         return cached_flags

#     all_flags = FlagList()

#     # Check immediate conditions
#     immediate = self.check_immediate_conditions()
#     all_flags.merge(immediate)

#     # Check environmental status
#     env_status = self.check_environmental_status()
#     all_flags.merge(env_status)

#     # Check trends
#     trends = self.check_trends()
#     all_flags.merge(trends)

#     self.cache.set_flag_data(self.plant_id, all_flags)
#     return all_flags
