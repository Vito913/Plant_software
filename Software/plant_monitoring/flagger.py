"""This module provides functionality for monitoring 
and flagging conditions of plants based on sensor data.
"""

import json
import logging
from datetime import timedelta
from helpers import get_time, get_time_of_day
from used_types import FlagList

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
    get_messages_from_flags,
    Cache,
)


logger = logging.getLogger(__name__)


class Flagger:
    def __init__(self, db: Database, plant_id: int) -> None:
        """
        Initialize a Flagger instance.

        Args:
            db (Database): The database connection.
            plant_id (int): The identifier of the plant to monitor.
        """
        self.db: Database = db
        self.plant_id: int = plant_id
        self.last_watered = get_time() - timedelta(hours=1)
        self.recent_flags: list = []  # list to hold recent flag data
        self.actual_data_cache: Cache = Cache(timedelta(minutes=2))
        self.immediate_cache: Cache = Cache(timedelta(seconds=3))
        self.average_cache: Cache = Cache(timedelta(minutes=5))
        self.logger = logging.getLogger(__name__)
        self.OPTIMAL_STATS: dict[str, int] = self._load_config()

    def _load_config(self) -> dict[str, int]:
        """Load the plant configuration from JSON file."""
        with open("./json/plant.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def get_cached_sensor_data(self, cache: Cache) -> dict[str, float | int]:
        """
        Retrieve sensor data using the provided cache.
        If data is not in cache, fetch it from the database, cache it, and then return.
        """
        if (cached_data := cache.get_sensor_data(self.plant_id)) is not None:
            return cached_data
        sensor_data = get_current_readings(self.db, self.plant_id)
        cache.set_sensor_data(self.plant_id, sensor_data)
        return sensor_data

    def average_cached_sensor_data(self) -> dict[str, float | int]:
        """
        Retrieve average sensor data using caching.
        """
        if (cached_data := self.average_cache.get_sensor_data(self.plant_id)) is not None:
            return cached_data
        sensor_data = get_full_average_reading(self.db, self.plant_id)
        self.average_cache.set_sensor_data(self.plant_id, sensor_data)
        return sensor_data

    def check_immediate_conditions(self) -> FlagList:
        """
        Check conditions that require immediate attention (e.g., watering, movement, humidity shock, drafts).

        Returns:
            FlagList: A list of flags representing immediate issues.
        """
        combined_flags = FlagList()

        # Retrieve current and average sensor readings using appropriate caches
        current_readings = self.get_cached_sensor_data(self.immediate_cache)
        avg_readings = self.average_cached_sensor_data()

        if not (current_readings and avg_readings):
            logger.debug("Missing current or average sensor readings.")
            return combined_flags

        # Check soil moisture spike relative to average
        current_moisture = current_readings.get("soil_moisture")
        average_moisture = avg_readings.get("soil_moisture")
        logger.debug(f"Current moisture: {current_moisture}")
        if current_moisture is not None and average_moisture is not None and (current_moisture - average_moisture) > 15:
            combined_flags.add_flag("wat")

        # Check for shock events (indicating movement)
        current_shock = current_readings.get("shock", 0)
        if check_shock_events(current_shock, self.db, self.plant_id):
            combined_flags.add_flag("mv")

        # Check for humidity shock
        current_humidity = current_readings.get("humidity")
        average_humidity = avg_readings.get("humidity")
        humidity_flags = check_humidity_shock(average_humidity, current_humidity)
        combined_flags.merge(humidity_flags)

        # Check for drafts based on temperature and humidity differences
        current_temperature = current_readings.get("temperature")
        average_temperature = avg_readings.get("temperature")
        draft_flags = check_draft(current_temperature, average_temperature, current_humidity, average_humidity)
        combined_flags.merge(draft_flags)

        return combined_flags

    def check_environmental_status(self) -> FlagList:
        """
        Monitor current environmental conditions (soil moisture, temperature, humidity, light, and compound conditions).

        Returns:
            FlagList: A list of flags representing the current environmental status.
        """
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

        # Temperature check
        temperature = sensor_data.get("temperature")
        temp_flags = check_temperature(temperature, optimal_stats)
        combined_flags.merge(temp_flags)

        # Humidity check
        humidity = sensor_data.get("humidity")
        humidity_flags = check_humidity(humidity, optimal_stats)
        combined_flags.merge(humidity_flags)

        # Light level check
        light_flags = check_light_levels(sensor_data.get("light"))
        combined_flags.merge(light_flags)

        # Check compound environmental conditions (e.g., fungal risk, VPD, overwatering risk)
        compound_flags = check_compound_conditions(temperature, humidity, soil_moisture)
        combined_flags.merge(compound_flags)
        
        return combined_flags

    def check_trends(self, hours: int = 1) -> FlagList:
        """
        Analyze sensor data trends over a given time period and flag anomalies (e.g., unstable temperature, drafts, stagnant moisture).

        Args:
            hours (int, optional): The timeframe in hours for trend analysis. Defaults to 1.

        Returns:
            FlagList: A list of flags based on sensor trends.
        """
        all_flags = FlagList()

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

                # Detect drafts if humidity fluctuates significantly
                if sensor_type == "humidity" and std_dev > 2.0:
                    all_flags.add_flag("dr")
                # Flag unstable temperature readings
                if sensor_type == "temperature" and std_dev > 1.5:
                    all_flags.add_flag("temp_unstable")
                # Check for light instability during daytime
                if sensor_type == "light" and get_time_of_day() != "night":
                    if std_dev > (avg_value * 0.3):  
                        all_flags.add_flag("light_unstable")
                # Flag soil moisture stagnancy if readings are overly consistent
                if sensor_type == "soil_moisture":
                    if std_dev < 0.5 and row["reading_count"] > 10:
                        all_flags.add_flag("moisture_stagnant")

            # Compound trend: calculate VPD using average temperature and humidity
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
        
        return all_flags

    def build_notification(self) -> dict[str, str]:
        """
        Build a notification message that consolidates all environmental flags into a single alert.
        The message is prefixed with '@plant_monitoring' so that the monitoring system can directly use it.

        Returns:
            dict[str, str]: A dictionary with keys 'recipient' (set to '@plant_monitoring') and 'message' (the alert message).
        """
        # Merge all flags from immediate, current status, and trend checks
        combined_flags = FlagList()
        combined_flags.merge(self.check_immediate_conditions())
        combined_flags.merge(self.check_environmental_status())
        combined_flags.merge(self.check_trends())
        
        # Import the helper to convert flags into textual messages
        
        flag_messages = get_messages_from_flags(combined_flags)

        if not flag_messages:
            notification_message = "No alerts detected."
        else:
            # Combine all individual messages into one string
            messages_text = ". ".join(msg for msg, _ in flag_messages)
            notification_message = f"{messages_text}."

        full_message = f"@plant_monitoring {notification_message}"
        return {"recipient": "@plant_monitoring", "message": full_message}
