"""This module provides functionality for monitoring 
and flagging conditions of plants based on sensor data.
"""

import json
import logging
from datetime import timedelta
from helpers import get_time
from used_types import FlagList

from database import (
    Database,
    get_current_reading,
    check_shock_events,
    get_full_average_reading,
    get_trend_data,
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
        self.logger = logging.getLogger(__name__)
        self.OPTIMAL_STATS: dict[str, int] = self._load_config()

    def _load_config(self) -> dict[str, int]:
        """Load the plant configuration from JSON file."""
        with open("./json/plant.json", "r", encoding="utf-8") as f:
            return json.load(f)



    def check_immediate_conditions(self) -> FlagList:
        """
        Check conditions that require immediate attention (e.g., watering, movement, humidity shock, drafts).

        Returns:
            FlagList: A list of flags representing immediate issues.
        """
        combined_flags = FlagList()

        # Retrieve current and average sensor readings using appropriate caches
        sensor_data = get_current_reading(self.db, self.plant_id)
        avg_readings = get_full_average_reading(self.db, self.plant_id)

        if not sensor_data:
            logger.warning("No current sensor data available for plant %d", self.plant_id)
            return combined_flags

        logger.debug("Current sensor data: %s", sensor_data)
        logger.debug("Average readings: %s", avg_readings)

        # Extract temperature and humidity values with proper mapping
        current_temp = sensor_data.get("temperature") if sensor_data else None
        current_humidity = sensor_data.get("humidity") if sensor_data else None
        avg_temp = avg_readings.get("temperature") if avg_readings else None
        avg_humidity = avg_readings.get("humidity") if avg_readings else None

        if current_temp is not None:
            logger.debug("Temperature readings - current: %s, average: %s", current_temp, avg_temp)
        else:
            logger.warning("Current temperature reading not available")

        if current_humidity is not None:
            logger.debug("Humidity readings - current: %s, average: %s", current_humidity, avg_humidity)
        else:
            logger.warning("Current humidity reading not available")

        # Check soil moisture spike relative to average
        current_moisture = sensor_data.get("soil_moisture")
        average_moisture = avg_readings.get("soil_moisture") if avg_readings else None
        if current_moisture is not None and average_moisture is not None and (current_moisture - average_moisture) > 15:
            combined_flags.add_flag("wat")

        # Check for humidity shock
        humidity_flags = check_humidity_shock(avg_humidity, current_humidity)
        combined_flags.merge(humidity_flags)

        # Check for drafts based on temperature and humidity differences
        draft_flags = check_draft(current_temp, avg_temp, current_humidity, avg_humidity)
        combined_flags.merge(draft_flags)

        # Check for shock events (indicating movement)
        if current_shock := sensor_data.get("shock", 0):
            if check_shock_events(current_shock, self.db, self.plant_id):
                combined_flags.add_flag("mv")

        return combined_flags


    def check_environmental_status(self) -> FlagList:
        """
        Monitor current environmental conditions (soil moisture, temperature, humidity, light, and compound conditions).

        Returns:
            FlagList: A list of flags representing the current environmental status.
        """
        optimal_stats: dict[str, int] = self.OPTIMAL_STATS
        combined_flags = FlagList()
        sensor_data = get_current_reading(self.db, self.plant_id)
        if sensor_data is None:
            logger.debug("No sensor data available.")
            return combined_flags
        
        if soil_moisture := sensor_data.get("soil_moisture"):
            # Soil moisture check
            soil_flags = check_soil_moisture(
                moisture=soil_moisture,
                watered_time=self.last_watered,
                optimal_stats=optimal_stats,
                recent_flags=self.recent_flags,
            )
            combined_flags.merge(soil_flags)

        # Temperature check
        if temperature := sensor_data.get("temperature"):
            temp_flags = check_temperature(temperature, optimal_stats)
            combined_flags.merge(temp_flags)

        # Humidity check
        if humidity := sensor_data.get("humidity"):
            humidity_flags = check_humidity(humidity, optimal_stats)
            combined_flags.merge(humidity_flags)

        # Light level check
        if light_data := sensor_data.get("light"):
            light_flags = check_light_levels(light_data)
            combined_flags.merge(light_flags)

        # Check compound environmental conditions (e.g., fungal risk, VPD, overwatering risk)
        if temperature and humidity and soil_moisture:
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

        # Retrieve trend data using the dedicated getter
        trend_data = get_trend_data(self.db, self.plant_id, hours)
        if not trend_data:
            logger.debug("No trend data available.")
            return all_flags


        # Extract sensor trend rows by sensor type
        humidity_row = next((row for row in trend_data if row["sensor_type"] == "humidity"), None)
        temperature_row = next((row for row in trend_data if row["sensor_type"] == "temperature"), None)
        soil_moisture_row = next((row for row in trend_data if row["sensor_type"] == "soil_moisture"), None)

 
        # Humidity trend check: flag drafts if fluctuations are high
        if humidity_row:
            std_dev = humidity_row["std_dev"] if humidity_row["std_dev"] else 0
            if std_dev > 2.0:
                all_flags.add_flag("dr")

        # Temperature trend check: flag unstable temperature readings
        if temperature_row:
            std_dev = temperature_row["std_dev"] if temperature_row["std_dev"] else 0
            if std_dev > 1.5:
                all_flags.add_flag("temp_unstable")

        # Soil moisture trend check: flag stagnancy if readings are too consistent over enough samples
        if soil_moisture_row:
            std_dev = soil_moisture_row["std_dev"] if soil_moisture_row["std_dev"] else 0
            if std_dev < 0.5 and soil_moisture_row["reading_count"] > 10:
                all_flags.add_flag("moisture_stagnant")

        # Compound trend: calculate VPD using average temperature and humidity
        if temperature_row and humidity_row:
            avg_temp = temperature_row["avg_value"]
            avg_humidity = humidity_row["avg_value"]
            vpd = calculate_vpd(avg_temp, avg_humidity)
            if vpd < 0.5:
                all_flags.add_flag("vpd_low")
            elif vpd > 2.0:
                all_flags.add_flag("vpd_high")

        return all_flags