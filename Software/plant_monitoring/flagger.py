"""This module provides functionality for monitoring
and flagging conditions of plants based on sensor data.
"""

import json
import logging
from datetime import timedelta
from helpers import get_time

from helpers.logging_config import get_component_logger
from used_types import FlagList

from database import (
    Database,
    get_current_reading,
    get_full_average_reading,
    get_trend_data,
    get_average_sensor_reading,
    update_shock,
)

from helpers.plant_monitoring_helpers import (
    check_humidity_shock,
    check_draft,
    check_humidity,
    check_light_levels,
    check_soil_moisture,
    check_temperature,
    check_compound_conditions,
)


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
        self.logger = get_component_logger("flagger", level=logging.INFO)
        self.OPTIMAL_STATS: dict[str, int] = self._load_config()
        self.previous_moisture:float = 15.0
        
        # Store recent flags for checking
        self.last_immediate = get_time()
        self.last_environmental = get_time()
        self.last_trend = get_time()
        self.last_inactivity = get_time()
        self.last_watered = get_time() - timedelta(hours=1)

    def _load_config(self) -> dict[str, int]:
        """Load the plant configuration from JSON file."""
        with open("./json/plant.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def check_immediate_conditions(self) -> FlagList:
        combined_flags = FlagList()
        current_data = get_current_reading(self.db, self.plant_id)
        avg_data = get_full_average_reading(self.db, self.plant_id)

        if not current_data or not avg_data:
            self.logger.warning("Missing sensor data for immediate conditions check")
            return combined_flags

        current_temp = current_data.get("temperature")
        current_humidity = current_data.get("humidity")
        current_shock = current_data.get("shock")

        avg_temp = avg_data.get("temperature")
        avg_humidity = avg_data.get("humidity")

        # Check for humidity shock and draft conditions
        if avg_humidity and current_humidity:
            humidity_flags = check_humidity_shock(avg_humidity, current_humidity)
            combined_flags.merge(humidity_flags)
            # Check for draft conditions
            if current_temp and avg_temp:
                draft_flags = check_draft(current_temp, avg_temp, current_humidity, avg_humidity)
                combined_flags.merge(draft_flags)

        if current_shock and current_shock > 0:
            update_shock(self.db, self.plant_id)
            combined_flags.add_flag("mv")

        return combined_flags

    def check_environmental_status(self) -> FlagList:
        """
        Monitor current environmental conditions (soil moisture, temperature, humidity, light).
        Returns early if required sensor data is missing.

        Returns:
            FlagList: A list of flags representing the current environmental status.
        """
        combined_flags = FlagList()
        optimal_stats: dict[str, int] = self.OPTIMAL_STATS

        # Get all required sensor data upfront
        sensor_data = get_current_reading(self.db, self.plant_id)
        avg_soil_moisture = get_average_sensor_reading(
            self.db, "soil_moisture", self.plant_id
        )

        if not sensor_data:
            self.logger.warning("Missing current sensor data for environmental check")
            return combined_flags

        # Extract all required values
        temperature = sensor_data.get("temperature")
        humidity = sensor_data.get("humidity") 
        light_data = sensor_data.get("light")

        # Handle soil moisture checks if data available
        if avg_soil_moisture:
            
            has_been_watered = (get_time() - self.last_watered).seconds < 3600 * 3  # 3 hours

            soil_flags = check_soil_moisture(
                moisture=avg_soil_moisture,
                optimal_stats=optimal_stats,
            )
            combined_flags.merge(soil_flags)
            
            if avg_soil_moisture > self.previous_moisture * 1.4 and not has_been_watered:
                
                combined_flags.remove_specific_flag("wh")
                combined_flags.add_flag("wat")
            else:
                self.previous_moisture = avg_soil_moisture

        else:

            self.logger.debug("Soil moisture reading is missing")

        # Handle temperature check if data available
        if temperature:
            temp_flags = check_temperature(temperature, optimal_stats)
            combined_flags.merge(temp_flags)
        else:
            self.logger.debug("Temperature reading is missing")
        # Humidity check
        if humidity:
            humidity_flags = check_humidity(humidity, optimal_stats)
            combined_flags.merge(humidity_flags)
        else:
            self.logger.debug("Humidity reading is missing")

        # Handle light check if data available
        if light_data is not None:
            light_flags = check_light_levels(light_data)
            combined_flags.merge(light_flags)
        else:
            self.logger.debug("Missing light data for environmental check")
            
        # Check compound conditions only if all required data is present
        if temperature and humidity and avg_soil_moisture:
            compound_flags = check_compound_conditions(
            temperature, humidity, avg_soil_moisture
            )
            combined_flags.merge(compound_flags)
        else:
            self.logger.debug("Missing sensor data for compound conditions check")
            
        return combined_flags

    def check_trends(self, hours: int = 1) -> FlagList:
        """
        Analyze sensor data trends over a given time period and flag anomalies.

        Args:
            hours (int, optional): The timeframe in hours for trend analysis. Defaults to 1.

        Returns:
            FlagList: A list of flags based on sensor trends.
        """
        all_flags = FlagList()

        trend_data = get_trend_data(self.db, self.plant_id, hours)
        if not trend_data:
            self.logger.debug("No trend data available.")
            return all_flags

        # Extract sensor trend rows by sensor type
        temperature_row = next(
            (row for row in trend_data if row["sensor_type"] == "temperature"), None
        )

        if (
            temperature_row
            and temperature_row["std_dev"]
            and temperature_row["std_dev"] > 1.5
        ):
            all_flags.add_flag("tu")

        return all_flags

    def check_all(self) -> FlagList:
        """Checks all flag conditions based on timing thresholds and returns combined flags."""
        combined = FlagList()
        current_time = get_time()

        if (current_time - self.last_immediate).seconds > 10:
            immediate_flags = self.check_immediate_conditions()
            if immediate_flags.has_flags():
                combined.merge(immediate_flags)
            self.last_immediate = current_time

        if (current_time - self.last_environmental).seconds >= 300:
            env_flags = self.check_environmental_status()
            if env_flags.has_flags():
                combined.merge(env_flags)
            self.last_environmental = current_time

        if (current_time - self.last_trend).seconds > 3600:
            trend_flags = self.check_trends()
            if trend_flags.has_flags():
                combined.merge(trend_flags)
            self.last_trend = current_time

        if (current_time - self.last_inactivity).seconds >= 1800:
            combined.add_flag("huh")
            self.last_inactivity = current_time

        return combined
