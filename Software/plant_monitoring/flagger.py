"""This module provides functionality for monitoring
and flagging conditions of plants based on sensor data.
"""

import json
import logging
from datetime import timedelta
from database.database_getters import get_average_sensor_reading
from database.database_setters import update_shock
from helpers import get_time

from helpers.logging_config import get_component_logger
from used_types import FlagList

from database import (
    Database,
    get_current_reading,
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
        self.last_watered = get_time() - timedelta(hours=1)
        self.recent_flags: list = []
        self.logger = get_component_logger("flagger", level=logging.INFO)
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

        # Get current and average readings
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

        # Check for humidity shock
        humidity_flags = check_humidity_shock(avg_humidity, current_humidity)
        combined_flags.merge(humidity_flags)

        # Check for drafts based on temperature and humidity differences
        draft_flags = check_draft(
            current_temp, avg_temp, current_humidity, avg_humidity
        )
        combined_flags.merge(draft_flags)

        # Check for shock events (indicating movement)
        if current_shock:
            if current_shock > 0:
                update_shock(self.db, self.plant_id)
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
        avg_soil_moisture = get_average_sensor_reading(
            self.db, "soil_moisture", self.plant_id
        )

        if not sensor_data:
            self.logger.debug("No sensor data available.")
            return combined_flags

        temperature = sensor_data.get("temperature")
        humidity = sensor_data.get("humidity")
        light_data = sensor_data.get("light")

        if avg_soil_moisture:
            # Soil moisture check
            soil_flags = check_soil_moisture(
                moisture=avg_soil_moisture,
                recent_flags=self.recent_flags,
                watered_time=self.last_watered,
                optimal_stats=optimal_stats,
            )
            combined_flags.merge(soil_flags)
        else:
            self.logger.debug("Soil moisture reading is missing")

        # Temperature check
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

        # Light level check
        if light_data:
            light_flags = check_light_levels(light_data)
            combined_flags.merge(light_flags)
        else:
            self.logger.debug("Light reading is missing")

        # Check compound environmental conditions
        if temperature and humidity and avg_soil_moisture:
            compound_flags = check_compound_conditions(
                temperature, humidity, avg_soil_moisture
            )
            combined_flags.merge(compound_flags)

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
        humidity_row = next(
            (row for row in trend_data if row["sensor_type"] == "humidity"), None
        )
        temperature_row = next(
            (row for row in trend_data if row["sensor_type"] == "temperature"), None
        )
        # Process trends and add flags
        if humidity_row and humidity_row["std_dev"] and humidity_row["std_dev"] > 2.0:
            all_flags.add_flag("dr")

        if (
            temperature_row
            and temperature_row["std_dev"]
            and temperature_row["std_dev"] > 1.5
        ):
            all_flags.add_flag("temp_unstable")

        return all_flags
