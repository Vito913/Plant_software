"""This module provides functionality for monitoring and flagging conditions of plants based on sensor data."""

import json
import logging
from datetime import timedelta
from pathlib import Path

from src.database import (
    Database,
    get_average_sensor_reading,
    get_current_readings,
    get_full_average_reading,
    get_trend_data,
    update_shock,
)
from src.helpers import (
    check_compound_conditions,
    check_draft,
    check_humidity,
    check_humidity_shock,
    check_light_levels,
    check_soil_moisture,
    check_temperature,
    get_time,
)
from src.used_types import FlagList
from src.utils.logging_config import get_component_logger


class Flagger:
    """Flagger class for monitoring plant conditions."""

    def __init__(self, db: Database, plant_id: int, verbose: bool) -> None:
        """Initialize a Flagger instance.

        Args:
            db (Database): The database connection.
            plant_id (int): The identifier of the plant to monitor.
            verbose: Whether to enable verbose logging.
        """
        self.logger = get_component_logger(
            "flagger",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.logger.info("Initializing Flagger for plant")
        self.db: Database = db
        self.plant_id: int = plant_id
        self.OPTIMAL_STATS: dict[str, int] = self._load_config()
        self.previous_moisture: float = 15.0

        # Store recent flags for checking
        self.last_immediate = get_time()
        self.last_environmental = get_time()
        self.last_trend = get_time()
        self.last_inactivity = get_time()
        self.last_watered = get_time() - timedelta(hours=1)

        self.logger.info("Flagger initialization complete")

    def check_immediate_conditions(self) -> FlagList:
        """Check for immediate conditions that require attention.

        Returns:
            FlagList: A list of flags related to immediate conditions.
        """
        combined_flags = FlagList()
        self.logger.debug("Checking immediate conditions")
        current_data = None
        avg_data = None

        try:
            current_data = get_current_readings(self.db, self.plant_id)
            avg_data = get_full_average_reading(self.db, self.plant_id)
        except Exception:
            self.logger.exception("Error checking immediate conditions")

        if not current_data or not avg_data:
            self.logger.debug("No immediate conditions to check")
            return combined_flags

        current_temp = current_data.get("temperature")
        avg_temp = avg_data.get("temperature")
        current_humidity = current_data.get("humidity")
        avg_humidity = avg_data.get("humidity")

        current_shock = current_data.get("shock")

        if current_humidity and avg_humidity:
            # Check for humidity shock and draft conditions
            humidity_flags = check_humidity_shock(avr_humidity=avg_humidity, cur_humidity=current_humidity)
            if humidity_flags.has_flags():
                self.logger.info("Humidity shock detected")
            combined_flags.merge(humidity_flags)

            if current_temp and avg_temp:
                # Check for draft conditions
                draft_flags = check_draft(
                    current_temp,
                    avg_temp,
                    current_humidity,
                    avg_humidity,
                )
                if draft_flags.has_flags():
                    self.logger.info("Draft condition detected")
                combined_flags.merge(draft_flags)

        if current_shock and current_shock > 0:
            self.logger.info("Shock detected")
            update_shock(self.db, self.plant_id)
            combined_flags.add_flag("mv")

        self.logger.debug("Immediate condition check complete")

        return combined_flags

    def check_environmental_status(self) -> FlagList:
        """Monitor current environmental conditions (soil moisture, temperature, humidity, light).

        Analyzes sensor readings and identifies conditions that require attention based on
        predefined optimal values and thresholds.

        Returns:
            FlagList: A list of flags representing the current environmental status.
        """
        combined_flags = FlagList()

        try:
            sensor_data = get_current_readings(self.db, self.plant_id)
            avg_soil_moisture = get_average_sensor_reading(
                self.db,
                "soil_moisture",
                self.plant_id,
            )
        except Exception:
            self.logger.exception("Failed to retrieve sensor data")
            return combined_flags

        # Extract required values (may be None if sensors not available)
        temperature = sensor_data.get("temperature")
        humidity = sensor_data.get("humidity")
        light_data = sensor_data.get("light")

        # check soil moisture
        soil_flags = check_soil_moisture(
            moisture=avg_soil_moisture,
            previous_moisture=self.previous_moisture,
            last_watered_time=self.last_watered,
            optimal_stats=self.OPTIMAL_STATS,
        )
        combined_flags.merge(soil_flags)

        if avg_soil_moisture and avg_soil_moisture > 0:
            # get the soil moisture change percentage
            moisture_change_pct = abs(avg_soil_moisture - self.previous_moisture) / self.previous_moisture * 100
            if moisture_change_pct < 30 or (moisture_change_pct > 20 and avg_soil_moisture > self.previous_moisture):
                # update the last watered time if the moisture change is less than 30%
                self.previous_moisture = avg_soil_moisture
                self.logger.debug(
                    "Updating previous moisture: %.2f -> %.2f",
                    self.previous_moisture,
                    avg_soil_moisture,
                )

        # Temperature check
        if temperature:
            temp_flags = check_temperature(temperature, self.OPTIMAL_STATS)
            combined_flags.merge(temp_flags)
        else:
            self.logger.debug("Temperature reading is missing")

        # Humidity check
        if humidity:
            humidity_flags = check_humidity(humidity, self.OPTIMAL_STATS)
            combined_flags.merge(humidity_flags)
        else:
            self.logger.debug("Humidity reading is missing")

        # Light level check
        if light_data:
            light_flags = check_light_levels(light_data)
            combined_flags.merge(light_flags)
        else:
            self.logger.debug("Light reading is missing")

        # Check compound conditions that depend on multiple factors
        if temperature and humidity and avg_soil_moisture:
            compound_flags = check_compound_conditions(
                temp=temperature,
                humidity=humidity,
                soil_moisture=avg_soil_moisture,
            )
            combined_flags.merge(compound_flags)
        else:
            self.logger.debug("Missing sensor data for compound condition checks")

        return combined_flags

    def check_trends(self, hours: int = 1) -> FlagList:
        """Analyze sensor data trends over a given time period and flag anomalies.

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
        temperature_row = next((row for row in trend_data if row["sensor_type"] == "temperature"), None)

        if temperature_row and temperature_row["std_dev"] and temperature_row["std_dev"] > 1.5:
            all_flags.add_flag("tu")

        return all_flags

    def check_all(self) -> FlagList:
        """Checks all flag conditions based on timing thresholds and returns combined flags."""
        combined = FlagList()
        current_time = get_time()

        if (current_time - self.last_immediate).seconds > 10:
            self.logger.debug("Checking immediate conditions")
            immediate_flags = self.check_immediate_conditions()
            if immediate_flags.has_flags():
                self.logger.info("Immediate flags detected")
                self.logger.debug("Immediate flags: %s", immediate_flags.flags)
                combined.merge(immediate_flags)
                self.last_inactivity = current_time
            self.last_immediate = current_time

        if (current_time - self.last_environmental).seconds >= 300:
            self.logger.debug("Checking environmental conditions")
            env_flags = self.check_environmental_status()
            if env_flags.has_flags():
                self.logger.info("Environmental flags detected")
                self.logger.debug("Environmental flags: %s", env_flags.flags)
                combined.merge(env_flags)
                self.last_inactivity = current_time
            self.last_environmental = current_time

        if (current_time - self.last_trend).seconds > 3600:
            self.logger.debug("Checking trend conditions")
            trend_flags = self.check_trends()
            if trend_flags.has_flags():
                self.logger.info("Trend flags detected")
                self.logger.debug("Trend flags: %s", trend_flags.flags)
                combined.merge(trend_flags)
            self.last_trend = current_time

        if (current_time - self.last_inactivity).seconds >= 1800:
            combined.add_flag("huh")
            self.logger.info("Inactivity flag added")
            self.last_inactivity = current_time
        return combined

    @staticmethod
    def _load_config() -> dict[str, int]:
        """Load the plant configuration from JSON file."""
        config_path = Path("./json/plant.json")
        with config_path.open(encoding="utf-8") as f:
            config_data = json.load(f)
        return {key: int(value) for key, value in config_data.items()}
