"""This module provides functionality for monitoring
and flagging conditions of plants based on sensor data.
"""

import json
import logging
from datetime import timedelta
import time

from src.database import (
    Database,
    get_average_sensor_reading,
    get_full_average_reading,
    get_trend_data,
    update_shock,
    get_current_readings,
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
from src.utils.logging_config import get_component_logger
from src.used_types import FlagList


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
        self.logger.info("Initializing Flagger for plant", extra={"plant_id": plant_id, "component": "flagger"})
        self.OPTIMAL_STATS: dict[str, int] = self._load_config()
        self.previous_moisture: float = 15.0

        # Store recent flags for checking
        self.last_immediate = get_time()
        self.last_environmental = get_time()
        self.last_trend = get_time()
        self.last_inactivity = get_time()
        self.last_watered = get_time() - timedelta(hours=1)

        self.logger.info(
            "Flagger initialization complete",
            extra={
                "plant_id": plant_id,
                "optimal_temp": self.OPTIMAL_STATS.get("temp", None),
                "optimal_humidity": self.OPTIMAL_STATS.get("humidity", None),
                "optimal_moisture": self.OPTIMAL_STATS.get("moisture", None),
                "component": "flagger",
            },
        )

    def _load_config(self) -> dict[str, int]:
        """Load the plant configuration from JSON file."""
        try:
            start_time = time.time()
            with open("./json/plant.json", encoding="utf-8") as f:
                config_data = json.load(f)

            # Ensure all values are integers
            typed_config: dict[str, int] = {}
            for key, value in config_data.items():
                try:
                    typed_config[key] = int(value)
                except (ValueError, TypeError) as exc:
                    self.logger.error(
                        "Invalid configuration value",
                        extra={
                            "key": key,
                            "value": value,
                            "expected_type": "int",
                            "actual_type": type(value).__name__,
                            "error": str(exc),
                            "component": "flagger",
                        },
                    )
                    raise ValueError(f"Config value for '{key}' must be an integer, error:", exc) from exc

            elapsed = time.time() - start_time
            self.logger.debug(
                "Configuration loaded successfully",
                extra={
                    "config_keys": list(typed_config.keys()),
                    "config_file": "./json/plant.json",
                    "elapsed_ms": round(elapsed * 1000, 2),
                    "component": "flagger",
                },
            )
            return typed_config

        except FileNotFoundError as e:
            self.logger.error(
                "Configuration file not found", extra={"file_path": "./json/plant.json", "error": str(e), "component": "flagger"}
            )
            raise
        except json.JSONDecodeError as e:
            self.logger.error(
                "Invalid JSON in configuration file",
                extra={"file_path": "./json/plant.json", "error": str(e), "line": e.lineno, "column": e.colno, "component": "flagger"},
            )
            raise

    def check_immediate_conditions(self) -> FlagList:
        """Check for immediate conditions that require attention.

        Returns:
            FlagList: A list of flags related to immediate conditions.
        """
        start_time = time.time()
        combined_flags = FlagList()
        self.logger.debug("Checking immediate conditions", extra={"plant_id": self.plant_id, "component": "flagger"})

        try:
            current_data = get_current_readings(self.db, self.plant_id)
            avg_data = get_full_average_reading(self.db, self.plant_id)

            if not current_data or not avg_data:
                self.logger.warning(
                    "Missing sensor data for immediate conditions check",
                    extra={
                        "plant_id": self.plant_id,
                        "current_data_available": bool(current_data),
                        "avg_data_available": bool(avg_data),
                        "component": "flagger",
                    },
                )
                return combined_flags

            current_temp = current_data.get("temperature")
            current_humidity = current_data.get("humidity")
            current_shock = current_data.get("shock")

            avg_temp = avg_data.get("temperature")
            avg_humidity = avg_data.get("humidity")

            self.logger.debug(
                "Sensor data retrieved",
                extra={
                    "plant_id": self.plant_id,
                    "current_temp": current_temp,
                    "current_humidity": current_humidity,
                    "current_shock": current_shock,
                    "avg_temp": avg_temp,
                    "avg_humidity": avg_humidity,
                    "component": "flagger",
                },
            )

            if current_humidity is not None and avg_humidity is not None:
                # Check for humidity shock and draft conditions
                humidity_flags = check_humidity_shock(avr_humidity=avg_humidity, cur_humidity=current_humidity)
                if humidity_flags.has_flags():
                    self.logger.info(
                        "Humidity shock detected",
                        extra={
                            "plant_id": self.plant_id,
                            "current_humidity": current_humidity,
                            "avg_humidity": avg_humidity,
                            "flags": humidity_flags.flags,
                            "component": "flagger",
                        },
                    )
                combined_flags.merge(humidity_flags)

                if current_temp is not None and avg_temp is not None:
                    # Check for draft conditions
                    draft_flags = check_draft(current_temp, avg_temp, current_humidity, avg_humidity)
                    if draft_flags.has_flags():
                        self.logger.info(
                            "Draft condition detected",
                            extra={
                                "plant_id": self.plant_id,
                                "current_temp": current_temp,
                                "avg_temp": avg_temp,
                                "current_humidity": current_humidity,
                                "avg_humidity": avg_humidity,
                                "flags": draft_flags.flags,
                                "component": "flagger",
                            },
                        )
                    combined_flags.merge(draft_flags)

            if current_shock and current_shock > 0:
                self.logger.info("Shock detected", extra={"plant_id": self.plant_id, "shock_value": current_shock, "component": "flagger"})
                update_shock(self.db, self.plant_id)
                combined_flags.add_flag("mv")

            elapsed = time.time() - start_time
            self.logger.debug(
                "Immediate condition check complete",
                extra={
                    "plant_id": self.plant_id,
                    "flags": combined_flags.flags,
                    "elapsed_ms": round(elapsed * 1000, 2),
                    "component": "flagger",
                },
            )
            return combined_flags

        except Exception as e:
            self.logger.error(
                "Error checking immediate conditions",
                extra={"plant_id": self.plant_id, "error": str(e), "error_type": type(e).__name__, "component": "flagger"},
            )
            return combined_flags

    def check_environmental_status(self) -> FlagList:
        """
        Monitor current environmental conditions (soil moisture, temperature, humidity, light).

        Analyzes sensor readings and identifies conditions that require attention based on
        predefined optimal values and thresholds.

        Returns:
            FlagList: A list of flags representing the current environmental status.
        """
        combined_flags = FlagList()
        optimal_stats: dict[str, int] = self.OPTIMAL_STATS
        soil_moisture_value: float = 0.5  # Default value if no reading available

        # Get all required sensor data upfront
        try:
            sensor_data = get_current_readings(self.db, self.plant_id)
            avg_soil_moisture = get_average_sensor_reading(self.db, "soil_moisture", self.plant_id)
        except Exception as e:
            self.logger.error("Failed to retrieve sensor data: %s", e)
            return combined_flags

        # Extract required values (may be None if sensors not available)
        temperature = sensor_data.get("temperature")
        humidity = sensor_data.get("humidity")
        light_data = sensor_data.get("light")

        # Handle soil moisture checks if data available
        if avg_soil_moisture is not None:
            soil_moisture_value = float(avg_soil_moisture)
            has_been_watered = (get_time() - self.last_watered).total_seconds() > 3600 * 3

            # Check soil moisture against thresholds
            soil_flags = check_soil_moisture(
                moisture=soil_moisture_value,
                optimal_stats=optimal_stats,
            )
            combined_flags.merge(soil_flags)

            # Detect watering events by comparing with previous moisture value
            if soil_moisture_value > self.previous_moisture * 1.4 and not has_been_watered:
                combined_flags.remove_specific_flag("wh")
                combined_flags.add_flag("wat")
                self.last_watered = get_time()
            else:
                if soil_moisture_value > 0:
                    self.previous_moisture = soil_moisture_value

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

        # Check compound conditions that depend on multiple factors
        if temperature and humidity and soil_moisture_value:
            compound_flags = check_compound_conditions(temp=temperature, humidity=humidity, soil_moisture=soil_moisture_value)
            combined_flags.merge(compound_flags)
        else:
            self.logger.debug("Missing sensor data for compound condition checks")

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
        temperature_row = next((row for row in trend_data if row["sensor_type"] == "temperature"), None)

        if temperature_row and temperature_row["std_dev"] and temperature_row["std_dev"] > 1.5:
            all_flags.add_flag("tu")

        return all_flags

    def check_all(self) -> FlagList:
        """Checks all flag conditions based on timing thresholds and returns combined flags."""
        start_time = time.time()
        combined = FlagList()
        current_time = get_time()

        self.logger.debug(
            "Starting comprehensive flag check",
            extra={
                "plant_id": self.plant_id,
                "time_since_immediate": (current_time - self.last_immediate).seconds,
                "time_since_environmental": (current_time - self.last_environmental).seconds,
                "time_since_trend": (current_time - self.last_trend).seconds,
                "time_since_inactivity": (current_time - self.last_inactivity).seconds,
                "component": "flagger",
            },
        )

        if (current_time - self.last_immediate).seconds > 10:
            immediate_flags = self.check_immediate_conditions()
            if immediate_flags.has_flags():
                self.logger.info(
                    "Immediate flags detected",
                    extra={"plant_id": self.plant_id, "flags": immediate_flags.flags, "component": "flagger"},
                )
                combined.merge(immediate_flags)
            self.last_immediate = current_time

        if (current_time - self.last_environmental).seconds >= 300:
            env_flags = self.check_environmental_status()
            if env_flags.has_flags():
                self.logger.info(
                    "Environmental flags detected",
                    extra={"plant_id": self.plant_id, "flags": env_flags.flags, "component": "flagger"},
                )
                combined.merge(env_flags)
            self.last_environmental = current_time

        if (current_time - self.last_trend).seconds > 3600:
            trend_flags = self.check_trends()
            if trend_flags.has_flags():
                self.logger.info(
                    "Trend flags detected", extra={"plant_id": self.plant_id, "flags": trend_flags.flags, "component": "flagger"}
                )
                combined.merge(trend_flags)
            self.last_trend = current_time

        if (current_time - self.last_inactivity).seconds >= 1800:
            self.logger.info(
                "Inactivity flag added",
                extra={
                    "plant_id": self.plant_id,
                    "flag": "huh",
                    "inactive_seconds": (current_time - self.last_inactivity).seconds,
                    "component": "flagger",
                },
            )
            combined.add_flag("huh")
            self.last_inactivity = current_time

        elapsed = time.time() - start_time
        self.logger.debug(
            "Comprehensive flag check complete",
            extra={
                "plant_id": self.plant_id,
                "total_flags": len(combined.flags),
                "flags": combined.flags,
                "elapsed_ms": round(elapsed * 1000, 2),
                "component": "flagger",
            },
        )
        return combined
