"""This module provides functionality for monitoring and flagging conditions of plants based on sensor data."""

from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
from typing import Final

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
    check_humidity_spike,
    check_light_levels,
    check_soil_moisture,
    check_temperature,
    update_average_soil_moisture,
)
from src.helpers.flagger_helper import NIGHT_PERIODS
from src.used_types import FlagList
from src.utils import (
    ensure_timezone_aware,
    get_time,
    get_time_of_day,
)
from src.utils.logging_config import get_component_logger

QUIET_BEFORE_SLEEP: Final = timedelta(minutes=5)  # how long a night must be undisturbed before sleep returns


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
            component="flagger",
            name="class",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.logger.info("Initializing Flagger for plant")
        self.db: Database = db
        self.plant_id: int = plant_id
        self.OPTIMAL_STATS: dict[str, int] = self._load_config()
        self.previous_moisture: float = 15.0
        self.sleeping: bool = False
        self.last_disturbed: datetime | None = None  # Last time something kept the plant awake at night
        self.night_light_reported: bool = False  # A light that stays on is one disturbance, not one a minute
        self.draft_active: bool = False  # Track if a draft is currently active

        # Store recent flags for checking - ensure all are timezone-aware
        current_time = get_time()  # This now returns a timezone-aware datetime
        self.last_immediate = current_time
        self.last_environmental = current_time
        self.last_trend = current_time
        self.last_inactivity = current_time
        self.last_watered = current_time - timedelta(hours=1)

        self.logger.info("Flagger initialization complete")

    def check_immediate_conditions(self) -> FlagList:
        """Check for immediate conditions that require attention.

        Returns:
            FlagList: A list of flags related to immediate conditions.
        """
        combined_flags = FlagList()
        current_data = None
        avg_data = None
        self.logger.debug("Checking immediate conditions")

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
            humidity_flags = check_humidity_spike(
                avr_humidity=avg_humidity,
                cur_humidity=current_humidity,
                logger=self.logger,
            )
            if humidity_flags.has_flags():
                self.logger.info("Humidity shock detected")
            combined_flags.merge(humidity_flags)

            if current_temp and avg_temp:
                # Check for draft conditions, passing the current draft state
                draft_flags = check_draft(
                    current_temp,
                    avg_temp,
                    current_humidity,
                    avg_humidity,
                    logger=self.logger,
                    draft_active=self.draft_active,
                )

                # Update draft state based on returned flags
                if draft_flags.has_flag("dr"):
                    self.logger.info("Draft condition detected")
                    self.draft_active = True
                elif draft_flags.has_flag("drs"):
                    self.logger.info("Draft has stopped")
                    self.draft_active = False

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
        self.logger.debug("Checking environmental conditions")
        if self.draft_active:
            combined_flags.add_flag("dr")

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

        temperature = sensor_data.get("temperature")
        humidity = sensor_data.get("humidity")
        light_data = sensor_data.get("light")

        # check soil moisture
        soil_flags = check_soil_moisture(
            moisture=avg_soil_moisture,
            previous_moisture=self.previous_moisture,
            last_watered_time=self.last_watered,
            optimal_stats=self.OPTIMAL_STATS,
            logger=self.logger,
        )
        combined_flags.merge(soil_flags)

        # Update last watered time if watering condition is detected
        if soil_flags.has_flags() and "wat" in soil_flags.flags:
            self.logger.info("Watering condition detected")
            self.last_watered = get_time()
        # Check if soil moisture is updatable
        should_update = update_average_soil_moisture(
            current_soil=avg_soil_moisture,
            previous_soil=self.previous_moisture,
            logger=self.logger,
        )
        if should_update and avg_soil_moisture:
            self.previous_moisture = avg_soil_moisture
        # Temperature check
        if temperature:
            temp_flags = check_temperature(
                temperature,
                self.OPTIMAL_STATS,
                logger=self.logger,
            )
            combined_flags.merge(temp_flags)
        else:
            self.logger.debug("Temperature reading is missing")

        # Humidity check
        if humidity:
            humidity_flags = check_humidity(
                humidity,
                self.OPTIMAL_STATS,
                logger=self.logger,
            )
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
                logger=self.logger,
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
        self.logger.debug("Checking trend conditions")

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

    def check_night(self, current_time: datetime) -> FlagList:
        """Check for critical conditions during night."""
        flags = FlagList()
        light_on = False
        try:
            # Get current sensor readings
            current_data = get_current_readings(self.db, self.plant_id)
            avg_soil_moisture = get_average_sensor_reading(
                self.db,
                "soil_moisture",
                self.plant_id,
            )

            # Ensure current_time is timezone-aware
            current_time = ensure_timezone_aware(current_time)

            # get info for night watering - ensure timezone consistency
            hours_since_watered = (current_time - ensure_timezone_aware(self.last_watered)).total_seconds() / 3600

            if not avg_soil_moisture or avg_soil_moisture == 0:
                self.logger.warning("Invalid soil moisture reading: %s", avg_soil_moisture)
                return flags

            # Check for watering events
            if avg_soil_moisture > self.previous_moisture * 1.3 and hours_since_watered > 4:
                self.logger.info("Night watering event detected")
                flags.add_flag("nwat")
                self.last_watered = current_time

            # check if soil moisture is updatable
            should_update = update_average_soil_moisture(
                current_soil=avg_soil_moisture,
                previous_soil=self.previous_moisture,
                logger=self.logger,
            )
            if should_update:
                self.previous_moisture = avg_soil_moisture

                self.logger.debug("Previous soil moisture updated to: %.2f", self.previous_moisture)
            # Check for light disruptions at night
            if current_data and "light" in current_data and current_data["light"] > 100:
                light_on = True
                if not self.night_light_reported:
                    self.logger.info("Night light disruption detected")
                    flags.add_flag("nlh")
                    self.night_light_reported = True

            # Check for movement/shock
            if current_data and "shock" in current_data and current_data["shock"] > 0:
                self.logger.info("Night movement detected")
                flags.add_flag("nmv")
                update_shock(self.db, self.plant_id)

        except Exception:
            self.logger.exception("Error during night monitoring")
            return flags

        else:
            self.logger.debug("Night monitoring complete")
            if light_on or flags.has_flags():
                self.sleeping = False
                self.last_disturbed = current_time
            return flags

    def check_all(self) -> FlagList:
        """Checks all flag conditions based on timing thresholds and returns combined flags."""
        combined = FlagList()
        current_time = get_time()  # This is now timezone-aware
        time_of_day = get_time_of_day()

        is_night = time_of_day in NIGHT_PERIODS
        was_asleep = self.sleeping
        is_quiet = self.last_disturbed is None or ensure_timezone_aware(current_time) - self.last_disturbed >= QUIET_BEFORE_SLEEP
        if is_night and not was_asleep and is_quiet:
            self.logger.info("Falling to sleep.")
            combined.add_flag("sleep")
            self.sleeping = True
            self.night_light_reported = False

        elif not is_night and was_asleep:
            self.logger.info("Waking up")
            combined.add_flag("wake")
            self.sleeping = False

        # Ensure all datetime objects are timezone-aware before comparison
        last_immediate_aware = ensure_timezone_aware(self.last_immediate)
        last_environmental_aware = ensure_timezone_aware(self.last_environmental)
        last_trend_aware = ensure_timezone_aware(self.last_trend)
        last_inactivity_aware = ensure_timezone_aware(self.last_inactivity)

        if not is_night:
            if (current_time - last_immediate_aware).total_seconds() > 10:
                immediate_flags = self.check_immediate_conditions()
                if immediate_flags.has_flags():
                    self.logger.info("Immediate flags detected")
                    self.logger.debug("Immediate flags: %s", immediate_flags.flags)
                    combined.merge(immediate_flags)
                    self.last_inactivity = current_time
                self.last_immediate = current_time

            if (current_time - last_environmental_aware).total_seconds() >= 300:
                env_flags = self.check_environmental_status()
                if env_flags.has_flags():
                    self.logger.info("Environmental flags detected")
                    self.logger.debug("Environmental flags: %s", env_flags.flags)
                    combined.merge(env_flags)
                    self.last_inactivity = current_time
                self.last_environmental = current_time

            if (current_time - last_trend_aware).total_seconds() > 3600:
                trend_flags = self.check_trends()
                if trend_flags.has_flags():
                    self.logger.info("Trend flags detected")
                    self.logger.debug("Trend flags: %s", trend_flags.flags)
                    combined.merge(trend_flags)
                self.last_trend = current_time

            if (current_time - last_inactivity_aware).total_seconds() >= 1800:
                combined.add_flag("huh")
                self.logger.info("Inactivity flag added")
                self.last_inactivity = current_time

        elif (current_time - last_immediate_aware).total_seconds() > 60:
            night_flags = self.check_night(current_time)
            if night_flags.has_flags():
                self.logger.info("Night flags detected")
                self.logger.debug("Night flags: %s", night_flags.flags)
                combined.merge(night_flags)
                self.last_inactivity = current_time
            self.last_immediate = current_time
        return combined

    @staticmethod
    def _load_config() -> dict[str, int]:
        """Load the plant configuration from JSON file."""
        config_path = Path("./configs/plant.json")
        with config_path.open(encoding="utf-8") as f:
            config_data = json.load(f)
        return {key: int(value) for key, value in config_data.items()}
