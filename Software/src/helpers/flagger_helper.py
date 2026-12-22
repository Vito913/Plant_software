"""Environmental monitoring and flag processing module for plant monitoring system."""

from datetime import datetime
import logging
import math
from typing import Final

from langchain.schema.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.database import Database, get_average_sensor_reading, get_current_readings
from src.used_types import EmotionalResponseProtocol, FlagList
from src.utils.time_utils import get_time, get_time_of_day

from .tool_helper import combine_flags, generate_flag_based_sensor_data

# Values of get_time_of_day that count as night
NIGHT_PERIODS: Final[frozenset[str]] = frozenset({"midnight", "pre-dawn", "late evening"})

# How each condition is written in an event message
CONDITION_FORMATS: Final[dict[str, str]] = {
    "temperature": "{:g} C",
    "humidity": "humidity {:g}%",
    "soil_moisture": "soil moisture {:g}%",
    "light_level": "light {:g} lux",
}

# The conditions each flag makes a statement about. Other flags get no reading.
FLAG_CONDITIONS: Final[dict[str, tuple[str, ...]]] = {
    "wl": ("soil_moisture",),
    "wh": ("soil_moisture",),
    "wat": ("soil_moisture",),
    "nwat": ("soil_moisture",),
    "ll": ("light_level",),
    "lmh": ("light_level",),
    "vhl": ("light_level",),
    "nlh": ("light_level",),
    "th": ("temperature",),
    "tl": ("temperature",),
    "tu": ("temperature",),
    "hl": ("humidity",),
    "hh": ("humidity",),
    "hs": ("humidity",),
    "hd": ("humidity",),
    "dr": ("temperature", "humidity"),
    "fr": ("temperature", "humidity"),
    "lvpd": ("temperature", "humidity"),
    "hvpd": ("temperature", "humidity"),
    "or": ("soil_moisture", "humidity"),
}


def check_temperature(temp: float, optimal_stats: dict[str, int], logger: logging.Logger) -> FlagList:
    """Check temperature conditions.

    Args:
        temp (float): The current temperature reading.
        optimal_stats (dict[str, int]): The optimal temperature statistics.
        logger (logging.Logger): Logger object for logging messages.

    Returns:
        FlagList: Contains appropriate temperature flags.
    """
    if temp < optimal_stats["min_temp"]:
        return FlagList(["tl"])
    if temp > optimal_stats["max_temp"]:
        return FlagList(["th"])
    logger.debug("Temperature is within optimal range")
    return FlagList()


def check_humidity_spike(avr_humidity: float, cur_humidity: float, logger: logging.Logger) -> FlagList:
    """Check for sudden humidity changes.

    Args:
        avr_humidity: Average humidity reading
        cur_humidity: Current humidity reading
        logger: Logger object for logging messages

    Returns:
        FlagList: Contains 'hs' flag if humidity spike is detected
    """
    flags = FlagList()

    if cur_humidity in {None, 0} or avr_humidity in {None, 0}:
        logger.warning(
            "Invalid or missing humidity readings: current=%s, average=%s",
            cur_humidity,
            avr_humidity,
        )
        return flags

    delta = abs(cur_humidity - avr_humidity)
    if delta > 15:
        flag_type = "hs" if cur_humidity > avr_humidity else "hd"
        flags.add_flag(flag_type)
        logger.debug(
            "Humidity spike detected: delta=%f, current=%f, average=%f",
            delta,
            cur_humidity,
            avr_humidity,
        )
    return flags


def check_draft(
    cur_temp: float,
    avg_temp: float,
    cur_humidity: float,
    avg_humidity: float,
    logger: logging.Logger,
    draft_active: bool,
) -> FlagList:
    """Check for draft conditions based on temperature and humidity changes.

    Args:
        cur_temp: Current temperature reading
        avg_temp: Average temperature reading
        cur_humidity: Current humidity reading
        avg_humidity: Average humidity reading
        logger: Logger object for logging messages
        draft_active: Whether a draft was previously detected

    Returns:
        FlagList: Contains 'dr' flag if draft conditions are detected,
                  or 'drs' flag if draft was active but has stopped
    """
    # Check if we have valid readings
    if None in {cur_temp, avg_temp, cur_humidity, avg_humidity}:
        logger.debug("Missing data for draft detection")
        return FlagList()

    # Calculate changes in temperature and humidity
    temp_change = abs(cur_temp - avg_temp)
    humidity_change = abs(cur_humidity - avg_humidity)

    if temp_change > 3.5 and humidity_change > 12:
        logger.debug(
            "Draft detected - Temperature change: %.2f°C, Humidity change: %.2f%%",
            temp_change,
            humidity_change,
        )
        return FlagList(flags=["dr"])
    if draft_active:
        logger.debug("Draft has stopped")
        return FlagList(flags=["drs"])

    return FlagList()


def check_humidity(humidity: float, optimal_stats: dict[str, int], logger: logging.Logger) -> FlagList:
    """Check humidity levels.

    Args:
        humidity: Current humidity reading
        optimal_stats: Dictionary containing optimal humidity thresholds
        logger: Logger object for logging messages

    Returns:
        FlagList: Contains appropriate humidity flags
    """
    if humidity < optimal_stats["humidity_min"]:
        return FlagList(flags=["hl"])
    if humidity > optimal_stats["humidity_max"]:
        logger.debug("Humidity above maximum threshold: %f (threshold: %d)", humidity, optimal_stats["humidity_max"])
        return FlagList(flags=["hh"])
    logger.debug("Humidity is within optimal range: %f", humidity)
    return FlagList()


def update_average_soil_moisture(current_soil: float | None, previous_soil: float, logger: logging.Logger) -> bool:
    """Update the average soil moisture if the current reading is valid and significant.

    Args:
        current_soil: Current soil moisture reading
        previous_soil: Previous soil moisture reading
        logger: Logger object for logging messages

    Returns:
        bool: True if the average soil moisture should be updated, False otherwise
    """
    if current_soil and current_soil > 0:
        # get the soil moisture change percentage
        moisture_change_pct = abs(current_soil - previous_soil) / previous_soil * 100
        if moisture_change_pct < 30 or (moisture_change_pct > 20 and current_soil > previous_soil):
            logger.debug("Updating previous moisture: %.2f -> %.2f", previous_soil, current_soil)
            return True
    return False


def check_soil_moisture(
    moisture: float | None,
    previous_moisture: float,
    optimal_stats: dict[str, int],
    last_watered_time: datetime,
    logger: logging.Logger,
) -> FlagList:
    """Check soil moisture conditions with improved handling of sensor issues and watering detection.

    Args:
        moisture: Current soil moisture reading
        optimal_stats: Dictionary containing optimal moisture thresholds
        previous_moisture: Previous moisture reading for comparison (optional)
        last_watered_time: Timestamp of last detected watering event (optional)
        logger: Logger object for logging messages

    Returns:
        FlagList: Contains appropriate moisture flags
    """
    if not moisture or moisture == 0:
        logger.warning("Invalid soil moisture reading: %s", moisture)
        return FlagList()

    hours_since_watered = (get_time() - last_watered_time).total_seconds() / 3600

    # Detect significant moisture increase (possible watering event)
    if moisture > previous_moisture * 1.3 and hours_since_watered > 3:
        logger.info(
            "Watering detected: current=%.2f, previous=%.2f",
            moisture,
            previous_moisture,
        )
        return FlagList(["wat"])

    # Standard moisture threshold checks
    if moisture < optimal_stats["soil_moisture_min"]:
        logger.debug(
            "Low soil moisture: %.2f (threshold: %d)",
            moisture,
            optimal_stats["soil_moisture_min"],
        )
        return FlagList(["wl"])

    if moisture > optimal_stats["soil_moisture_max"]:
        logger.debug(
            "High soil moisture: %.2f (threshold: %d)",
            moisture,
            optimal_stats["soil_moisture_max"],
        )
        return FlagList(["wh"])

    return FlagList()


def check_light_levels(light: float) -> FlagList:
    """Check light level conditions.

    Args:
        light: Current light level reading
    Returns:
        FlagList: Contains appropriate light level flags
    """
    if get_time_of_day() in NIGHT_PERIODS:
        if light > 150:
            return FlagList(["nlh"])
    else:
        if light < 3:
            return FlagList(["ll"])
        if light >= 1000:
            return FlagList(["vhl"])
        if light >= 400:
            return FlagList(["lmh"])
    return FlagList()


def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa.

    Args:
        temperature: Temperature in Celsius
        relative_humidity: Relative humidity in percentage
    Returns:
        float: VPD in kPa
    """
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    return svp * (1 - relative_humidity / 100)


def check_compound_conditions(temp: float, humidity: float, soil_moisture: float, logger: logging.Logger) -> FlagList:
    """Check compound environmental conditions.

    Args:
        temp: Current temperature reading
        humidity: Current humidity reading
        soil_moisture: Current soil moisture reading
        logger: Logger object for logging messages

    Returns:
        FlagList: Contains appropriate compound condition flags
    """
    all_flags: FlagList = FlagList()

    logger.debug(
        "Checking compound conditions with temp: %f, humidity: %f, soil_moisture: %f",
        temp,
        humidity,
        soil_moisture,
    )
    if temp > 20 and humidity > 80:
        all_flags.add_flag("fr")
    vpd = calculate_vpd(temp, humidity)
    if vpd < 0.8:
        all_flags.add_flag("lvpd")
    elif vpd > 2:
        all_flags.add_flag("hvpd")

    if soil_moisture > 70 and humidity > 70:
        all_flags.add_flag("or")

    return all_flags


def get_conditions(
    flags: FlagList | list[str],
    *,
    simulation: bool,
    db: Database | None = None,
    plant_id: int | None = None,
) -> dict[str, float]:
    """Get the readings that hold during an event, from the same source as the sense_environment tool.

    Args:
        flags: The flags of the event. Only used in simulation.
        simulation: Whether the readings are derived from the flags instead of the database.
        db: Database connection, required when not in simulation.
        plant_id: Plant to read, required when not in simulation.

    Returns:
        dict[str, float]: temperature, humidity, soil_moisture and light_level, without missing readings.

    Raises:
        ValueError: If a live reading is asked for without a database or plant.
    """
    if simulation:
        data = generate_flag_based_sensor_data(flags.flags if isinstance(flags, FlagList) else flags)
        return {name: float(data[name]) for name in CONDITION_FORMATS}

    if db is None or plant_id is None:
        msg = "Live conditions need db and plant_id"
        raise ValueError(msg)

    readings = get_current_readings(db, plant_id)
    # The tool reports the average soil moisture when there is one
    average_soil = get_average_sensor_reading(db, "soil_moisture", plant_id)
    values = {
        "temperature": readings.get("temperature"),
        "humidity": readings.get("humidity"),
        "soil_moisture": readings.get("soil_moisture") if average_soil is None else average_soil,
        "light_level": readings.get("light"),
    }
    return {name: float(value) for name, value in values.items() if value is not None}


def add_readings(flags: list[str], messages: list[str], conditions: dict[str, float]) -> list[str]:
    """Add the measured values to the sentences they belong to.

    A value is given once, at the first flag about it. Flags that cannot be true together with the others get
    no value, because the simulated readings do not follow them, see combine_flags.

    Args:
        flags: The flags of the event.
        messages: One sentence per flag, in the same order.
        conditions: The readings, see get_conditions.

    Returns:
        list[str]: The sentences, with values where they are known.
    """
    _, kept = combine_flags(flags)
    # Later entries overwrite earlier ones, so reversed order leaves the first flag
    owners = {name: flag for flag in reversed(flags) if flag in kept for name in FLAG_CONDITIONS.get(flag, ())}
    sentences = []
    for flag, message in zip(flags, messages, strict=True):
        readings = [
            CONDITION_FORMATS[name].format(round(conditions[name], 1))
            for name in FLAG_CONDITIONS.get(flag, ())
            if owners.get(name) == flag and name in conditions
        ]
        sentences.append(f"{message.removesuffix('.')} ({', '.join(readings)})." if readings else message)
    return sentences


def process_flags(
    flags: FlagList,
    llm: ChatOpenAI,  # noqa: ARG001 - kept for callers; events are built without a model call
    logger: logging.Logger,
    emo_response: EmotionalResponseProtocol | None = None,  # noqa: ARG001 - mood must not colour the event
    *,
    conditions: dict[str, float] | None = None,
) -> BaseMessage:
    """Turn flags into the message the agent receives.

    A person's words are passed on unchanged. Everything else becomes neutral facts, so that any
    feeling comes from the emotional model and not from the wording.

    Args:
        flags: The flags generated from the environmental conditions.
        llm: Not used.
        logger: Logger object for logging messages.
        emo_response: Not used.
        conditions: Readings to add to the facts, see get_conditions.

    Returns:
        BaseMessage: HumanMessage for chat, SystemMessage for events.

    Raises:
        ValueError: If a flag has no text.
    """
    flag_mappings = {
        # Soil moisture
        "wl": "The soil is dry.",
        "wh": "The soil is very wet.",
        "wat": "Water was added to the soil.",
        # Light levels
        "ll": "The light level is low.",
        "lmh": "The light level is moderately high.",
        "vhl": "The light level is very high.",
        # Temperature
        "th": "The temperature is high.",
        "tl": "The temperature is low.",
        "tu": "The temperature has varied over the last hour.",
        # Humidity
        "hl": "The humidity is low.",
        "hh": "The humidity is high.",
        "hs": "The humidity rose quickly.",
        "hd": "The humidity dropped quickly.",
        # Movement sensor
        "mv": "Movement or touch was detected at the plant.",
        # Compound conditions
        "dr": "A draft was detected.",
        "drs": "The draft has stopped.",
        "fr": "The air is warm and humid.",
        "lvpd": "Water evaporates slowly from the leaves in this air.",
        "hvpd": "Water evaporates quickly from the leaves in this air.",
        "or": "The soil moisture and the humidity are both above 70%.",
        # Nothing happened
        "huh": "No notable change was detected.",
        # Sleep/Wake transitions
        "sleep": "The night rest period has begun.",
        "wake": "The night rest period has ended.",
        # Nighttime events
        "nwat": "Water was added to the soil during the night.",
        "nmv": "Movement or touch was detected at the plant during the night.",
        "nlh": "The light level is higher than usual for the night.",
    }

    if flags.has_flag("hi") and flags.message:
        return HumanMessage(content=flags.message)

    messages = flags.check_if_in_mapping(flag_mappings)
    sentences = add_readings(flags=flags.flags, messages=messages, conditions=conditions or {})
    content = " ".join([f"It is {get_time_of_day()}.", *sentences])
    logger.debug("Built event message: %s", content)
    return SystemMessage(content=content)
