"""Environmental monitoring and flag processing module for plant monitoring system."""

import logging
import math
from datetime import datetime

from langchain.schema.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.helpers.time_helpers import get_time
from src.used_types import EmotionalResponseProtocol, FlagList
from src.utils.logging_config import get_component_logger

from .time_helpers import get_time_of_day

logger = get_component_logger("monitor", "flag_help", level=logging.INFO)


def check_temperature(temp: float, optimal_stats: dict[str, int]) -> FlagList:
    """Check temperature conditions."""
    if temp < optimal_stats["min_temp"]:
        return FlagList(["tl"])
    if temp > optimal_stats["max_temp"]:
        return FlagList(["th"])
    logger.debug("Temperature is within optimal range")
    return FlagList()


def check_humidity_shock(avr_humidity: float, cur_humidity: float) -> FlagList:
    """Check for sudden humidity changes."""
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
            "Humidity shock detected: delta=%f, current=%f, average=%f",
            delta,
            cur_humidity,
            avr_humidity,
        )
        return flags

    logger.debug(
        "No humidity shock detected: delta=%f, current=%f, average=%f",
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
) -> FlagList:
    """Check for draft conditions based on temperature and humidity changes.

    Args:
        cur_temp: Current temperature reading
        avg_temp: Average temperature reading
        cur_humidity: Current humidity reading
        avg_humidity: Average humidity reading

    Returns:
        FlagList: Contains 'dr' flag if draft conditions are detected
    """
    # Calculate changes in temperature and humidity
    temp_change = abs(cur_temp - avg_temp)
    humidity_change = abs(cur_humidity - avg_humidity)

    # Check if changes exceed draft thresholds
    if temp_change > 2 and humidity_change > 5:
        logger.debug(
            "Draft detected - Temperature change: %.2f°C, Humidity change: %.2f%%",
            temp_change,
            humidity_change,
        )
        return FlagList(flags=["dr"])

    logger.debug(
        "No draft detected - Temperature change: %.2f°C, Humidity change: %.2f%%",
        temp_change,
        humidity_change,
    )
    return FlagList()


def check_humidity(humidity: float, optimal_stats: dict[str, int]) -> FlagList:
    """Check humidity levels."""
    if humidity < optimal_stats["humidity_min"]:
        return FlagList(flags=["hl"])
    if humidity > optimal_stats["humidity_max"]:
        return FlagList(flags=["hh"])
    return FlagList()


def check_soil_moisture(
    moisture: float | None,
    previous_moisture: float,
    optimal_stats: dict[str, int],
    last_watered_time: datetime,
) -> FlagList:
    """Check soil moisture conditions with improved handling of sensor issues and watering detection.

    Args:
        moisture: Current soil moisture reading
        optimal_stats: Dictionary containing optimal moisture thresholds
        previous_moisture: Previous moisture reading for comparison (optional)
        last_watered_time: Timestamp of last detected watering event (optional)

    Returns:
        FlagList: Contains appropriate moisture flags
    """
    flags = FlagList()

    if not moisture or moisture == 0:
        logger.warning("Invalid soil moisture reading: %s", moisture)
        return flags

    hours_since_watered = (get_time() - last_watered_time).total_seconds() / 3600

    # Detect significant moisture increase (possible watering event)
    if moisture > previous_moisture * 1.3 and hours_since_watered > 3:
        logger.info(
            "Watering detected: current=%.2f, previous=%.2f",
            moisture,
            previous_moisture,
        )
        return FlagList(flags=["wat"])

    # Standard moisture threshold checks
    if moisture < optimal_stats["soil_moisture_min"]:
        logger.debug(
            "Low soil moisture: %.2f (threshold: %d)",
            moisture,
            optimal_stats["soil_moisture_min"],
        )
        flags.add_flag("wl")

    elif moisture > optimal_stats["soil_moisture_max"]:
        logger.debug(
            "High soil moisture: %.2f (threshold: %d)",
            moisture,
            optimal_stats["soil_moisture_max"],
        )
        flags.add_flag("wh")
    return flags


def check_light_levels(light: float) -> FlagList:
    """Check light level conditions."""
    if get_time_of_day() == "night":
        if light > 100:
            return FlagList(["nlh"])
    else:
        if light < 3:
            return FlagList(["ll"])
        if light > 400:
            return FlagList(["vhl"])
        if light >= 150:
            return FlagList(["lmh"])
    return FlagList()


def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa."""
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    return svp * (1 - relative_humidity / 100)


def check_compound_conditions(temp: float, humidity: float, soil_moisture: float) -> FlagList:
    """Check compound environmental conditions."""
    all_flags: FlagList = FlagList()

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


def process_flags(
    flags: FlagList,
    llm: ChatOpenAI,
    emo_response: EmotionalResponseProtocol | None = None,
) -> BaseMessage:
    """Process environmental flags into natural language responses."""
    flag_mappings = {
        # Soil moisture
        "wl": "Soil moisture is low.",
        "wh": "Soil moisture is high.",
        "wat": "You have been watered.",
        # Light levels
        "ll": "Low light observed.",
        "lh": "Its bright in here.",
        "vhl": "High levels of ambient light detected.",
        # Temperature
        "th": "The environment is uncomfortably warm.",
        "tl": "The environment is uncomfortably cold.",
        "tu": "Ambient temperature fluctuations observed.",
        # Humidity
        "hl": "Low atmospheric humidity in the environment.",
        "hh": "High atmospheric humidity in the environment.",
        "hs": "Sudden humidity spike in the environment. Moisture levels are elevated.",
        "hd": "Noticeable drop in humidity; moisture levels are reduced in the environment.",
        # Movement sensor
        "mv": "Someone is moving the pot",
        # Compound conditions
        "dr": "You feel a draft in the room.",
        "lmh": "Moderately high light intensity in the environment.",
        "fr": "Environmental conditions indicate an increased risk for fungal growth.",
        "lvpd": "Low vapor pressure deficit observed; transpiration may be reduced.",
        "hvpd": "High vapor pressure deficit registered; accelerated water loss may occur.",
        "or": "The environment is too humid and soil moisture is low.",
        # Nothing happened
        "huh": "Nothing happened in the last 30 minutes. Look back at what happened and reflect on what has happened.",
        # Sleep/Wake transitions
        "sleep": "The light is fading. It's time to rest now. Your consciousness slowly drifts into plant dreams.",
        "wake": "Light is returning. You're gradually waking up. What strange dreams did you have during the night?",
        # Nighttime events
        "nwat": "Someone is watering you during your sleep cycle. The cool moisture seeps into your roots.",
        "nmv": "You're being moved or disturbed while you're trying to rest.",
        "nlh": "Its night and the light is very bright waking you up.",
    }

    if flags.has_flag("hi"):
        message = flags.message
        if message:
            return HumanMessage(content=message)

    messages = flags.check_if_in_mapping(flag_mappings)
    time_of_day = get_time_of_day()

    # Add emotional context if available
    emotional_context = ""

    if emo_response:
        try:
            pad_text = emo_response.get_pad_text()
            if pad_text:
                emotional_context = f"Currently feeling: {pad_text}."
                logger.debug("Added emotional context: %s", pad_text)
        except Exception:
            logger.exception("Failed to get emotional context")

    # For single flag cases
    if flags.length() == 1:
        enhanced_message = f" It's currently {time_of_day} and {messages[0]}"
        return SystemMessage(content=enhanced_message)

    # For multiple flags, create context-aware prompt for LLM
    context_info = f"Time of day: {time_of_day}. Currently feeling:{emotional_context}"

    tool_message = SystemMessage(
        content=(
            f"Given these observations: '{messages}', combine them into a natural, concise message. "
            f"Context: {context_info} use this to dictate length, tone, and style."
            "This will be used as an input for the agent to understand what is happening in the environment."
            "The message should reflect the observations as if experienced directly, like an internal monologue."
        ),
    )

    return llm.invoke([tool_message])
