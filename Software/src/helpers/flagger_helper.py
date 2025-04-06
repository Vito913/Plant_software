"""Environmental monitoring and flag processing module for plant monitoring system."""

from datetime import datetime
import logging
import math

from langchain.schema.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.helpers.time_helpers import get_time
from src.used_types import EmotionalResponseProtocol, FlagList

from .time_helpers import get_time_of_day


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


def check_humidity_shock(avr_humidity: float, cur_humidity: float, logger: logging.Logger) -> FlagList:
    """Check for sudden humidity changes.

    Args:
        avr_humidity: Average humidity reading
        cur_humidity: Current humidity reading
        logger: Logger object for logging messages

    Returns:
        FlagList: Contains 'hs' flag if humidity shock is detected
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
    if moisture > previous_moisture * 1.3 and hours_since_watered > 4:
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
        return FlagList(flags=["wl"])

    if moisture > optimal_stats["soil_moisture_max"]:
        logger.debug(
            "High soil moisture: %.2f (threshold: %d)",
            moisture,
            optimal_stats["soil_moisture_max"],
        )
        return FlagList(flags=["wh"])

    return FlagList()


def check_light_levels(light: float) -> FlagList:
    """Check light level conditions.

    Args:
        light: Current light level reading
    Returns:
        FlagList: Contains appropriate light level flags
    """
    if get_time_of_day() == "night":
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


def process_flags(
    flags: FlagList,
    llm: ChatOpenAI,
    logger: logging.Logger,
    emo_response: EmotionalResponseProtocol | None = None,
) -> BaseMessage:
    """Process environmental flags into natural language responses.

    Args:
        flags (FlagList): The flags generated from the environmental conditions.
        llm (ChatOpenAI): The language model to generate responses.
        logger (logging.Logger): Logger object for logging messages.
        emo_response (EmotionalResponseProtocol): Emotional response from the plant.

    Returns:
        BaseMessage: The generated message based on the flags.
    """
    flag_mappings = {
        # Soil moisture
        "wl": "my roots are feeling quite dry, the soil moisture is low and i need watering soon...",
        "wh": "there's excess water around my roots, possibly too much moisture in the soil which might affect me.",
        "wat": "fresh water is soaking into my roots now, the soil moisture has increased noticeably.",
        # Light levels
        "ll": "light levels around me are very low, making it difficult to photosynthesize efficiently.",
        "lh": "the brightness level is just right for me, allowing good photosynthesis.",
        "vhl": "the light is extremely intense right now, potentially too bright for optimal functioning.",
        # Temperature
        "th": "the temperature around me is higher than optimal, making conditions somewhat challenging.",
        "tl": "i'm experiencing temperatures below my optimal range, which slows my processes.",
        "tu": "i sense the temperature changing too quickly, creating unstable conditions.",
        # Humidity
        "hl": "the air around my leaves feels quite dry, lower humidity than i prefer.",
        "hh": "humidity levels are unusually high around me, making the air feel heavy.",
        "hs": "the air has suddenly become more humid, a noticeable shift in moisture levels.",
        "hd": "the air is quickly becoming drier around me, a significant drop in humidity.",
        # Movement sensor
        "mv": "i sense movement nearby, my position seems to be changing.",
        # Compound conditions
        "dr": "a current of air is brushing against my leaves, creating a draft effect.",
        "drs": "the draft has stopped, the air around me is now still.",
        "lmh": "the light is moderately bright now, good conditions for energy production.",
        "fr": "warm and damp conditions are present, potentially favorable for fungal growth.",
        "lvpd": "the vapor pressure deficit is low, which might slow transpiration from my leaves.",
        "hvpd": "water loss through my leaves might be accelerated due to high vapor pressure deficit.",
        "or": "there seems to be a conflict between soil moisture and air humidity levels.",
        # Nothing happened
        "huh": "no significant changes have occurred recently in my environment.",
        # Sleep/Wake transitions
        "sleep": "light levels are decreasing now, signaling time to reduce photosynthetic activity.",
        "wake": "light is returning and i'm beginning to increase my metabolic processes. during the night i dreamt about..",
        # Nighttime events
        "nwat": "unusual to receive water during dark hours, though the moisture is being absorbed.",
        "nmv": "movement detected during darkness when metabolic processes are normally slowed.",
        "nlh": "light levels are too high for nighttime, potentially disrupting circadian rhythms.",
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

    # Special handling for wake transition with dream generation
    if flags.has_flag("wake"):
        dream_prompt = SystemMessage(
            content=(
                "Generate a brief, whimsical plant dream sequence that could have occurred during the night. "
                "Utilize recent interactions with the environment, to generate a dream sequence."
                "Keep it under 3 sentences and make it feel like a hazy memory."
            ),
        )
        dream_response = llm.invoke([dream_prompt])
        wake_message = f"{flag_mappings['wake']} {dream_response.content}"
        return SystemMessage(content=wake_message)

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
