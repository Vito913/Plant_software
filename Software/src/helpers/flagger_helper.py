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
    if get_time_of_day() in {"midnight", "pre-dawn", "late evening"}:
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
        "wl": "soil's getting a bit dry. Should probably get some water.",
        "wh": "soil's pretty soggy. Might need to ease up on watering.",
        "wat": "someone just watered me. Nice and refreshing.",
        # Light levels
        "ll": "it's pretty dark in here.",
        "lmh": "i can feel the light. Just what I need for a productive day.",
        "vhl": "ah, all this sunlight! Excellent for photosynthesis. Soaking it all up!",
        # Temperature
        "th": "getting a bit too warm for comfort here.",
        "tl": "it's chilly. Everything's slowing down.",
        "tu": "temperature's shifting a bit. Nothing major though.",
        # Humidity
        "hl": "air's feeling pretty dry.",
        "hh": "it feels so humid I can almost swim through the air.",
        "hs": "sudden humidity spike.",
        "hd": "humidity just dropped.",
        # Movement sensor
        "mv": "i am being moved or at least i sense someone directly interacting with me.",
        # Compound conditions
        "dr": "is that a draft? I can feel the air moving.",
        "drs": "the draft stopped. The air is still again.",
        "fr": "warm and damp... not ideal. This could lead to fungus issues.",
        "lvpd": "air's pretty saturated. Transpiration's going to be slow today.",
        "hvpd": "dry air's making me lose water faster.",
        "or": "there seems to be a conflict between soil moisture and air humidity levels.",
        # Nothing happened
        "huh": "nothing much happening. Just another quiet moment.",
        # Sleep/Wake transitions
        "sleep": "im feeling tired. Time to slow down for the night.",
        "wake": "i feel the morning light. Time to wake up from those strange plant dreams. i think i remember that i drempt about ... ",
        # Nighttime events
        "nwat": "water? At this hour? Unusual timing.",
        "nmv": "someone's moving around at night. Not the usual schedule.",
        "nlh": "why is it so bright? It should be dark now.",
    }
    messages = flags.check_if_in_mapping(flag_mappings)
    time_of_day = get_time_of_day()

    if flags.has_flag("hi"):
        message = flags.message
        if message:
            return HumanMessage(content=message)
    if flags.has_flag("wake"):
        dream_prompt = """Generate a brief, whimsical plant dream sequence that could have occurred during the night.
                Utilize recent interactions with the environment, to generate a dream sequence.
                Keep it under 3 sentences and make it feel like a hazy memory."""
        if emo_response:
            dream_prompt += f" you are plant is currently feeling: {emo_response.get_pad_text()}."
        prompt = SystemMessage(
            content=(dream_prompt),
        )
        dream_response = llm.invoke([prompt])
        wake_message = f"{flag_mappings['wake']}{dream_response.content}"
        return SystemMessage(content=wake_message)

    # Add emotional context if available
    emotional_context = ""
    context_info = ""
    if emo_response:
        try:
            pad_text = emo_response.get_pad_text()
            if pad_text:
                emotional_context = f"Currently feeling: {pad_text}."
                logger.debug("Added emotional context: %s", pad_text)
                context_info = f"Time of day: {time_of_day}. Currently feeling: {emotional_context}"

        except Exception:
            logger.exception("Failed to get emotional context")
    else:
        context_info = f"Time of day: {time_of_day}."

    # For single flag cases
    if flags.length() == 1:
        enhanced_message = f" It's currently {time_of_day} and {messages[0]}"
        return SystemMessage(content=enhanced_message)

    tool_message = SystemMessage(
        content=(
            f"Given these observations: '{messages}', combine them into a natural, concise message. "
            f"Context: {context_info} use this to dictate length, tone, and style."
            "This will be used as an input for the agent to understand what is happening in the environment."
            "The message should reflect the observations as if experienced directly, like an internal monologue."
        ),
    )

    return llm.invoke([tool_message])
