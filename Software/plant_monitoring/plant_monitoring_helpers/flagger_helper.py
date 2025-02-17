"""Environmental monitoring and flag processing module for plant monitoring system."""

import logging
import math
from datetime import datetime
import json

from langchain.schema.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from helpers.logging_config import get_component_logger
from helpers.time_helpers import get_time
from used_types import FlagList
from helpers import get_time_of_day

logger =get_component_logger("monitor", "flag_help", level=logging.INFO)

# Load flag mappings once at module level
with open("./json/flag_mappings.json", "r", encoding="utf-8") as f:
    flag_mappings: dict[str, dict[str, str]] = json.load(f)


def check_temperature(temp: float | None, optimal_stats: dict[str, int]) -> FlagList:
    """Check temperature conditions"""
    if temp is None:
        logger.warning("Temperature reading is missing")
        return FlagList()

    if temp < optimal_stats["min_temp"]:
        return FlagList(["tl"])
    elif temp > optimal_stats["max_temp"]:
        return FlagList(["th"])
    else:
        logger.debug("Temperature is within optimal range")
        return FlagList()


def check_watered(current_moisture: float, average_moisture: float) -> FlagList:
    """Check if plant has been watered recently"""
    if (current_moisture - average_moisture) > 15:
        return FlagList(["wat"])
    return FlagList()


def check_humidity_shock(
    avr_humidity: float | None, cur_humidity: float | None
) -> FlagList:
    """Check for sudden humidity changes"""
    flags: FlagList = FlagList()

    if cur_humidity in (None, 0) or avr_humidity in (None, 0):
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
    cur_temp: float | None,
    avg_temp: float | None,
    cur_humidity: float | None,
    avg_humidity: float | None,
) -> FlagList:
    """Check for draft conditions based on temperature and humidity changes"""
    flags: FlagList = FlagList()

    if not cur_temp or cur_humidity in (None, 0):
        logger.warning(
            "Invalid or missing current readings: temp=%s, humidity=%s",
            cur_temp,
            cur_humidity,
        )
        return flags

    effective_avg_temp = (
        avg_temp if avg_temp is not None and avg_temp != 0 else cur_temp
    )
    effective_avg_humidity = (
        avg_humidity if avg_humidity is not None and avg_humidity != 0 else cur_humidity
    )

    temp_delta = abs(cur_temp - effective_avg_temp)
    humidity_delta = abs(cur_humidity - effective_avg_humidity)

    if temp_delta > 2 and humidity_delta > 5:
        logger.debug(
            "Draft detected - Temp delta: %f, Humidity delta: %f",
            temp_delta,
            humidity_delta,
        )
        flags.add_flag("dr")
    return flags


def check_humidity(humidity: float | None, optimal_stats: dict[str, int]) -> FlagList:
    """Check humidity levels"""
    if humidity is None:
        logger.warning("Humidity reading is missing")
        return FlagList()

    if humidity < optimal_stats["humidity_min"]:
        return FlagList(["hl"])
    elif humidity > optimal_stats["humidity_max"]:
        return FlagList(["hh"])
    return FlagList()


def check_soil_moisture(
    moisture: float | None,
    recent_flags: list[tuple[FlagList, datetime]],
    watered_time: datetime,
    optimal_stats: dict[str, int],
) -> FlagList:
    """Check soil moisture conditions"""
    flags: FlagList = FlagList()
    if moisture is None:
        logger.warning("Soil moisture reading is missing")
        return flags

    has_been_watered = (get_time() - watered_time).seconds < 3600

    if moisture < optimal_stats["soil_moisture_min"]:
        flags.add_flag("wl")
    elif moisture > optimal_stats["soil_moisture_max"]:
        if has_been_watered:
            flags.add_flag("wh")
        else:
            if any(isinstance(f, tuple) and f[0] == "wl" for f in recent_flags):
                flags.add_flag("wat")

    return flags


def check_light_levels(light: float | None) -> FlagList:
    """Check light level conditions"""
    if light is None:
        logger.warning("Light reading is missing")
        return FlagList()

    if get_time_of_day() == "night":
        if light > 200:
            return FlagList(["nlh"])
    else:
        if light < 3:
            return FlagList(["ll"])
        elif light >= 200:
            return FlagList(["lmh"])
        elif light > 500:
            return FlagList(["vhl"])
    return FlagList()


def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa"""
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    vpd = svp * (1 - relative_humidity / 100)
    return vpd


def check_compound_conditions(
    temp: float | None, humidity: float | None, soil_moisture: float | None
) -> FlagList:
    """Check compound environmental conditions"""
    all_flags: FlagList = FlagList()

    if humidity is None:
        logger.warning("Humidity reading is missing")
        return all_flags

    if temp:
        if temp > 20 and humidity > 80:
            all_flags.add_flag("fungal_risk")
        vpd = calculate_vpd(temp, humidity)
        if vpd < 0.8:
            all_flags.add_flag("low_vpd")
        elif vpd > 1.5:
            all_flags.add_flag("high_vpd")

    if soil_moisture and soil_moisture > 80 and humidity > 80:
        all_flags.add_flag("overwatering_risk")

    return all_flags


def process_flags(flags: FlagList, llm: ChatOpenAI) -> BaseMessage:
    """Process environmental flags into natural language responses."""
    messages = []
    for flag in flags.get_list():
        if flag not in flag_mappings:
            raise ValueError(f"Flag not found: {flag}")
        messages.append(
            (flag_mappings[flag]["message"], flag_mappings[flag]["priority"])
        )

    if flags.length == 1:
        if "hi" in flags.get_list():
            if flags.message:
                return HumanMessage(content=flags.message)
            raise ValueError("No message found for 'hi' flag")
        return SystemMessage(content=messages[0][0])

    priority_order = {"immediate": 0, "normal": 1, "monitoring": 2}
    messages.sort(key=lambda x: priority_order.get(x[1], 3))

    message_texts = [
        f"{msg} (severity: {priority})" for msg, priority in messages if msg
    ]
    tool_message = SystemMessage(
        content=(
            f"Given these observations: '{message_texts}', combine them into a natural, "
            "concise message. This will be used as an input to an agent to see what it needs to do next."
        )
    )

    return llm.invoke([tool_message])


def save_flags_to_file(flags: FlagList, filename: str = "json/flags.json") -> None:
    """Save flags to a JSON file with timestamp"""
    new_data = {
        "flags": flags.flags,
        "flag_time": datetime.now().isoformat(),
    }

    try:
        with open(filename, "r", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)
                if not isinstance(existing_data, list):
                    existing_data = [existing_data]
            except json.JSONDecodeError:
                existing_data = []
    except FileNotFoundError:
        existing_data = []

    existing_data.append(new_data)

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=2)


def load_flags_from_file(
    filename: str = "json/flags.json",
) -> list[tuple[FlagList, datetime]]:
    """Load flags from a JSON file"""
    with open(filename, "r", encoding="utf-8") as f:
        agent_inputs = []
        data = json.load(f)
        for row in data:
            list_flags = FlagList()
            list_flags.flags = row.get("flags")
            list_flags.message = row.get("message")
            flag_time = row.get("flag_time")
            agent_inputs.append((list_flags, flag_time))
    return agent_inputs
