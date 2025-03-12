"""Environmental monitoring and flag processing module for plant monitoring system."""

import json
import logging
import math
import shutil
from datetime import datetime
from typing import Any

from langchain.schema.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.utils.logging_config import get_component_logger
from src.used_types import FlagList

from .time_helpers import get_time_of_day

logger = get_component_logger("monitor", "flag_help", level=logging.INFO)


def check_temperature(temp: float, optimal_stats: dict[str, int]) -> FlagList:
    """Check temperature conditions"""

    if temp < optimal_stats["min_temp"]:
        return FlagList(["tl"])
    if temp > optimal_stats["max_temp"]:
        return FlagList(["th"])
    else:
        logger.debug("Temperature is within optimal range")
        return FlagList()


def check_humidity_shock(avr_humidity: float, cur_humidity: float) -> FlagList:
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
    cur_temp: float,
    avg_temp: float,
    cur_humidity: float,
    avg_humidity: float,
) -> FlagList:
    """
    Check for draft conditions based on temperature and humidity changes.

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
        return FlagList(["dr"])

    logger.debug(
        "No draft detected - Temperature change: %.2f°C, Humidity change: %.2f%%",
        temp_change,
        humidity_change,
    )
    return FlagList()


def check_humidity(humidity: float, optimal_stats: dict[str, int]) -> FlagList:
    """Check humidity levels"""

    if humidity < optimal_stats["humidity_min"]:
        return FlagList(flags=["hl"])
    if humidity > optimal_stats["humidity_max"]:
        return FlagList(flags=["hh"])
    return FlagList()


def check_soil_moisture(
    moisture: float,
    optimal_stats: dict[str, int],
) -> FlagList:
    """Check soil moisture conditions"""

    if moisture < optimal_stats["soil_moisture_min"]:
        return FlagList(flags=["wl"])
    if moisture > optimal_stats["soil_moisture_max"]:
        return FlagList(flags=["wh"])
    else:
        logger.debug("Soil moisture is within optimal range")

    return FlagList()


def check_light_levels(light: float) -> FlagList:
    """Check light level conditions"""

    if get_time_of_day() == "night":
        if light > 200:
            return FlagList(["nlh"])
    else:
        if light < 3:
            return FlagList(["ll"])
        if light >= 200:
            return FlagList(["lmh"])
        if light > 500:
            return FlagList(["vhl"])
    return FlagList()


def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa"""
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    vpd = svp * (1 - relative_humidity / 100)
    return vpd


def check_compound_conditions(temp: float, humidity: float, soil_moisture: float) -> FlagList:
    """Check compound environmental conditions"""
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


def process_flags(flags: FlagList, llm: ChatOpenAI) -> BaseMessage:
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
        "nlh": "Nighttime conditions with anomalously bright illumination detected.",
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
        # Misc
        "huh": "Nothing happened in the last 30 minutes.",
    }

    messages = []
    for flag in flags.flags:
        if flag not in flag_mappings:
            raise ValueError(f"Flag not found: {flag}")
        messages.append(flag_mappings[flag])

    if len(flags.flags) == 1:
        if "hi" in flags.flags:
            if flags.message:
                return HumanMessage(content=flags.message)
            raise ValueError("No message found for 'hi' flag")
        return SystemMessage(content=messages[0])

    tool_message = SystemMessage(
        content=(
            f"Given these observations: '{messages}', combine them into a natural, concise message."
            " This will be used as an input to an agent to see what it needs to do next."
        )
    )
    response = llm.invoke([tool_message])

    return SystemMessage(content=response.content)


def save_flags_to_file(flags: FlagList, filename: str = "./json/flags.json") -> None:
    """Save flags to a JSON file with timestamp.

    Args:
        flags (FlagList): The flags to be saved.
        filename (str, optional): The path where the flags should be saved. Defaults to "json/flags.json".
    """
    new_data = {
        "flags": flags.flags,
        "flag_time": datetime.now().isoformat(),
    }

    try:
        # Read the file first
        with open(filename, encoding="utf-8") as f:
            existing_data = json.load(f)
            if not isinstance(existing_data, list):
                existing_data = [existing_data]

        # Then write back the updated data
        existing_data.append(new_data)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2)

    except FileNotFoundError:
        logger.error("Flags file not found at path: %s", filename)
        # Create the file with initial empty list
        with open(filename, "w", encoding="utf-8") as f:
            json.dump([new_data], f, indent=2)
        logger.info("Created new flags file at: %s", filename)
        return
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON format in %s: %s", filename, str(e))
        # Backup the corrupted file and create a new one
        backup_file = f"{filename}.bak"
        shutil.copy2(filename, backup_file)
        logger.info("Backed up corrupted file to %s", backup_file)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump([new_data], f, indent=2)
        logger.info("Created new flags file with current data at: %s", filename)
        return


def save_data_to_file(data: dict[str, Any], filename: str = "./json/data.json") -> None:
    """Saves data from the run of Agent to a JSON file"""
    try:
        # Read the file first
        with open(filename, encoding="utf-8") as f:
            existing_data = json.load(f)

        # Then write back the updated data
        existing_data.append(data)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2)

            existing_data.append(data)
            json.dump(existing_data, f, indent=2)

    except FileNotFoundError:
        logger.error("Data file not found at path: %s", filename)
        # Create the file with initial empty list
        with open(filename, "w", encoding="utf-8") as f:
            json.dump([data], f, indent=2)
        logger.info("Created new data file at: %s", filename)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON format in %s: %s", filename, str(e))
        # Backup the corrupted file and create a new one
        backup_file = f"{filename}.bak"
        shutil.copy2(filename, backup_file)
        logger.info("Backed up corrupted file to %s", backup_file)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump([data], f, indent=2)
        logger.info("Created new data file with current data at: %s", filename)
