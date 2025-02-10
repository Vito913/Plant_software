"""Environmental monitoring and flag processing module for plant monitoring system.
This module provides functionality for monitoring various environmental conditions of plants
and generating appropriate flags and messages based on sensor readings. It includes checks for:
- Temperature conditions
- Humidity levels
- Soil moisture
- Light levels and quality
- Movement and shock events
- Compound environmental conditions
- Vapor pressure deficit (VPD)
"""

import logging
import math
from datetime import datetime
from typing import Any
import json

from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage
from langchain_openai import ChatOpenAI

from used_types import FlagList
from helpers import get_time_of_day

logger = logging.getLogger(__name__)

# Type alias for recent flags
RecentFlags = list[tuple[FlagList, datetime]]
MessagesProcessed = list[tuple[str, str]]


# Global variable to cache flag mappings loaded from JSON file
_FLAG_MAPPINGS: dict[str, dict[str, str]] | None = None

def load_flag_mappings() -> dict[str, dict[str, str]]:
    """
    Load flag mappings from a JSON file.

    Returns:
        dict[str, dict[str, str]]: A dictionary where keys are flag identifiers and values contain 'message' and 'priority'.
    """
    global _FLAG_MAPPINGS
    if _FLAG_MAPPINGS is None:
        with open("./json/flag_mappings.json", "r", encoding="utf-8") as f:
            _FLAG_MAPPINGS = json.load(f)
    assert _FLAG_MAPPINGS is not None, "Flag mappings failed to load"
    return _FLAG_MAPPINGS

try:
    load_flag_mappings()
except Exception as e:    
    logger.error("Failed to load flag mappings: %s", e)
    raise

def check_temperature(
    temp: float | None, optimal_stats: dict[str, int]
) -> FlagList:
    """Check temperature conditions"""
    if not temp:
        logger.warning("Temperature reading is missing")
        return FlagList()

    if temp < optimal_stats["min_temp"]:
        return FlagList(["tl"])
    elif temp > optimal_stats["max_temp"]:
        return FlagList(["th"])
    else:
        logger.debug("Temperature is within optimal range")
        return FlagList()
    

def check_color_temperature(reading: dict[str, Any]) -> FlagList:
    """Analyze color temperature of light

    Input reading format from get_light_quality_readings:
    {
        'sensor_type': 'color_temperature',
        'value': float,
        'timestamp': datetime
    }
    """
    if not reading:
        logger.warning("No reading found")
        return FlagList()
    
    color_temp = reading["value"]
    if color_temp < 2700: # change to have value from config
        return FlagList(["ct_low"])
    elif color_temp > 6500:
        return FlagList(["ct_high"])
    else:
        logger.debug("Color temperature is within optimal range")
        return FlagList()



def check_rgb_balance(readings: list[dict[str, Any]]) -> FlagList:
    """Analyze RGB light balance
    Args:
        readings: List of dictionaries containing light sensor readings with format:
            [
                {
                    'sensor_type': str ('light_red'|'light_green'|'light_blue'|'light_clear'),
                    'value': float,
                    'timestamp': datetime
                },
                ...
            ]
    """
    all_flags = FlagList()
    valid_sensors = {"light_red", "light_green", "light_blue", "light_clear"}

    # Initialize light values
    red = 0.0
    green = 0.0
    blue = 0.0
    clear = 0.0

    # Process all readings
    for reading in readings:
        if reading["sensor_type"] not in valid_sensors:
            continue
        sensor_type = reading["sensor_type"]

        value = reading["value"]

        # Update values based on sensor type
        if sensor_type == "light_red":
            red = value
        elif sensor_type == "light_green":
            green = value
        elif sensor_type == "light_blue":
            blue = value
        elif sensor_type == "light_clear":
            clear = value

    # Calculate ratios
    total = red + green + blue
    if total > 0:
        red_ratio = red / total
        blue_ratio = blue / total
        green_ratio = green / total

        # Check light balance
        if red_ratio > 0.5:
            all_flags.add_flag("red_heavy")
        elif blue_ratio > 0.5:
            all_flags.add_flag("blue_heavy")
        elif green_ratio > 0.5:
            all_flags.add_flag("green_heavy")

    if clear > 0:
        rgb_clear_ratio = (red + green + blue) / clear
        if rgb_clear_ratio < 0.2:
            all_flags.add_flag("poor_light_qual")


    if all_flags.flags:
        logger.debug("found RGB balance flags: %s", all_flags.flags)

    else:
        logger.debug("No RGB balance flags found")
    return all_flags

# def check_light_quality(db: Database, plant_id: int =1) -> FlagList:
#     """Check light quality conditions"""
#     all_flags: FlagList = FlagList()
#     readings = get_light_quality_readings(db, plant_id)

#     # Check color temperature
#     for reading in readings:
#         if color_temp_flag := check_color_temperature(reading):
#             all_flags.merge(color_temp_flag)

#     # Check RGB balance
#     if rgb_flags := check_rgb_balance(readings):
#         all_flags.merge(rgb_flags)

#     return all_flags


def check_compound_conditions(temp: float | None , humidity: float | None,  soil_moisture: float | None) -> FlagList:
    """Check compound environmental conditions"""
    all_flags: FlagList = FlagList()
    
    if not humidity:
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

    if soil_moisture:
        if soil_moisture > 80 and humidity > 80:
            all_flags.add_flag("overwatering_risk")

    if not all_flags.flags:
        logger.debug("No compound flags found")
    
    return all_flags



def check_humidity_shock(avr_humidity: float | None,cur_humidity:float | None) -> FlagList:
    """Check for sudden humidity changes"""
    
    flags: FlagList = FlagList()

    
    if not cur_humidity:
        logger.warning("No current humidity reading found ")
        return flags
    if not avr_humidity:
        logger.warning("No previous humidity reading found")
        return flags
    
    delta = abs(cur_humidity - avr_humidity)
    if delta > 15:  # Significant change threshold
        flag_type = "hs" if cur_humidity > avr_humidity else "hd"
        flags.add_flag(flag_type)
        return flags
    logger.debug("No humidity shock detected for plant")
    return flags

def check_draft(cur_temp: float | None,avg_temp: float | None,cur_humidity: float | None,avg_humidity: float | None) -> FlagList:
    flags: FlagList = FlagList()

    if not cur_temp or not avg_temp:
        logger.warning("Temperature readings missing for plant")
        return flags
    if cur_humidity is None or avg_humidity is None:
        logger.warning("Humidity readings missing for plant")
        return flags

    temp_delta = abs(cur_temp - avg_temp)
    humidity_delta = abs(cur_humidity - avg_humidity)

    # Check for both temperature and humidity changes
    if temp_delta > 2 and humidity_delta > 5:  # Significant change thresholds
        logger.debug(
            "Draft detected - Temp delta: %f, Humidity delta: %f",
            temp_delta,
            humidity_delta,
        )
        flags.add_flag("dr")
        return flags
    else:
        logger.debug("No draft detected")
        return flags



def check_humidity(
    humidity: float | None, optimal_stats: dict[str, int]
) -> FlagList:
    """Check humidity levels"""
    logger.debug("Checking humidity levels")

    if not humidity:
        logger.warning("Humidity reading is missing")
        return FlagList()
    if humidity < optimal_stats["humidity_min"]:
        logger.debug("Humidity is below optimal range")
        return FlagList(["hl"])
    elif humidity > optimal_stats["humidity_max"]:
        logger.debug("Humidity is above optimal range")
        return FlagList(["hh"])
    else:
        logger.debug("Humidity is within optimal range")
        return FlagList()    


def check_soil_moisture(
    moisture: float | None,
    recent_flags: RecentFlags,
    watered_time: datetime,
    optimal_stats: dict[str, int],
) -> FlagList:
    """Check soil moisture conditions"""
    logger.debug("moisture %s", moisture)
    logger.debug("watered_time %s", watered_time)
    flags: FlagList= FlagList()
    
    if not moisture:
        logger.warning("Soil moisture reading is missing")
        return flags
    
    has_been_watered = (datetime.now() - watered_time).seconds < 3600

    if moisture < optimal_stats["soil_moisture_min"]:
        flags.add_flag("wl")
    elif moisture > optimal_stats["soil_moisture_max"]:
        if has_been_watered:
            flags.add_flag("wh")
        else:
            if any(flag == "wl" for flag, _ in recent_flags):
                flags.add_flag("wat")

    return flags

    

def check_light_levels(light: float | None) -> FlagList:
    """Check light level conditions"""
    logger.debug("Checking light levels")
    if not light:
        logger.warning("Light reading is missing")
        return FlagList()

    if get_time_of_day() == "night":
        if light > 500:
            return FlagList(["nlh"])
    else:
        if light < 5:
            return FlagList(["ll"])
        elif light < 50:
            return FlagList(["lml"])
        elif light < 200:
            return FlagList(["lmh"])
        elif light > 500:
            return FlagList(["vhl"])
    return FlagList()   


def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa"""
    # SVP = 0.61078 * exp(17.27 * T / (T + 237.3))
    # VPD = SVP * (1 - RH/100)
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    vpd = svp * (1 - relative_humidity / 100)
    return vpd


def get_messages_from_flags(flag_list: FlagList) -> MessagesProcessed:
    """Convert flag list to messages with priorities."""
    messages = []
    for flag in flag_list.get_list():
        if flag not in load_flag_mappings():
            raise ValueError(f"Flag not found: {flag}") 

        messages.append(
            (load_flag_mappings()[flag]["message"], load_flag_mappings()[flag]["priority"])
        )
    return messages


def process_flags(flags: FlagList, llm: ChatOpenAI) -> tuple[str, str]:
    """Process environmental flags into natural language responses."""
    
    messages = get_messages_from_flags(flags)

    if flags.length == 1:
        if "hi" in flags.get_list():
            if flags.message:
                return flags.message, "human"
            else:
                raise ValueError("No message found for 'hi' flag")
        else:
            full_message = f"It's currently {get_time_of_day()} and " + messages[0][0] 
            return full_message, "system" 

    else:
        # Sort by priority
        priority_order = {"immediate": 0, "normal": 1, "monitoring": 2}
        messages.sort(key=lambda x: priority_order.get(x[1], 3))

        # Prepare messages for LLM
        message_texts = [msg for msg, _ in messages if msg]

        # Build prompt template
        tool_prompt = PromptTemplate.from_template(
            "Given these observations: '{flag_messages}', combine them into a natural, "
            "concise message. Focus on immediate concerns first."
        )

        tool_string = tool_prompt.format(flag_messages=" ".join(message_texts))
        tool_message = SystemMessage(
            content=f"It's currently {get_time_of_day()} and " + tool_string
        )
        logger.debug("Flag messages:  %s", " ".join(message_texts))
        response = llm.invoke([tool_message])

        if not isinstance(response.content, str):
            raise ValueError(f"Invalid LLM response: {response}")

        return response.content, "system"

def save_flags_to_file(flags: FlagList, filename: str = "flags.json") -> None:
    # Convert data to serializable format
    data = {
        "flags": flags.flags,
        "message": flags.message,
        "flag_time": datetime.now().isoformat(),
    }
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_flags_from_file(filename: str = "flags.json") -> RecentFlags:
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

