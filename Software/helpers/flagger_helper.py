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


from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage
from langchain_openai import ChatOpenAI

from database import Database
from plant_monitoring.flags_types import Flags
from .database_helper import (
    get_current_readings,
    get_latest_sensor_reading,
    get_light_quality_readings,
    get_average_sensor_reading,
)
from .time_helpers import get_time_of_day

logger = logging.getLogger(__name__)


flag_mappings: dict[str, dict[str, str]] = {
    "wl": {
        "message": "I'm feeling thirsty; it would be a good idea to get some water in my soil.",
        "priority": "normal",
    },
    "wh": {
        "message": "I feel like I'm drowning; I don't need any more water.",
        "priority": "normal",
    },
    "nlh": {
        "message": "It's currently night outside, and yet a strong light is shining on me—interesting.",
        "priority": "normal",
    },
    "ll": {
        "message": "I'm in the dark; I might want to find some light.",
        "priority": "normal",
    },
    "lh": {
        "message": "The light is too bright; I might want to find some shade.",
        "priority": "normal",
    },
    "th": {
        "message": "I'm too hot; I should cool down a little bit.",
        "priority": "normal",
    },
    "tl": {
        "message": "I'm too cold; I might want to find some warmth.",
        "priority": "normal",
    },
    "hl": {
        "message": "The weather is not humid enough; I might want to find some humidity.",
        "priority": "normal",
    },
    "hh": {
        "message": "The weather is too humid; I need to find some dryness.",
        "priority": "normal",
    },
    "hs": {
        "message": "There was a spike in humidity; either someone watered me or I'm next to an open window and it started raining.",
        "priority": "normal",
    },
    "hd": {
        "message": "There was a drop in humidity; how could that have happened?",
        "priority": "normal",
    },
    "mv": {"message": "Someone is moving me around.", "priority": "immediate"},
    "dr": {"message": "I feel a draft.", "priority": "normal"},
    "bl": {
        "message": "The light that I'm getting is blue dominant, which might not be the best.",
        "priority": "normal",
    },
    "rl": {
        "message": "The light that I'm getting is red, which might not be the best.",
        "priority": "normal",
    },
    "huh": {
        "message": "I feel bored; nothing happened in the past 30 minutes. What should I do?",
        "priority": "monitoring",
    },
    "wat": {
        "message": "I have been watered; I am now good to go.",
        "priority": "normal",
    },
    "test": {"message": "Test works.", "priority": "normal"},
    "lml": {
        "message": "The light I am getting is at a nice medium.",
        "priority": "normal",
    },
    "lmh": {
        "message": "The light I see is nice, but it might become too much if it keeps going like this.",
        "priority": "normal",
    },
    "ct_low": {
        "message": "The light feels quite warm and yellow.",
        "priority": "normal",
    },
    "ct_high": {
        "message": "The light feels very cool and blue.",
        "priority": "normal",
    },
    "red_heavy": {
        "message": "There's too much red light reaching me.",
        "priority": "normal",
    },
    "blue_heavy": {
        "message": "There's too much blue light reaching me.",
        "priority": "normal",
    },
    "green_heavy": {
        "message": "There's an unusual amount of green light.",
        "priority": "normal",
    },
    "poor_light_qual": {
        "message": "The quality of light doesn't feel right.",
        "priority": "normal",
    },
    "fungal_risk": {
        "message": "These warm and humid conditions make me worried about fungal growth.",
        "priority": "monitoring",
    },
    "low_vpd": {
        "message": "The air feels heavy, making it hard for me to breathe properly.",
        "priority": "monitoring",
    },
    "high_vpd": {
        "message": "The air is making me lose water too quickly.",
        "priority": "monitoring",
    },
    "overwatering_risk": {
        "message": "It's too wet both in my soil and in the air!",
        "priority": "immediate",
    },
    "temp_unstable": {
        "message": "My temperature has been fluctuating quite a bit lately.",
        "priority": "monitoring",
    },
    "light_unstable": {
        "message": "The light conditions have been quite inconsistent.",
        "priority": "monitoring",
    },
    "moisture_stagnant": {
        "message": "My soil moisture hasn't changed much; I might need some attention.",
        "priority": "monitoring",
    },
    "vpd_low": {
        "message": "The vapor pressure deficit has been consistently low, which might affect my transpiration.",
        "priority": "monitoring",
    },
    "vpd_high": {
        "message": "The vapor pressure deficit has been too high for a while, making me lose water faster.",
        "priority": "monitoring",
    },
}


def check_temperature(
    temp: float | None, optimal_stats: dict[str, int]
) -> Flags | None:
    """Check temperature conditions"""
    if temp is not None: 
        if temp < optimal_stats["min_temp"]:
            return {"flag": ["tl"]}
        elif temp > optimal_stats["max_temp"]:
            return {"flag": ["th"]}
        else:
            logger.debug("Temperature is within optimal range")
            return None
    else:
        logger.warning("Temperature reading is missing")
        return None
    
def check_light_quality(db: Database, plant_id: int) -> Flags | None:
    """Check light quality conditions"""
    all_flags = []
    readings = get_light_quality_readings(db, plant_id)

    if not readings:
        return None

    # Check color temperature
    for reading in readings:
        color_temp_flag = check_color_temperature(reading)
        if color_temp_flag and "flag" in color_temp_flag:    
            all_flags.extend(color_temp_flag["flag"])

    # Check RGB balance
    rgb_flags = check_rgb_balance(readings)
    if rgb_flags and "flag" in rgb_flags:
        all_flags.extend(rgb_flags["flag"])

    if all_flags:
        logger.debug("found light quality flags for plant %s: %s", plant_id, all_flags)
        return Flags({"flag": all_flags})
    else:
        logger.debug("No light quality flags found for plant %s", plant_id)
        return None

def check_compound_conditions(db: Database, plant_id: int) -> Flags | None:
    """Check compound environmental conditions"""
    all_flags = []
    readings = get_current_readings(db, plant_id)

    if not readings:
        logger.warning("No sensor readings found for plant %s", plant_id)
        return None

    temp = readings.get("temperature")
    humidity = readings.get("humidity")
    if temp and humidity:
        if temp > 20 and humidity > 80:
            all_flags.append("fungal_risk")
        vpd = calculate_vpd(temp, humidity)
        if vpd < 0.8:
            all_flags.append("low_vpd")
        elif vpd > 1.5:
            all_flags.append("high_vpd")

    soil_moisture = readings.get("soil_moisture")
    if soil_moisture and humidity:
        if soil_moisture > 80 and humidity > 82:
            all_flags.append("overwatering_risk")
    if all_flags:
        logger.debug("found compound flags for plant %s: %s", plant_id, all_flags)
        return Flags({"flag": all_flags})
    else:
        logger.debug("No compound flags found for plant %s", plant_id)
        return None


def check_humidity_shock(db: Database, plant_id: int) -> Flags | None:
    """Check for sudden humidity changes"""
    current = get_latest_sensor_reading(db, plant_id, "humidity")
    previous = get_average_sensor_reading(db, plant_id, "humidity", minutes=5)
    logger.debug("Current humidity: %s", current)
    logger.debug("average humidity: %s", previous)
    if current is not None and previous is not None:
        delta = abs(current - previous)
        if delta > 15:  # Significant change threshold
            flag_type = "hs" if current > previous else "hd"
            logger.debug(
                "Humidity shock detected for plant %s: %s", plant_id, flag_type
            )
            return Flags({"flag": [flag_type]})
    logger.debug("No humidity shock detected for plant %s", plant_id)
    return None

def check_draft(db: Database, plant_id: int) -> Flags | None:
    """Check for sudden temperature and humidity changes indicating a draft"""
    current_temp = get_latest_sensor_reading(db, plant_id, "temperature")
    prev_temp = get_average_sensor_reading(db, plant_id, "temperature", minutes=5)

    current_humidity = get_latest_sensor_reading(db, plant_id, "humidity")
    prev_humidity = get_average_sensor_reading(db, plant_id, "humidity", minutes=5)

    if (
        current_temp is not None and prev_temp is not None and
        current_humidity is not None and prev_humidity is not None
    ):
        temp_delta = abs(current_temp - prev_temp)
        humidity_delta = abs(current_humidity - prev_humidity)

        # Check for both temperature and humidity changes
        if temp_delta > 2 and humidity_delta > 5:  # Significant change thresholds
            logger.debug(
                "Draft detected for plant %s - Temp delta: %f, Humidity delta: %f",
                plant_id,
                temp_delta,
                humidity_delta,
            )
            return {"flag": ["dr"]}
    logger.debug("No draft detected for plant %s", plant_id)
    return None


def check_humidity(
    humidity: float | None, optimal_stats: dict[str, int]
) -> Flags | None:
    """Check humidity levels"""
    logger.debug("Checking humidity levels")
    if humidity is not None:
        if humidity < optimal_stats["humidity_min"]:
            logger.debug("Humidity is below optimal range")
            return Flags({"flag": ["hl"]})
        elif humidity > optimal_stats["humidity_max"]:
            logger.debug("Humidity is above optimal range")
            return Flags({"flag": ["hh"]})
        else:
            logger.debug("Humidity is within optimal range")
    else:
        logger.warning("Humidity reading is missing")
    return None

def check_soil_moisture(
    moisture: float | None,
    recent_flags: list[tuple[Flags, datetime]],
    watered_time: datetime,
    optimal_stats: dict[str, int],
) -> Flags | None:
    """Check soil moisture conditions"""
    logger.debug("moisture %s", moisture)
    logger.debug("watered_time %s", watered_time)
    all_flags:list[str] = []
    if moisture is not None:
        has_been_watered = (datetime.now() - watered_time).seconds < 3600

        if moisture < optimal_stats["soil_moisture_min"]:
            all_flags.append("wl")
        elif moisture > optimal_stats["soil_moisture_max"]:
            if has_been_watered:
                all_flags.append("wh")
            else:
                if any(flag == "hl" for flag, _ in recent_flags):
                    all_flags.append("wat")
    else:
        logger.warning("Soil moisture reading is missing")
        return None
    if all_flags:
        logger.debug("found soil moisture flags: %s", all_flags)
        return Flags({"flag": all_flags})
    else:
        logger.debug("No soil moisture flags found")
        return None
    

def check_light_levels(light: float | None) -> Flags | None:
    """Check light level conditions"""
    logger.debug("light level %s", light)
    if light is not None:
        if get_time_of_day() == "night":
            if light > 500:
                return Flags({"flag": ["nlh"]})
        else:
            if light < 5:
                return Flags({"flag": ["ll"]})
            elif light < 50:
                return Flags({"flag": ["lml"]})
            elif light < 200:
                return Flags({"flag": ["lmh"]})
            elif light > 500:
                return Flags({"flag": ["hl"]})
    else:
        logger.error("Light reading is missing")
        return None

def check_color_temperature(reading: dict[str, Any]) -> Flags | None:
    """Analyze color temperature of light

    Input reading format from get_light_quality_readings:
    {
        'sensor_type': 'color_temperature',
        'value': float,
        'timestamp': datetime
    }
    """
    if reading and "colour_temperature" in reading["sensor_type"]:
        color_temp = reading["value"]
        if color_temp < 2700:
            return {"flag": ["ct_low"], "message": ""}
        elif color_temp > 6500:
            return {"flag": ["ct_high"]}
        else:
            logger.debug("Color temperature is within optimal range")
            return None
    else:
        return None


def check_rgb_balance(readings: list[dict[str, Any]]) -> Flags | None:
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
    all_flags = []
    valid_sensors = {"light_red", "light_green", "light_blue", "light_clear"}

    # Initialize light values
    red = 0.0
    green = 0.0
    blue = 0.0
    clear = 0.0

    # Process all readings
    for reading in readings:
        sensor_type = reading.get("sensor_type")
        if not isinstance(sensor_type, str) or sensor_type not in valid_sensors:
            continue

        value = reading.get("value")
        if not isinstance(value, (int, float)):
            logger.error("Invalid value type for sensor %s", sensor_type)
            continue

        # Update values based on sensor type
        if sensor_type == "light_red":
            red = float(value)
        elif sensor_type == "light_green":
            green = float(value)
        elif sensor_type == "light_blue":
            blue = float(value)
        elif sensor_type == "light_clear":
            clear = float(value)

    # Calculate ratios
    try:
        total = red + green + blue
        if total > 0:
            red_ratio = red / total
            blue_ratio = blue / total
            green_ratio = green / total

            # Check light balance
            if red_ratio > 0.5:
                all_flags.append("red_heavy")
            elif blue_ratio > 0.5:
                all_flags.append("blue_heavy")
            elif green_ratio > 0.5:
                all_flags.append("green_heavy")

        if clear > 0:
            rgb_clear_ratio = (red + green + blue) / clear
            if rgb_clear_ratio < 0.2:
                all_flags.append("poor_light_qual")

    except ZeroDivisionError:
        logger.warning("Zero values detected in light readings")
        return None
    if all_flags:
        logger.debug("found RGB balance flags: %s", all_flags)
        return Flags({"flag": all_flags})
    else:
        logger.debug("No RGB balance flags found")
        return None


def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa"""
    # SVP = 0.61078 * exp(17.27 * T / (T + 237.3))
    # VPD = SVP * (1 - RH/100)
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    vpd = svp * (1 - relative_humidity / 100)
    return vpd


def get_messages_from_flags(flag_list: list[str]) -> list[tuple[str, str]]:
    """Convert flag list to messages with priorities."""
    messages = []
    for flag in flag_list:
        if flag in flag_mappings:
            messages.append(
                (flag_mappings[flag]["message"], flag_mappings[flag]["priority"])
            )
    if not messages:
        logger.warning("Flag not found: %s", flag_list)
    return messages


def process_flags(flags: Flags, llm: ChatOpenAI) -> tuple[str, str]:
    """Process environmental flags into natural language responses.
    """
    
    messages = get_messages_from_flags(flags.get("flag", []))
    if len(flags.get("flag", [])) == 1:
        if flags.get("flag", [])[0] == "hi":
            if flags.get("message"):
                return flags.get("message") or "No message available", "Human"
            else:
                logger.error("No message found for human message")
        if messages:
            return messages[0][0], "environment"
        else:
            raise ValueError("Flag not found")
    elif len(flags.get("flag", [])) > 1:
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
        logger.info("Flag messages:  %s", " ".join(message_texts))
        response = llm.invoke([tool_message])

        if not isinstance(response.content, str):
            raise ValueError(f"Invalid LLM response: {response}")

        return response.content, "environment"
    else:
        raise ValueError("No flags found")
