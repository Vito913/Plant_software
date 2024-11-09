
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
The module uses a flag mapping system to convert sensor readings into human-readable messages
with different priority levels (immediate, normal, monitoring).
Key components:
    - Environmental parameter checking functions
    - Sensor reading retrieval functions
    - Flag processing and message generation
    - Time-based condition checking
    - Light quality analysis
Dependencies:
    - pytz: For timezone handling
    - langchain: For natural language processing
    - Database: Custom database interface
    - logging: For error and warning logging
The module is designed to work with a database containing sensor readings and
plant-specific optimal condition parameters.
Constants:
    flag_mappings (dict): Maps flag codes to messages and priority levels
Usage:
    Import the module and use its functions to monitor plant conditions and generate
    appropriate warning messages based on sensor readings and optimal parameters."""
import json
import logging
import math
from datetime import datetime
from typing import Any

import pytz
from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage
from langchain_openai import ChatOpenAI

from database.database import Database
from plant_monitoring.flagger import Flags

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


def get_time_of_day() -> str:
    """Return the time of day period."""
    current_hour = datetime.now().hour
    if 5 <= current_hour < 8:
        return "dawn"
    elif 8 <= current_hour < 12:
        return "morning"
    elif 12 <= current_hour < 13:
        return "noon"
    elif 13 <= current_hour < 17:
        return "afternoon"
    elif 17 <= current_hour < 20:
        return "evening"
    else:
        return "night"


def get_time(timezone: str = "Europe/Zagreb") -> datetime:
    """Get current time in the specified timezone."""
    tz = pytz.timezone(timezone)
    return datetime.now(tz)


def check_if_night() -> bool:
    """return True if it is night time, False otherwise"""
    current_time = get_time()
    current_hour = current_time.hour
    # Define night as between 8 PM (20:00) and 6 AM (06:00)
    return current_hour < 6 or current_hour >= 20


def get_latest_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float | None:
    """Get the latest sensor reading for a given plant and sensor type."""
    query = """
        SELECT r.value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
        ORDER BY r.timestamp DESC
        LIMIT 1
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["value"] if result else None


def get_average_sensor_reading(
    db: Database, plant_id: int, sensor_type: str, minutes: int = 5
) -> float | None:
    """Get the average sensor reading for a given plant and sensor type."""
    query = """
        SELECT AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["avg_value"] if result else None


def check_temperature(
    temp: float | None, optimal_stats: dict[str, Any]
) -> Flags | None:
    """Check temperature conditions"""
    if temp is None:
        logger.error("Temperature reading is missing")
    if temp < optimal_stats["min_temp"]:
        return {"flag": ["tl"]}
    elif temp > optimal_stats["max_temp"]:
        return {"flag": ["th"]}


def check_light_quality(db: Database, plant_id: int) -> list[Flags]:
    """Check light quality conditions"""
    flags = []
    readings = get_light_quality_readings(db, plant_id)
    if readings:
        color_temp_flags = []
        for reading in readings:
            flag = check_color_temperature(reading)
            if flag:
                color_temp_flags.append(flag)
        if color_temp_flags:
            flags.extend(color_temp_flags)
        rgb_balance_flags = []
        for reading in readings:
            rgb_balance_flags.extend(check_rgb_balance(reading) or [])
        if rgb_balance_flags:
            flags.extend(rgb_balance_flags)
    return flags

def check_compound_conditions(db: Database, plant_id: int) -> list[Flags]:
    """Check compound environmental conditions"""
    flags = []
    readings = get_current_readings(db, plant_id)
    if not readings:
        return flags

    temp = readings.get("temperature")
    humidity = readings.get("humidity")
    if temp and humidity:
        if temp > 20 and humidity > 80:
            flags.append({"flag": ["fungal_risk"]})
        vpd = calculate_vpd(temp, humidity)
        if vpd < 0.8:
            flags.append({"flag": ["low_vpd"]})
        elif vpd > 1.5:
            flags.append({"flag": ["high_vpd"]})

    soil_moisture = readings.get("soil_moisture")
    if soil_moisture and humidity:
        if soil_moisture > 80 and humidity > 85:
            flags.append({"flag": ["overwatering_risk"]})
    return flags


def get_current_readings(db: Database, plant_id: int) -> dict[str, float] | None:
    """Get current sensor readings for a given plant."""
    query = """
        SELECT s.sensor_type, AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL 5 MINUTE
        GROUP BY s.sensor_type
    """
    result = db.execute_query(query, (plant_id,))
    return {row["sensor_type"]: row["avg_value"] for row in result} if result else None


def check_shock_events(db: Database, plant_id: int) -> bool:
    """Check for sudden movements or vibrations"""
    # Get shock count in last 5 minutes
    shock_query = """
        SELECT COUNT(*) as shock_count
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = 'shock' 
        AND r.value = 1 
        AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL 1 MINUTE
    """
    shock_result = db.execute_query(shock_query, (plant_id,))
    shock_count = shock_result[0]["shock_count"] if shock_result else 0

    if shock_count > 0:
        # Reset shock values to 0
        update_query = """
            UPDATE reading
            JOIN sensor ON reading.sensor_id = sensor.sensor_id  
            SET reading.value = 0
            WHERE sensor.sensor_type = 'shock' 
            AND sensor.plant_id = %s
            AND reading.timestamp >= NOW() - INTERVAL 2 MINUTE
        """
        db.execute_query(update_query, (plant_id,))
        return True
    return False


def check_humidity_shock(db: Database, plant_id: int) -> Flags | None:
    """Check for sudden humidity changes"""
    current = get_latest_sensor_reading(db, plant_id, "humidity")
    previous = get_average_sensor_reading(db, plant_id, "humidity", minutes=5)

    if current and previous:
        delta = abs(current - previous)
        if delta > 15:  # Significant change threshold
            flag_type = "hs" if current > previous else "hd"
            return {"flag": [flag_type]}


def check_draft(db: Database, plant_id: int) -> Flags | None:
    """Check for sudden temperature changes"""
    current = get_latest_sensor_reading(db, plant_id, "temperature")
    previous = get_average_sensor_reading(db, plant_id, "temperature", minutes=5)

    if current and previous:
        delta = abs(current - previous)
        if delta > 2:  # Significant change threshold
            return {"flag": ["dr"]}


def check_humidity(
    humidity: float | None, optimal_stats: dict[str, Any]
) -> Flags | None:
    """Check humidity levels"""

    if humidity:
        if humidity < optimal_stats["humidity_min"]:
            return {"flag": ["hl"]}
        elif humidity > optimal_stats["humidity_max"]:
            return {"flag": ["hh"]}


def check_soil_moisture(
    moisture: float | None,
    recent_flags: list[tuple[list[str], datetime]],
    watered_time: datetime,
    optimal_stats: dict[str, float],
) -> list[Flags]:
    """Check soil moisture conditions"""
    flags = []
    if not moisture:
        raise ValueError("Soil moisture reading is missing")

    has_been_watered = (datetime.now() - watered_time).seconds < 3600

    if moisture < optimal_stats["soil_moisture_min"]:
        flags.append({"flag": ["wl"]})
    elif moisture > optimal_stats["soil_moisture_max"]:
        if has_been_watered:
            flags.append({"flag": ["wh"]})
        else:
            if any(flag == "hl" for flag, _ in recent_flags):
                flags.append({"flag": ["wat"]})
    return flags


def check_light_levels(light: float | None) -> Flags | None:
    """Check light level conditions"""

    if light is None:
        raise ValueError("Light reading is missing")

    if check_if_night():
        if light > 500:
            return {
                "flag": ["nlh"],
            }
    else:
        if light < 5:
            return {
                "flag": ["ll"],
            }
        elif light < 50:
            return {"flag": ["lml"]}
        elif light < 200:
            return {"flag": ["lmh"]}
        elif light > 500:
            return {"flag": ["hl"]}


def get_light_quality_readings(db: Database, plant_id: int) -> list[dict[str, Any]]:
    """
    Retrieves the last 10 light quality readings for a given plant.

    Args:
        db: DatabaseConnection object.
        plant_id: The ID of the plant.

    Returns:
        A list of dictionaries containing the light quality reading.
    """
    query = """
    SELECT s.sensor_type, r.value, r.timestamp
    FROM reading r
    JOIN sensor s ON r.sensor_id = s.sensor_id
    WHERE s.plant_id = %s 
    AND s.sensor_type IN ('light_red', 'light_green', 'light_blue', 'light_clear', 'color_temperature')
    ORDER BY r.timestamp DESC
    LIMIT 1
    """
    return db.execute_query(query, (plant_id,))


def check_color_temperature(reading: dict) -> Flags | None:
    """Analyze color temperature of light"""
    try:
        color_temp = reading.get("value")
        if color_temp is not None:
            if color_temp < 2700:
                return {
                    "flag": ["ct_low"],
                }
            elif color_temp > 6500:
                return {
                    "flag": ["ct_high"],
                }
    except (TypeError, ValueError) as e:
        logger.error("Error processing color temperature: %s", e)
        return None


def check_rgb_balance(reading: dict) -> list[Flags] | None:
    """Analyze RGB light balance"""
    flags = []
    try:
        metadata = json.loads(reading.get("metadata", "{}"))
        rgb_data = metadata.get("light_rgb", {})
        if rgb_data:
            red = rgb_data.get("red", 0)
            green = rgb_data.get("green", 0)
            blue = rgb_data.get("blue", 0)
            clear = rgb_data.get("clear", 0)

            total = red + green + blue
            if total > 0:
                red_ratio = red / total
                blue_ratio = blue / total
                green_ratio = green / total

                if red_ratio > 0.6:
                    flags.append(
                        {
                            "flag": ["red_heavy"],
                        }
                    )
                elif blue_ratio > 0.5:
                    flags.append(
                        {
                            "flag": ["blue_heavy"],
                        }
                    )
                elif green_ratio > 0.6:
                    flags.append(
                        {
                            "flag": ["green_heavy"],
                        }
                    )

            if clear > 0:
                rgb_clear_ratio = (red + green + blue) / clear
                if rgb_clear_ratio < 0.3:
                    flags.append(
                        {
                            "flag": ["poor_light_qual"],
                        }
                    )

    except (json.JSONDecodeError, AttributeError) as e:
        logger.error("Error processing RGB balance:  %s", str(e))
        return None

    return flags if flags else None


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


def process_flags(flags: Flags, llm: ChatOpenAI) -> tuple[str, str] | None:
    """Process environmental flags into natural language responses.

    Args:
        flags: Single FlagResult or list of FlagResults to process
        llm: Language model for combining multiple messages

    Returns:
        tuple[str, str]: (processed message, "environment")

    Raises:
        ValueError: If flags are invalid or processing fails
    """
    if flags is None:
        raise ValueError("No flags provided to process_flags")

    messages = get_messages_from_flags(flags["flag"])
    if len(flags["flag"]) == 1:
        if messages:
            return messages[0][0], "environment"
    elif len(flags["flag"]) > 1:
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
        logger.info("Flag messages:  %s",' '.join(message_texts))
        response = llm.invoke([tool_message])

        if not isinstance(response.content, str):
            raise ValueError(f"Invalid LLM response: {response}")

        return response.content, "environment"
    else:
        logger.warning("No valid flags found to process")
        raise ValueError("No valid flags found to process")
