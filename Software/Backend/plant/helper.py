"""Module with all the helper functions created for the agents.
All of the functions here server to help other functions in other parts of the code.
"""

import json
import logging
import os
from datetime import datetime

from typing import Any
import math

import pytz
import requests
from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from transformers import Pipeline, pipeline


from chroma_manager import ChromaManager
from custom_errors import (
    ChromaError,
    DatabaseError,
    InitializationError,
)
from database import Database
from emotional_model import EmotionalResponse, PadValues
from server_code import MQTTService
from flagger import FlagResult, Priority

logger = logging.getLogger(__name__)

########## MAIN HELPERS ##########


def initialize_main() -> tuple[Database, Pipeline, MQTTService, ChromaManager]:
    """
    Initialize the main components of the system: the database, the emotional model, and the MQTT service.
    """

    # Loads langsmith API key for tracking and testing
    try:
        with open("./.secrets/key2", "r") as f:
            langsmith = f.read().strip()
    except FileNotFoundError:
        logger.error("Langsmith API key file not found. Exiting.")
        raise InitializationError("langsmith", "Langsmith API key file not found.")
    except Exception as e:
        logger.error(f"Error reading Langsmith API key file: {str(e)}")
        raise InitializationError(
            "langsmith", f"Error reading Langsmith API key file: {str(e)}"
        )

    try:
        with open("./.secrets/key", "r") as f:
            openai_key = f.read().strip()
    except FileNotFoundError:
        logger.error("OpenAI API key file not found.")
        raise InitializationError("openai", "OpenAI API key file not found.")
    except Exception as e:
        logger.error(f"Error reading OpenAI API key file: {str(e)}")
        raise InitializationError(
            "openai", f"Error reading OpenAI API key file: {str(e)}"
        )
    # Set up environment variables for LangChain
    os.environ.update(
        {
            "LANGCHAIN_TRACING_V2": "true",
            "LANGCHAIN_API_KEY": langsmith,
            "LANGCHAIN_PROJECT": "plant",
            "OPENAI_API_KEY": openai_key,
        }
    )

    # Initialize the database
    logger.info("Initializing database...")
    try:
        config_file = open("./.secrets/credentials.json", "r")
    except FileNotFoundError:
        logger.error("Config file not found.")
        raise InitializationError("database", "Config file not found.")
    try:
        logger.info("Checking database...")
        db_credentials = json.load(config_file)
        Database.check_db(db_credentials=db_credentials)
        db = Database.get_instance(config_file)
        logger.info("Database initialized successfully")
    except DatabaseError as e:
        logger.error(f"Error initializing database: {str(e)}")
        raise InitializationError("database", f"Error initializing database: {str(e)}")

    # Initialize the MQTT service
    logger.info("Initializing MQTT service...")
    # connect to the MQTT service
    try:
        mqtt_service = MQTTService(host="mqtt", database=db)
        # start the service
        mqtt_service.start()
    except Exception as e:
        raise InitializationError("MQTT", f"Error initializing MQTT service: {str(e)}")
    logger.info("MQTT service started successfully")

    logger.info("Initializing emotional model...")
    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )

    logger.info("Emotional model initialized successfully")

    try:
        chroma_manager = ChromaManager()
        logger.info("ChromaManager initialized successfully")
    except ChromaError as e:
        raise InitializationError(
            "chroma", f"Error initializing ChromaManager: {str(e)}"
        )

    return (db, emotion_pipeline, mqtt_service, chroma_manager)


########## PLANT SEARCH HELPERS ##########
def get_access_token(client_id: str, client_secret: str) -> str:
    url = "https://open.plantbook.io/api/v1/token/"
    data = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": "read",
    }
    response = requests.post(url, data=data)
    if response.status_code == 200:
        logger.info("Successfully got access token for plant API")
        return response.json()["access_token"]
    else:
        logger.error("Failed to get access token. error code: {response.status_code}")
        raise ValueError("Failed to get access token for plant API")


def search_plants(
    access_token: str, alias: str, limit: int = 10, offset: int = 0
) -> dict[str, Any] | str:
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        logger.info(f"Successfully searched for plants with name: {alias}")
        return response.json()
    else:
        logger.error(f"Failed to search plants. error code: {response.status_code}")
        return "You were not able to find any plant with that name, maybe try again using the latin name"


def get_plant_details(access_token: str, pid: str) -> dict | None:
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    header = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=header)
    if response.status_code == 200:
        return response.json()
    else:
        logger.error(f"Failed to get plant details. error code: {response.status_code}")
        return None


########## ENVIRONMENTAL FLAGGING HELPERS ##########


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
    tz = pytz.timezone(timezone)
    return datetime.now(tz)


def check_if_night() -> bool:
    """return True if it is night time, False otherwise"""
    current_time = get_time()
    current_hour = current_time.hour
    # Define night as between 8 PM (20:00) and 6 AM (06:00)
    return current_hour < 6 or current_hour >= 20

def get_latest_sensor_reading(db: Database, plant_id: int, sensor_type: str, minutes: int = 5) -> float | None:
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

def get_average_sensor_reading(db: Database, plant_id: int, sensor_type: str, minutes: int = 5) -> float | None:
    query = """
        SELECT AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["avg_value"] if result else None


def check_temperature(temp: float | None, OPTIMAL_STATS: dict[str,Any]) -> FlagResult | None:

    if temp is None:
        logger.error("Temperature reading is missing")
    if temp < OPTIMAL_STATS["min_temp"]:
        return {"flag": ["tl"]}
    elif temp > OPTIMAL_STATS["max_temp"]:
        return {"flag": ["th"]}


def check_light_quality(db: Database, plant_id: int) -> list[FlagResult]:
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

def check_compound_conditions(db: Database, plant_id: int) -> list[FlagResult]:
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

def check_light_conditions(light_value: float, is_night: bool) -> FlagResult | None:
    if is_night:
        if light_value > 500:
            return {"flag": ["nlh"], "priority": Priority.NORMAL}
    else:
        if light_value < 5:
            return {"flag": ["ll"], "priority": Priority.NORMAL}
        elif light_value < 50:
            return {"flag": ["lml"], "priority": Priority.NORMAL}
        elif light_value < 200:
            return {"flag": ["lmh"], "priority": Priority.NORMAL}
        elif light_value > 500:
            return {"flag": ["hl"], "priority": Priority.NORMAL}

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

def check_humidity_shock(db: Database, plant_id: int) -> FlagResult | None:
    """Check for sudden humidity changes"""
    current = get_latest_sensor_reading(db, plant_id, "humidity") 
    previous = get_average_sensor_reading(db, plant_id, "humidity", minutes=5)
    
    if current and previous:
        delta = abs(current - previous)
        if delta > 15:  # Significant change threshold
            flag_type = "hs" if current > previous else "hd"
            return{"flag": [flag_type], "priority": Priority.IMMEDIATE}


def check_draft(db: Database, plant_id: int) -> FlagResult | None:
    """Check for sudden temperature changes"""
    current = get_latest_sensor_reading(db, plant_id, "temperature") 
    previous = get_average_sensor_reading(db, plant_id, "temperature", minutes=5)
    
    if current and previous:
        delta = abs(current - previous)
        if delta > 2:  # Significant change threshold
            return{"flag": ["dr"], "priority": Priority.NORMAL}

def check_humidity(humidity: float | None, OPTIMAL_STATS: dict[str,Any]) -> FlagResult | None:
    """Check humidity levels"""

    if humidity:       
        if humidity < OPTIMAL_STATS["humidity_min"]:
            return{"flag": ["hl"], "priority": Priority.NORMAL}
        elif humidity > OPTIMAL_STATS["humidity_max"]:
            return{"flag": ["hh"], "priority": Priority.NORMAL}
    
def check_soil_moisture(
    readings: dict[str, float],
    recent_flags: list[tuple[list[str], datetime]], 
    watered_time: datetime,
    OPTIMAL_STATS: dict[str, float]
) -> list[FlagResult]:
    """Check soil moisture conditions"""
    flags = []
    moisture = readings.get("soil_moisture")
    if not moisture:
        return flags
        
    has_been_watered = (datetime.now() - watered_time).seconds < 3600
    
    if moisture < OPTIMAL_STATS["soil_moisture_min"]:
        flags.append({"flag": ["wl"], "priority": Priority.NORMAL})
    elif moisture > OPTIMAL_STATS["soil_moisture_max"]:
        if has_been_watered:
            flags.append({"flag": ["wh"], "priority": Priority.NORMAL})
        else:
            if any(flag == "hl" for flag, _ in recent_flags):
                flags.append({"flag": ["wat"], "priority": Priority.NORMAL})
    return flags


def check_light_levels(light: float | None, is_night: bool) ->FlagResult | None:
    """Check light level conditions"""

    if light is None:
        raise ValueError("Light reading is missing")
            
    if is_night:
        if light > 500:
            return {
                "flag": ["nlh"],
                "priority": Priority.NORMAL,
            }
    else:
        if light < 5:
            return{"flag": ["ll"], "priority": Priority.NORMAL}
        elif light < 50:
            return{"flag": ["lml"], "priority": Priority.NORMAL}
        elif light < 200:
           return{"flag": ["lmh"], "priority": Priority.NORMAL}
        elif light > 500:
            return{"flag": ["hl"], "priority": Priority.NORMAL}
            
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
        SELECT 
            r.id,
            r.plant_id,
            r.value,
            r.sensor_type,
            r.timestamp
        FROM reading r
        WHERE r.plant_id = %s AND r.sensor_type = 'light_quality'
        ORDER BY r.timestamp DESC
        LIMIT 10
    """
    result = db.execute_query(query, (plant_id,))
    return result

def check_color_temperature(reading: dict) -> FlagResult | None:
    """Analyze color temperature of light"""

    try:
        metadata = json.loads(reading.get("metadata", "{}"))
        color_temp = metadata.get("color_temperature")
        if color_temp:
            if color_temp < 2700:
                return{
                    "flag": ["ct_low"],
                }
            elif color_temp > 6500:
                return{
                    "flag": ["ct_high"],
                }
    except (json.JSONDecodeError, AttributeError) as e:
        logger.error(f"Error processing color temperature: {e}")


def check_rgb_balance(reading: dict) -> list[FlagResult] | None:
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
                    flags.append({
                        "flag": ["red_heavy"],
                        "priority": Priority.NORMAL,
                        "message": ["Light source is too red-heavy"]
                    })
                elif blue_ratio > 0.5:
                    flags.append({
                        "flag": ["blue_heavy"],
                        "priority": Priority.NORMAL,
                        "message": ["Light source is too blue-heavy"]
                    })
                elif green_ratio > 0.6:
                    flags.append({
                        "flag": ["green_heavy"],
                        "priority": Priority.NORMAL,
                        "message": ["Unusual green light dominance"]
                    })
                    
            if clear > 0:
                rgb_clear_ratio = (red + green + blue) / clear
                if rgb_clear_ratio < 0.3:
                    flags.append({
                        "flag": ["poor_light_qual"],
                        "priority": Priority.NORMAL,
                        "message": ["Poor light quality detected"]
                    })
                    
    except (json.JSONDecodeError, AttributeError) as e:
        logger.error(f"Error processing RGB balance: {e}")
        return None
        
    return flags if flags else None



def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa"""
    # SVP = 0.61078 * exp(17.27 * T / (T + 237.3))
    # VPD = SVP * (1 - RH/100)
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    vpd = svp * (1 - relative_humidity / 100)
    return vpd


def process_flags(
    flags: list[FlagResult] | FlagResult, llm: ChatOpenAI
) -> tuple[str, str]:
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

    flag_mappings: dict[str, dict[str, str]] = {
        "wl": {
            "message": "I'm feeling thirsty; it would be a good idea to get some water in my soil.",
            "priority": "normal",
        },
        "wh": {
            "message": "I feel like I'm drowning; I don't need any more water.",
            "priority": "normal",
        },
        "nll": {
            "message": "It's currently night outside; I should focus on resting, no need to worry about light.",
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
        }
    }

    if "flag" in flags and not isinstance(flags, list):
        flag_type = flags.get("flag")
        if flag_type in flag_mappings:
            return flag_mappings[flag_type]["message"], "environment"
        else:
            raise ValueError(f"Invalid flag: {flag_type}")
            

    elif isinstance(flags, list):
        messages_with_priority: list[tuple[str, str]] = []

        for flag_dict in flags:
            if not flag_dict:  # Handle None dictionary
                continue

            flag_list = flag_dict.get("flag", [])
            custom_messages = flag_dict.get("message", [])

            # Handle None values in flag_list
            if flag_list is None:
                flag_list = []

            if isinstance(flag_list, str):
                flag_list = [flag_list]

            for flag in flag_list:
                if flag and flag in flag_mappings:  # Check flag is not None
                    messages_with_priority.append(
                        (
                            flag_mappings[flag]["message"],
                            flag_mappings[flag]["priority"],
                        )
                    )

            # Handle None in custom messages
            if custom_messages is not None:
                if isinstance(custom_messages, list):
                    messages_with_priority.extend(
                        [(msg, "normal") for msg in custom_messages if msg]
                    )
                else:
                    messages_with_priority.append((custom_messages, "normal"))

        if not messages_with_priority:
            return "", "environment"

        if len(messages_with_priority) == 1:
            return messages_with_priority[0][0], "environment"

        priority_order = {"immediate": 0, "normal": 1, "monitoring": 2}
        messages_with_priority.sort(key=lambda x: priority_order.get(x[1], 3))

        messages = [
            msg for msg, _ in messages_with_priority if msg
        ]  # Filter None messages

        if not messages:  # Handle case where all messages were None
            return "", "environment"

        tool_prompt = PromptTemplate.from_template(
            "Given these observations: '{flag_messages}', combine them into a natural, "
            "concise message. Focus on immediate concerns first."
        )
        tool_string = tool_prompt.format(flag_messages=" ".join(messages))
        tool_message = SystemMessage(
            content=f"It's currently {get_time_of_day()} and " + tool_string
        )

        logger.info(f"Flag messages: {' '.join(messages)}")
        try:
            response = llm.invoke([tool_message])
            if response is None or not isinstance(response.content, str):
                logger.error(f"Invalid LLM response: {response}")
                raise ValueError(f"Invalid LLM response: {response}")
            return response.content, "environment"
        except Exception as e:
            logger.error(f"LLM error: {e}")
            raise ValueError(f"LLM error: {e}")

    raise ValueError(f"Invalid flags: {flags}")


########## MEMORY MANAGEMENT HELPERS ##########


def summarize_chat(chat_history: list[BaseMessage], llm: ChatOpenAI) -> BaseMessage:
    """
    Summarize the chat history to shorter form for memory
    """
    chat_history_str = "\n".join(
        f"{type(message).__name__}: {message.content}" for message in chat_history
    )

    tool_prompt = PromptTemplate.from_template(
        f"Given the chat history, summarize the conversation in a few sentences. this is the chat history: {chat_history_str}"
    )
    tool_string = tool_prompt.format(chat_history_str=chat_history_str)
    tool_message = SystemMessage(content=tool_string)
    return llm.invoke([tool_message])


def summarize_chat_history(chat_history: list[BaseMessage], llm: ChatOpenAI) -> str:
    """
    Summarize the chat history to a shorter form for memory.
    """
    chat_str = "\n".join(
        [f"{msg.__class__.__name__}: {msg.content}" for msg in chat_history]
    )
    prompt = f"""
    Reflect on the following chat history and summarize it in a few concise sentences. Use the first person to describe key events, emotions, and actions that occurred during the conversation, as if you're recounting your own participation. Focus on:
    1. Major events or turning points in the conversation.
    2. Notable emotions that were expressed in the exchange.
    3. Actions taken or decisions made by me (the model) during the conversation.
    Make sure to describe it as if you, the model, are narrating your involvement in the conversation.
    4. Maximum 4 sentences
    Chat History:
    {chat_str}

    Summary (in first-person): 
    """

    summary = llm.invoke([prompt])
    if isinstance(summary.content, str):
        return summary.content
    else:
        logger.error(f"Expected string but got {type(summary.content)}")
        raise ValueError(f"Expected string but got {type(summary.content)}")


def manage_memory(
    chat_history: list[BaseMessage],
    chroma_manager: ChromaManager,
    summarized_history: BaseMessage,
    emodel: EmotionalResponse,
    llm: ChatOpenAI,
    max_recent: int = 8,
    max_keep: int = 4,
) -> tuple[list[BaseMessage], BaseMessage]:
    """Manage the agent's memory by combining recent interactions and summarized history."""

    logger.info(f"Managing memory - Current chat history length: {len(chat_history)}")

    # Force summarization if chat history exceeds max_recent
    if len(chat_history) >= max_recent:
        logger.info(
            f"Chat history length ({len(chat_history)}) exceeded max_recent ({max_recent}). Summarizing..."
        )
        new_summary = summarize_chat_history(chat_history, llm)
        summarized_history = SystemMessage(
            content=f"What happened recently: {new_summary}"
        )

        chroma_manager.add_interaction(
            time=get_time().strftime("%Y-%m-%d, %H:%M:%S"),
            emotionality=emodel.get_highest_severity_pad(),
            summary=new_summary,
        )
        # Keep only the most recent messages
        chat_history = chat_history[-max_keep:]  # can be changed for more context
        logger.info("Memory summarized and chat history trimmed")

    return chat_history, summarized_history


########## SAVE TO DATABASE  ##########


def add_message_to_db(
    db: Database,
    plant_id: int,
    content: str,
    sender: str,
    pad_values: PadValues,
    summary: bool = False,
) -> None:
    """
    Add a message to the database.

    Args:
    db (Database): The database object.
    plant_id (int): The ID of the plant.
    content (str): The content of the message.
    sender (str): The sender of the message ('human', 'ai', or 'system').
    pad_values (Dict[str, float]): The PAD (Pleasure, Arousal, Dominance) values.
    summary (bool): Whether the message is a summary of the chat history.

    """
    try:
        query = """
        INSERT INTO chat_history (plant_id, message_type, content, emotionality, processed, summary)
        VALUES (%s, %s, %s, %s, TRUE, %s)
        """
        emotionality_json = json.dumps(pad_values)
        params = (plant_id, sender, content, emotionality_json, summary)
        db.execute_query(query, params)
        logger.info(
            f"Added message to database: sender={sender}, content={content[:50]}..."
        )
    except Exception as e:
        logger.error(f"Error adding message to database: {str(e)}")
        raise DatabaseError(
            message=f"Error adding message to database: {str(e)}", query=query
        )


############### TOOL HELPERS ###############
def tools_condition(state: dict) -> str:
    if isinstance(state, list):
        ai_message = state[-1]
    elif isinstance(state, dict) and (messages := state.get("messages", [])):
        ai_message = messages[-1]
    elif messages := getattr(state, "messages", []):
        ai_message = messages[-1]
    else:
        raise ValueError(f"No messages found in input state to tool_edge: {state}")
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "second_appraise"
