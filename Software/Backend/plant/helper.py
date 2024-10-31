"""Module with all the helper functions created for the agents.
All of the functions here server to help other functions in other parts of the code.
"""

import json
import logging
import os
import sys
from datetime import datetime
from typing import Any

import pytz
import requests
from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from transformers import Pipeline, pipeline

from chroma_manager import ChromaManager
from custom_errors import (ChromaError, DatabaseError, InitializationError,
                           MQTTError)
from database import Database
from emotional_model import EmotionalResponse, PadValues
from server_code import MQTTService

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
        raise InitializationError("langsmith",f"Error reading Langsmith API key file: {str(e)}")


    try:
        with open("./.secrets/key", "r") as f:
            openai_key = f.read().strip()
    except FileNotFoundError:
        logger.error("OpenAI API key file not found.")
        raise InitializationError("openai", "OpenAI API key file not found.")
    except Exception as e:
        logger.error(f"Error reading OpenAI API key file: {str(e)}")
        raise InitializationError("openai", f"Error reading OpenAI API key file: {str(e)}")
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
        raise InitializationError("MQTT",f"Error initializing MQTT service: {str(e)}")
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
        raise InitializationError("chroma",f"Error initializing ChromaManager: {str(e)}")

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


def get_time(timezone: str = "Europe/Zagreb") -> datetime:
    tz = pytz.timezone(timezone)
    return datetime.now(tz)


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


def check_if_night() -> bool:
    """return True if it is night time, False otherwise"""
    current_time = get_time()
    current_hour = current_time.hour
    # Define night as between 8 PM (20:00) and 6 AM (06:00)
    return current_hour < 6 or current_hour >= 20


def process_flags(
    shared_dict: dict[str, list[str]], llm: ChatOpenAI
) -> tuple[str, str]:
    flag_messages = shared_dict.get("flag", [])

    flag_mappings = {
        "wl": "i'm feel thirsty, it would be a good idea to get some water in my soil.",
        "wh": "i feel like I'm drowning, I don't need any more water.",
        "nll": "it's currently night outside, I should focus on resting, no need to worry about light.",
        "nlh": "it's currently night outside, and yet a strong light is shining on me, interesting.",
        "ll": "i'm in the dark, I might want to find some light.",
        "lh": "The light is too bright, I might want to find some shade.",
        "th": "i'm too hot, I should cool down a little bit.",
        "tl": "i'm too cold, I might want to find some warmth.",
        "hl": "the weather is not humid enough, I might want to find some humidity.",
        "hh": "the weather is too humid, I need to find some dryness.",
        "hs": "there was a spike in humidity, either someone watered me or I'm next to an open window and it started raining.",
        "hd": "there was a drop in humidity, how could that have happened?",
        "mv": "someone is moving me around.",
        "dr": "I feel a draft",
        "bl": "I can see that the light that i am getting blue dominant which might not be the best",
        "rl": "I can see that the light that i am getting is red which might not be the best",
        "huh": "i feel bored, nothing happened in the past 30 minutes what should i do?",
        "wat": "i have been watered, I am now good to go.",
        "hi": "",
        "test": "Test works.",
        "lml": "the light i am getting is at a nice medium.",
        "lmh": "the light i see is nice, but it might become too much if it keeps going like this.",
    }

    if "hi" in flag_messages:
        return "".join(shared_dict.get("message", "")), "human"

    # multiple occurrences of the same flag
    flag_message = shared_dict.get("message", "")

    if len(flag_messages) == 1:
        final_message = flag_mappings.get(
            flag_messages[0], f"Unknown flag: {flag_messages[0]}"
        )
        if flag_message != "":
            final_message += f" {flag_message}"
        return final_message, "environment"

    # Multiple flags
    combined_messages = [
        flag_mappings.get(flag, f"Unknown flag: {flag}") for flag in flag_messages
    ]
    combined_message = " ".join(combined_messages)

    if flag_message != "":
        combined_message += f" {flag_message}"

    if len(combined_message) <= max(len(msg) for msg in combined_messages):
        return combined_message, "environment"

    # If the combined message is too long, use LLM to summarize
    tool_prompt = PromptTemplate.from_template(
        "Given the following flag messages: '{flag_messages}', combine them into a single message that's as long as one of the messages."
    )
    tool_string = tool_prompt.format(flag_messages=combined_message)
    tool_message = SystemMessage(
        content=f"Its currently {get_time_of_day()} and " + tool_string
    )

    logger.info(f"Flag messages: {combined_message}")
    message = llm.invoke([tool_message])
    logger.info(f"Generated message: {message.content}")
    if isinstance(message.content, str):
        return message.content, "environment"
    else:
        logger.error(f"Expected string but got {type(message.content)}")
        raise ValueError(f"Expected string but got {type(message.content)}")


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
