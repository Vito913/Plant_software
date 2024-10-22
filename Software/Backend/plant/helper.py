"""Module with all the helper functions created for the agents.
All of the functions here server to help other functions in other parts of the code.
"""

import datetime
import json
import logging
from typing import Any, Dict, List, Tuple

import requests
from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage

from langchain_core.messages import BaseMessage
from chroma_manager import chroma_manager
from database import Database
from emotional_model import EmotionalResponse

logger = logging.getLogger(__name__)


def get_access_token(client_id, client_secret):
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
        logger.error(
            "Failed to get access token. error code: {}".format(response.status_code)
        )
        return None


def get_time():
    """
    Get the current time as a formatted string.

    Returns:
        str: Current time in the format 'YYYY-MM-DD HH:MM:SS'
    """
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def search_plants(access_token, alias, limit=10, offset=0):
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        logger.info("Successfully searched for plants with name: {}".format(alias))
        return response.json()
    else:
        logger.error(
            "Failed to search plants. error code: {}".format(response.status_code)
        )
        return "You were not able to find any plant with that name"


def get_plant_details(access_token, pid):
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    header = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=header)
    if response.status_code == 200:
        return response.json()
    else:
        logger.error(
            "Failed to get plant details. error code: {}".format(response.status_code)
        )
        return None


def summarize_chat(chat_history, llm):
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


##### Emotional model stuff #####


def ekman_to_pad(emotions: Dict[str, float]) -> Dict[str, float]:
    emoMapping = {
        "anger": [-0.51, 0.59, 0.25],
        "digust": [-0.40, 0.20, 0.10],
        "fear": [-0.64, 0.60, -0.42],
        "joy": [0.46, 0.20, 0.15],
        "sadness": [-0.4, -0.2, -0.5],
        "surprise": [0.30, 0.67, 0.25],
        "neutral": [0.0, 0.0, 0.0],
    }

    pad = emotions
    total_score = sum(emotions["score"] for emotions in emoMapping)
    for emotion in emoMapping:
        label = emotion["label"]
        score = emotion["score"] / total_score
        if label in emoMapping:
            pad["pleasure"] += emoMapping[label][0] * score
            pad["arousal"] += emoMapping[label][1] * score
            pad["dominance"] += emoMapping[label][2] * score
    return pad


def set_emotionality(
    db: Database, plant_id: int, emotionality: Dict[str, float]
) -> None:
    """
    Set the emotionality for a specific plant.

    Args:
    db (Database): Database instance
    plant_id (int): ID of the plant
    emotionality (Dict[str, float]): Emotionality dictionary with keys 'pleasure', 'arousal', 'dominance'
    """
    emotionality_json = json.dumps(emotionality)
    query = """
    INSERT INTO plant_emotionality (plant_id, emotionality)
    VALUES (%s, %s)
    ON DUPLICATE KEY UPDATE emotionality = VALUES(emotionality)
    """
    db.execute_query(query, (plant_id, emotionality_json))
    logger.info(f"Emotionality set for plant {plant_id}: {emotionality}")


def get_emotionality(db: Database, plant_id: int) -> Dict[str, float]:
    """
    Get the current emotionality for a specific plant.

    Args:
    db (Database): Database instance
    plant_id (int): ID of the plant

    Returns:
    Dict[str, float]: Emotionality dictionary with keys 'pleasure', 'arousal', 'dominance'
    """
    query = "SELECT emotionality FROM plant_emotionality WHERE plant_id = %s"
    result = db.execute_query(query, (plant_id,))

    if result and result[0]["emotionality"]:
        emotionality = json.loads(result[0]["emotionality"])
        logger.info(f"Retrieved emotionality for plant {plant_id}: {emotionality}")
        return emotionality
    else:
        default_emotionality = {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0}
        logger.info(
            f"No emotionality found for plant {plant_id}, returning default: {default_emotionality}"
        )
        return default_emotionality


def process_flags(shared_dict: Dict[str, List[str]], llm) -> Tuple[str, str]:
    flag_messages = shared_dict.get("flag", [])

    
    flag_mappings = {
        "wl": "You are thirsty, it would be a good idea to get some water in your soil",
        "wh": "You are drowning, and dont need any more water",
        "ll": "You are in the dark, you might want to find some light",
        "lh": "The light is too bright, you might want to find some shade",
        "th": "You are too hot, cool down a little bit",
        "tl": "You are too cold, you might want to find some warmth",
        "hl": "The weather not humid enough, you might want to find some humidity",
        "hh": "The weather is too humid, you need to find some dryness",
        "mv": "Someone is moving you around",
        "huh": "Huh, nothing happened in the past 30 minutes, what are you thinking about?",
        "hi": "",
        "test": "testWorks",
    }
    
    if "hi" in flag_messages:
        return shared_dict.get("message", ""), "human"

    # multiple occurrences of the same flag
    flag_message = shared_dict.get("message", "")
    
    if len(flag_messages) == 1:
        final_message = flag_mappings.get(flag_messages[0], f"Unknown flag: {flag_messages[0]}")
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
    tool_message = SystemMessage(content=tool_string)

    logger.info(f"Flag messages: {combined_message}")
    message = llm.invoke([tool_message])
    logger.info(f"Generated message: {message.content}")

    return message.content, "environment"


def load_chat_history(
    db: Database, plant_id: int, max_recent: int = 5
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Load the chat history from the database.
    """
    # Load recent interactions
    query = """
    SELECT content, message_type, emotionality, timestamp
    FROM chat_history
    WHERE plant_id = %s
    ORDER BY timestamp DESC
    LIMIT %s
    """
    params = (plant_id, max_recent)
    results = db.execute_query(query, params)

    chat_history = [
        {
            "content": row["content"],
            "role": "assistant" if row["message_type"] == "ai" else "human",
            "emotionality": json.loads(row["emotionality"])
            if row["emotionality"]
            else {},
            "time": row["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
        }
        for row in results
    ]

    # Load summarized history
    query = "SELECT summary FROM chat_summary WHERE plant_id = %s"
    params = (plant_id,)
    result = db.execute_query(query, params)
    summarized_history = result[0]["summary"] if result else ""

    return chat_history, summarized_history


def summarize_chat_history(chat_history: List[BaseMessage], llm) -> str:
    """
    Summarize the chat history to a shorter form for memory.
    """
    chat_str = "\n".join(
        [f"{msg.__class__.__name__}: {msg.content}" for msg in chat_history]
    )
    prompt = f"""
    Reflect on the following chat history and summarize it in a few concise sentences. Use the first person to describe key events, emotions, and actions that occurred during the conversation, as if you're recounting your own participation. Focus on:
    1. Major events or turning points in the conversation.
    2. Notable emotions that were expressed by either party.
    3. Actions taken or decisions made by me (the model) during the conversation.
    Make sure to describe it as if you, the model, are narrating your involvement in the conversation.
    4. Maximum 4 sentences
    Chat History:
    {chat_str}

    Summary (in first-person): 
    """

    summary = llm.invoke([prompt])
    return summary.content


def manage_memory(
    chat_history: List[BaseMessage],
    summarized_history: BaseMessage,
    emodel: EmotionalResponse,
    llm,
    max_recent: int = 8,
    max_memory_tokens: int = 2048,
) -> Tuple[List[BaseMessage], BaseMessage]:
    """Manage the agent's memory by combining recent interactions and summarized history."""
    
    logger.info(f"Managing memory - Current chat history length: {len(chat_history)}")
    
    # Force summarization if chat history exceeds max_recent
    if len(chat_history) >= max_recent:
        logger.info(f"Chat history length ({len(chat_history)}) exceeded max_recent ({max_recent}). Summarizing...")
        new_summary = summarize_chat_history(chat_history, llm)
        summarized_history = SystemMessage(content=f"Previous interactions: {new_summary}")
        
        # Add to chroma
        chroma_manager.add_interaction(
            time=get_time(),
            emotionality=emodel.get_highest_severity_pad(),
            summary=new_summary
        )
        # Keep only the most recent message
        chat_history = chat_history[-1:]
        logger.info("Memory summarized and chat history trimmed")
        return chat_history, summarized_history

    # Check token limit
    tokens_in_chat = sum(len(msg.content.split()) for msg in chat_history)
    tokens_in_summary = len(summarized_history.content.split()) if summarized_history else 0
    total_tokens = tokens_in_chat + tokens_in_summary
    
    logger.info(f"Total tokens: {total_tokens}, Max tokens: {max_memory_tokens}")
    
    if total_tokens > max_memory_tokens:
        logger.info(f"Token limit ({max_memory_tokens}) exceeded. Summarizing...")
        new_summary = summarize_chat_history(chat_history, llm)
        summarized_history = SystemMessage(content=f"Previous interactions: {new_summary}")
        
        chroma_manager.add_interaction(
            time=get_time(),
            emotionality=emodel.get_highest_severity_pad(),
            summary=new_summary
        )
        chat_history = chat_history[-1:]
        logger.info("Memory summarized due to token limit")
    
    return chat_history, summarized_history