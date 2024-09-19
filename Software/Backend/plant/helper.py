"""Module with all the helper functions created for the agents.
All of the functions here server to help other functions in other parts of the code.
"""

import datetime
import json
import logging
from typing import Any, Dict, List, Tuple
from unittest.mock import Base

import requests
from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage, HumanMessage, SystemMessage

from langchain_core.messages import BaseMessage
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




def ekman_to_pad(
 emotions: Dict[str, float]
) -> Dict[str, float]:
    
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


# # function to convert flag to message
# def flag_to_message(flag):
#     if flag == "wl":
#         return "You are thirsty, it would be a good idea to get some water in your soil"
#     elif flag == "wh":
#         return "You are drowning, and dont need any more water"
#     elif flag == "ll":
#         # check if its currently day or night
#         now = datetime.datetime.now()
#         if now.hour >= 6 and now.hour <= 18:
#             return "You are in the dark, you might want to find some light"
#     elif flag == "lh":
#         return "The light is too bright, you might want to find some shade"
#     elif flag == "th":
#         return "You are too hot, cool down a little bit"
#     elif flag == "tl":
#         return "You are too cold, you might want to find some warmth"
#     elif flag == "hl":
#         return "The weather not humid enough, you might want to find some humidity"
#     elif flag == "hh":
#         return "The weather is too humid, you need to find some dryness"
#     elif flag == "mv":
#         return "someone is moving you around"
#     elif flag == "huh":
#         return (
#             "Huh, nothing happened in the past 30 minutes, what are you thinking about?"
#         )
#     elif flag == "hi":
#         return "human information"
#     elif flag == "test":
#         return "testWorks"
#     else:
#         return f"Unknown flag: {flag}"

# def combine_flags(shared_dict: dict, llm) -> Tuple[str, int]:
#     flag_messages = shared_dict.get("flag", [])
#     if not flag_messages:
#         return "Nothing happened, huh, weird", 0
    
#     if len(flag_messages) == 1:
#         flag = flag_messages[0]
#         if flag == "hi":
#             return shared_dict.get("message", ""), 1
#         else:
#             return flag_to_message(flag), 0
#     elif len(flag_messages) > 1:
#         if "hi" in flag_messages:
#             return shared_dict.get("message", ""), 1
#         combined_messages = [flag_to_message(flag) for flag in flag_messages]
#         combined_message = " ".join(combined_messages)

#         tool_prompt = PromptTemplate.from_template(
#             f"Given the following flag messages: '{combined_message}', combine them into a single message that's as long as one of the messages."
#         )
#         tool_string = tool_prompt.format(flag_messages=combined_message)
#         tool_message = SystemMessage(content=tool_string)

#         logger.info(f"Flag messages: {combined_message}")
#         message = llm.invoke([tool_message])
#         logger.info(f"Generated message: {message.content}")
#         return message.content, 0
#     else:
#         return "No flags found", 0
    
def process_flags(shared_dict: Dict[str, List[str]], llm) -> Tuple[str, str]:
    flag_messages = shared_dict.get("flag", [])
    
    if not flag_messages:
        return "Nothing happened, huh, weird", "environment"

    flag_mappings = {
        "wl": "You are thirsty, it would be a good idea to get some water in your soil",
        "wh": "You are drowning, and dont need any more water",
        "ll": "You are in the dark, you might want to find some light" if 6 <= datetime.datetime.now().hour <= 18 else "",
        "lh": "The light is too bright, you might want to find some shade",
        "th": "You are too hot, cool down a little bit",
        "tl": "You are too cold, you might want to find some warmth",
        "hl": "The weather not humid enough, you might want to find some humidity",
        "hh": "The weather is too humid, you need to find some dryness",
        "mv": "Someone is moving you around",
        "huh": "Huh, nothing happened in the past 30 minutes, what are you thinking about?",
        "hi": "human information",
        "test": "testWorks"
    }

    if "hi" in flag_messages:
        return shared_dict.get("message", ""), "human"

    if len(flag_messages) == 1:
        return flag_mappings.get(flag_messages[0], f"Unknown flag: {flag_messages[0]}"), "environment"

    # Multiple flags
    combined_messages = [flag_mappings.get(flag, f"Unknown flag: {flag}") for flag in flag_messages]
    combined_message = " ".join(combined_messages)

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
    
def save_chat_history(recent_interactions: List[Dict[str, Any]], db: Database, plant_id: int):
    for interaction in recent_interactions:
        query = """
        INSERT INTO chat_history (content, message_type, processed, plant_id, emotionality)
        VALUES (%s, %s, TRUE, %s, %s)
        """
        message_type = 'ai' if interaction.get('role', '') == 'assistant' else 'human'
        params = (
            interaction['content'],
            message_type,
            plant_id,
            json.dumps(interaction.get('emotionality', {}))
        )
        db.execute_query(query, params)
def load_chat_history(db: Database, plant_id: int, max_recent: int = 5) -> Tuple[List[Dict[str, Any]], str]:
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
    
    recent_interactions = [
        {
            'content': row['content'],
            'role': 'assistant' if row['message_type'] == 'ai' else 'human',
            'emotionality': json.loads(row['emotionality']) if row['emotionality'] else {},
            'time': row['timestamp'].strftime("%Y-%m-%d %H:%M:%S")
        }
        for row in results
    ]
    
    # Load summarized history
    query = "SELECT summary FROM chat_summary WHERE plant_id = %s"
    params = (plant_id,)
    result = db.execute_query(query, params)
    summarized_history = result[0]['summary'] if result else ""
    
    return recent_interactions, summarized_history
def load_chat_from_db(db):
    query = "SELECT * FROM chat_history"
    results = db.execute_query(query, params=())
    chat_history = []
    for row in results:
        if row["message_type"] == "human":
            chat_history.append(HumanMessage(content=row["content"]))
        elif row["message_type"] == "ai":
            chat_history.append(AIMessage(content=row["content"]))
        elif row["message_type"] == "system":
            chat_history.append(SystemMessage(content=row["content"]))
    return chat_history


def summarize_chat_history(chat_history: List[BaseMessage], llm) -> str:
    """
    Summarize the chat history to a shorter form for memory.
    """
    chat_str = "\n".join([f"{msg.__class__.__name__}: {msg.content}" for msg in chat_history])
    prompt = f"""Summarize the following chat history in a few concise sentences, 
    focusing on key events, emotions, and actions also talk in the first person like i did this and that:
    {chat_str}
    Summary:"""

    summary = llm.invoke([prompt])
    return summary.content

def manage_memory(recent_interactions: List[BaseMessage],
                  summarized_history: List[BaseMessage],
                  emodel: EmotionalResponse,
                  llm,
                  max_recent: int = 5,
                  max_memory_tokens: int = 2048) -> Tuple[List[BaseMessage], List[BaseMessage]]:
    """Manage the agent's memory by combining recent interactions and summarized history."""
    
    # Ensure recent_interactions is a list
    if not isinstance(recent_interactions, list):
        recent_interactions = []
 
    # If the number of interactions is divisible by 5, summarize the chat
    if len(recent_interactions) % max_recent == 0:
        full_history = summarized_history + recent_interactions
        
        new_summary = summarize_chat_history(full_history, llm)

        summary_message = SystemMessage(content=f"What happened recently:{new_summary}")
        
        summarized_history.append(summary_message)
        
        # Clear recent interactions
        recent_interactions = []
    
    # Ensure the total memory doesn't exceed the token limit

    total_memory = summarized_history + recent_interactions
    total_tokens = sum(len(msg.content.split()) for msg in total_memory)
    
    if total_tokens > max_memory_tokens:
        new_summary = summarize_chat_history(total_memory, llm)
        summarized_history = [SystemMessage(content=f"What happened recently: {new_summary}")]
        recent_interactions = []
    
    return recent_interactions, summarized_history

def format_interaction(interaction: Dict[str, Any]) -> str:
    """
    Format an interaction for the agent's input.
    """
    time = interaction.get('time', 'Unknown time')
    emotionality = interaction.get('emotionality', {})
    summary = interaction.get('summary', 'No summary available')
    
    emotion_str = f"Pleasure: {emotionality.get('pleasure', 0):.2f}, " \
                  f"Arousal: {emotionality.get('arousal', 0):.2f}, " \
                  f"Dominance: {emotionality.get('dominance', 0):.2f}"
    
    return f"At {time} with mood [{emotion_str}]: {summary}"

def prepare_agent_input(recent_interactions: List[Dict[str, Any]], 
                        summarized_history: str) -> str:
    """
    Prepare the input for the agent combining summarized history and recent interactions.
    """
    recent_formatted = "\n".join(format_interaction(i) for i in recent_interactions)
    return f"What just happened:\n{summarized_history}\n\nWhat happened recently:\n{recent_formatted}"