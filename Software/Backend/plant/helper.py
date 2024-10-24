"""Module with all the helper functions created for the agents.
All of the functions here server to help other functions in other parts of the code.
"""

import datetime

import logging
from typing import Dict, List, Tuple
import pytz
import requests
from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage

from langchain_core.messages import BaseMessage
from chroma_manager import chroma_manager
from emotional_model import EmotionalResponse

logger = logging.getLogger(__name__)

########## PLANT SEARCH HELPERS ##########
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



########## ENVIRONMENTAL FLAGGING HELPERS ##########

def get_time(timezone: str = 'Europe/Zagreb') -> datetime.datetime:
    tz = pytz.timezone(timezone)
    return datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")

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


def check_if_night(timezone: str = 'Europe/Zagreb') -> bool:
    """return True if it is night time, False otherwise"""
    current_time = get_time(timezone)
    current_hour = current_time.hour
    # Define night as between 8 PM (20:00) and 6 AM (06:00)
    return current_hour < 6 or current_hour >= 20


def process_flags(shared_dict: Dict[str, List[str]], llm) -> Tuple[str, str]:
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
        "hs": "there was a spike in humidity, either someone watered me or I'm next to an open window while it's raining.",
        "hd": "there was a drop in humidity, how could that have happened?",
        "mv": "someone is moving me around.",
        "dr": "I feel a draft",
        "huh": "i feel bored, nothing happened in the past 30 minutes, what am I thinking about currently?",
        "wat": "i have been watered, I am now good to go.",
        "hi": "",
        "test": "Test works."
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
    tool_message = SystemMessage(content=f"Its currently {get_time_of_day()} and " + tool_string)

    logger.info(f"Flag messages: {combined_message}")
    message = llm.invoke([tool_message])
    logger.info(f"Generated message: {message.content}")

    return message.content, "environment"

########## MEMORY MANAGEMENT HELPERS ##########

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
