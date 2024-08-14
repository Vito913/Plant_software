"""Module with all the helper functions created for the agents.
All of the functions here server to help other functions in other parts of the code.
"""

import datetime
import json
import logging
import os
from typing import Any, Dict, List, Tuple

import requests
from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage, HumanMessage, SystemMessage
from transformers import pipeline

from database import Database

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


# Global variable to store the classifier
emotion_classifier = None


def get_emotion_classifier():
    global emotion_classifier
    if emotion_classifier is None:
        emotion_classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        )
    return emotion_classifier


def simple_emotion_classifier(text: str) -> Dict[str, float]:
    """A simple rule-based emotion classifier."""
    positive_words = set(["happy", "joy", "love", "excited", "good"])
    negative_words = set(["sad", "angry", "fear", "bad", "upset"])

    words = text.lower().split()
    positive_count = sum(word in positive_words for word in words)
    negative_count = sum(word in negative_words for word in words)

    total = positive_count + negative_count
    if total == 0:
        return {"pleasure": 0, "arousal": 0, "dominance": 0}

    pleasure = (positive_count - negative_count) / total
    arousal = (positive_count + negative_count) / len(words)
    dominance = pleasure  # simplification

    return {"pleasure": pleasure, "arousal": arousal, "dominance": dominance}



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


# Update the existing update_emotionality function to use the new setter
def update_emotionality(
    db: Database, plant_id: int, text: str, model_type: str
) -> Dict[str, float]:
    """
    Update emotionality based on input text, using Ekman emotions and translating to PAD.

    Args:
    db (Database): Database instance
    plant_id (int): ID of the plant
    text (str): Input text to analyze
    model_type (str): Type of emotion model to use ('dimensionality' or 'simple')

    Returns:
    Dict[str, float]: Updated emotions
    """
    try:
        current_emotions = get_emotionality(db, plant_id)

        if model_type == "dimensionality":
            classifier = get_emotion_classifier()
            ekman_emotions = classifier(text)[0]
            new_emotions = ekman_to_pad(ekman_emotions, current_emotions)
        elif model_type == "simple":
            new_emotions = simple_emotion_classifier(text)
        else:
            raise ValueError(f"Invalid model type: {model_type}")

        set_emotionality(db, plant_id, new_emotions)
        return new_emotions
    except Exception as e:
        logger.error(f"Error in emotion classification: {e}")
        return current_emotions  # Return original emotions if there's an error


# function to convert flag to message
def flag_to_message(flag):
    if flag == "wl":
        return "You are thirsty, it would be a good idea to drink some water"
    elif flag == "wh":
        return "You are drowning, and dont need to drink any more water"
    elif flag == "ll":
        # check if its currently day or night
        now = datetime.datetime.now()
        if now.hour >= 6 and now.hour <= 18:
            return "You are in the dark, you might want to find some light"
    elif flag == "lh":
        return "The light is too bright, you might want to find some shade"
    elif flag == "th":
        return "You are too hot, cool down a little bit"
    elif flag == "tl":
        return "You are too cold, you might want to find some warmth"
    elif flag == "hl":
        return "The weather not humid enough, you might want to find some humidity"
    elif flag == "hh":
        return "The weather is too humid, you might want to find some dryness"
    elif flag == "mv":
        return "someone is moving you around"
    elif flag == "huh":
        return (
            "Huh, nothing happened in the past 30 minutes, what are you thinking about?"
        )
    elif flag == "test":
        return "testWorks"


def combine_flags(shared_dict: dict, llm) -> tuple:
    """Returns a message corresponding to the flag found in shared_dict along with the author of the message.
    Args:
        shared_dict: a dictionary containing flag messages
        llm: the language model to use
    """
    # shared dict is a dictionary containing the flag messages
    # flag_messages will be a list of flag messages
    flag_messages = shared_dict.get("flag")
    if flag_messages is None:
        return (SystemMessage(content="Nothing happened, huh, weird"), 0)

    if len(flag_messages) > 1:
        # If there are multiple flags, combine them into a single message
        combined_messages = []
        for flag in flag_messages:
            combined_messages.append(flag_to_message(flag))
        combined_message = " ".join(combined_messages)

        # Create a prompt to combine the flag messages
        tool_prompt = PromptTemplate.from_template(
            f"Given the following flag messages: '{combined_message}', combine them into a single message that's as long as one of the messages."
        )
        tool_string = tool_prompt.format(flag_messages=combined_message)
        tool_message = SystemMessage(content=tool_string)

        logger.info(f"Flag messages: {combined_message}")
        message = llm.invoke([tool_message])
        logger.info(f"Generated message: {message.content}")
        return (message, 0)
    elif len(flag_messages) == 1:
        flag = flag_messages[0]
        if flag == "hi":
            return (shared_dict.get("message"), 1)
        else:
            return (flag_to_message(flag), 0)
    else:
        # Handle the case where flag_messages is an empty list
        return (SystemMessage(content="No flags found"), 0)


def load_chat_history():
    if os.path.exists("chat_history.txt"):
        with open("chat_history.txt", "r") as f:
            return f.readlines()
    else:
        return []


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


def save_chat_history(chat_history, db, chat_file: bool):
    if chat_file:
        with open("chat_history.txt", "w") as f:
            for message in chat_history:
                f.write(str(message) + "\n")
    else:
        chat_history = load_chat_from_db(db)

    for message in chat_history:
        content = message.content.replace("'", "''")  # Escape single quotes
        message_type = ""
        if isinstance(message, HumanMessage):
            message_type = "human"
        elif isinstance(message, AIMessage):
            message_type = "ai"
        elif isinstance(message, SystemMessage):
            message_type = "system"

        query = "INSERT INTO chat_history (content, message_type, processed, plant_id) VALUES (%s, %s, TRUE, 1)"
        params = (content, message_type)
        logger.info(f"Inserting message: {content}")
        db.execute_query(query, params)


def summarize_chat_history(chat_history: List[Dict[str, Any]], llm)-> str:
    """
    Summarize the chat history to a shorter form for memory.
    """
    chat_history_str = "\n".join(
        f"{message["role"]}: {message["content"]}" for message in chat_history
    )
    prompt = f"""Summarize the following chat history in a few concise sentences, 
    focusing on key events, emotions, and actions:

    {chat_history_str}

    Summary:"""

    summary = llm.invoke([{"role": "system", "content": prompt}])
    return summary.content

def manage_memory(recent_interaction: List[Dict[str,Any]],
                  summarized_history:str,
                  new_interaction: Dict[str, Any],
                  llm,
                  max_recent: int = 5,
                  max_memory_tokens: int = 1024) -> Tuple[List[Dict[str, Any]], str]:
    """Manage the agent's memory by combining recent interactions and summarizied history.

    Args:
        recent_interaction (List[Dict[str,Any]]): List of recent interactions
        summarized_history (str): String containing summarized history
        new_interaction (Dict[str, Any]): New interaction to add to memory
        llm (_type_): Language Model of Summarization
        max_recent (int, optional): Maximum nymber of recent interactions to keep. Defaults to 5.
        max_memory_tokens (int, optional): Maximum number of tokens for the entire memory. Defaults to 1024.

    Returns:
        Tuple[List[Dict[str, Any]], str]: Tuple containing updated reccent interactions and summarized history
    """
    recent_interaction.add(new_interaction)
    if len(recent_interaction) > max_recent:
        # Summarize the oldest interaction and add it to the summary
        oldest_interaction = recent_interaction.pop(0)
        summarized_history += f"\n{summarize_chat_history([oldest_interaction], llm)}"
        
        # If the summary is too long, summarize it again
        if len(summarized_history.split()) > max_memory_tokens // 2:
            summarized_history = summarize_chat_history(json.loads(summarized_history), llm)
    
    # Ensure the total memory doesn't exceed the token limit
    total_memory = f"{summarized_history}\n" + "\n".join(str(i) for i in recent_interaction)
    if len(total_memory.split()) > max_memory_tokens:
        # Summarize recent interactions if needed
        recent_summary = summarize_chat_history(recent_interaction, llm)
        summarized_history = f"{summarized_history}\n{recent_summary}"
        recent_interactions = [recent_interaction[-1]]  # Keep only the most recent interaction
    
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
    return f"Summarized History:\n{summarized_history}\n\nRecent Interactions:\n{recent_formatted}"