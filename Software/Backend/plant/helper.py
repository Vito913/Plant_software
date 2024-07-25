""" Module with all the helper functions created for the agents.
All of the functions here server to help other functions in other parts of the code.
"""
import datetime
import os
import requests
import logging

from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage, HumanMessage, AIMessage
from transformers import pipeline

logger = logging.getLogger(__name__)


def get_access_token(client_id, client_secret):
    url = "https://open.plantbook.io/api/v1/token/"
    data = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": "read"
    }
    response = requests.post(url, data=data)
    if response.status_code == 200:
        logger.info("Successfully got access token for plant API")
        return response.json()["access_token"]
    else:
        logger.error("Failed to get access token. error code: {}".format(response.status_code))
        return None

def search_plants(access_token, alias, limit=10, offset=0):
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        logger.info("Successfully searched for plants with name: {}".format(alias))
        return response.json()
    else:
        logger.error("Failed to search plants. error code: {}".format(response.status_code))
        return "You were not able to find any plant with that name"
    
def get_plant_details(access_token,pid):
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    header = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=header)
    if response.status_code == 200:
        return response.json()
    else:
        logger.error("Failed to get plant details. error code: {}".format(response.status_code))
        return None
    
def summarize_chat(chat_history, llm):
    """
    Summarize the chat history to shorter form for memory
    """ 
    chat_history_str = "\n".join(f"{type(message).__name__}: {message.content}" for message in chat_history)
    
    tool_prompt = PromptTemplate.from_template(f"Given the chat history, summarize the conversation in a few sentences. this is the chat history: {chat_history_str}")
    tool_string = tool_prompt.format(chat_history_str=chat_history_str)
    tool_message = SystemMessage(content=tool_string)
    return llm.invoke([tool_message])
    


##### Emotional model stuff #####

emoMapping = {
    "anger": [-0.51,0.59,0.25],
    "digust": [-0.40,0.20,0.10],
    "fear": [-0.64,0.60,-0.42],
    "joy": [0.46,0.20,0.15],
    "sadness": [-0.4,-0.2,-0.5],
    "surprise": [0.30,0.67,0.25],
    "neutral": [0.0,0.0,0.0]
    }


def update_emotionality(text:str,model_type:str,emotions: dict) -> dict:
    # check what kind of emotional model is being used
    if model_type == "dimensionality":
        # Starts the classifier for the Ekman emotions
        classifier = pipeline("text-classification",model = "j-hartmann/emotion-english-distilroberta-base", top_k = None)
        # Classifies the text
        model_output = classifier(text)[0]
        # for each emotion in the model output
        for emotion_output in model_output:
            # get the emotion and the score
            emotion = emotion_output["label"]
            score = emotion_output["score"]
            # check if the emotion is in the mapping
            if emotion in emoMapping:
                # update the emotions dictionary
                emotions["pleasure"] = emotions["pleasure"] + emoMapping[emotion][0]*score
                emotions["arousal"] = emotions["arousal"] + emoMapping[emotion][1]*score
                emotions["dominance"] = emotions["dominance"] + emoMapping[emotion][2]*score
            # return the updated emotions
        return emotions
    else:
        return emotions
    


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
        return "Huh, nothing happened in the past 30 minutes, what are you thinking about?"
    elif flag == "test":
        return "testWorks"
    
    
def combine_flags(shared_dict, llm):
    """Returns a generated message that combines the flag messages using an llm

    Args:
        flag_messages (list): a list containing flag messages
    """
    # shared dict is a dictionary containing the flag messages
    # flag_messages will be a list of flag messages   
    flag_messages = shared_dict.get("flag")
    
    if len(flag_messages) > 1:
        for flag in flag_messages:
            flag = flag_to_message(flag)
            flag_messages = " ".join(flag_messages)
            tool_prompt = PromptTemplate.from_template(f"Given the following flag messages: '{flag_messages}', combine them into a single message thats as long as one of the messages.")
            tool_string = tool_prompt.format(flag_messages=flag_messages)
            tool_message = SystemMessage(content=tool_string)
            logger.info(f"Flag messages: {flag_messages}")
            message = llm.invoke([tool_message])
            logger.info(f"Generated message: {message.content}")
            return (message, 0)
    else:
        if flag == "hi":
            return (shared_dict.get("message"), 1)
        else:
            return (flag_to_message(flag_messages[0]), 0)
    

def load_chat_history():
    if os.path.exists("chat_history.txt"):
        with open("chat_history.txt", "r") as f:
            return f.readlines()
    else:
        return []
    

def load_chat_from_db(db):
    cursor = db.cursor()
    cursor.execute("SELECT * FROM chat_history")
    chat_history = []
    for row in cursor.fetchall():
        if row[2] == "human":
            chat_history.append(HumanMessage(content=row[1]))
        elif row[2] == "ai":
            chat_history.append(AIMessage(content=row[1]))
        elif row[2] == "system":
            chat_history.append(SystemMessage(content=row[1]))
    return chat_history

def save_chat_history(chat_history, db):
    with open("chat_history.txt", "w") as f:
        for message in chat_history:
            f.write(message)
    cursor = db.cursor()
    for message in chat_history:
        if isinstance(message, HumanMessage):
            logger.info(f"Inserting message: {message.content}")
            cursor.execute(f"INSERT INTO chat_history (content, message_type, processed, plant_id) VALUES ('{message.content}','human',TRUE, 1)")
        if isinstance(message, AIMessage):
            logger.info(f"Inserting message: {message.content}")
            cursor.execute(f"INSERT INTO chat_history (content, message_type, processed, plant_id) VALUES ('{message.content}','ai',TRUE, 1)")
        if isinstance(message, SystemMessage):
            logger.info(f"Inserting message: {message.content}")
            cursor.execute(f"INSERT INTO chat_history (content, message_type, processed, plant_id) VALUES ('{message.content}','system',TRUE, 1)")
    db.commit()