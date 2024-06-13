# imports that aren't for AI
import datetime
import logging

# AI Emotional model pipeline import
from transformers import pipeline

# Langchain imports
from langchain.schema.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

# Import custom modules
from agent_tools import get_tools

# Set up logger
logger = logging.getLogger(__name__)

########## import information from files ##########

# get openai api key
with open ("./key","r") as f:
    OPENAI_API_KEY = f.read()


##### Emotional model stuff #####
# TODO: Add more emotional models

# Mappings of emotions based on papers found online
# Derived from linearly mapping the Ekman +1 emotions to the PAD model
emoMapping = {
    "anger": [-0.51,0.59,0.25],
    "disgust": [-0.40,0.20,0.10],
    "fear": [-0.64,0.60,-0.42],
    "joy": [0.46,0.20,0.15],
    "sadness": [-0.4,-0.2,-0.5],
    "surprise": [0.30,0.67,0.25],
    "neutral": [0.0,0.0,0.0]
    }


# Function to update the emotionality of the agent
def update_emotionality(text:str,model_type:str,emotions: dict) -> dict:
    """Used to update the emotionality of the agent based on the text input

    Args:
        text (str): Text that the model is getting
        model_type (str): Type of emotional model used (for now only dimensionality is supported)
        emotions (dict): Current level of emotions of the agent

    Returns:
        dict: Returns the updated emotions of the agent
    """
    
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

########## Helper Functions ##########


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
    
def summarize_chat(chat_history):
    """
    Summarize the chat history to shorter form for memory
    """ 
    chat_history_str = "\n".join(f"{type(message).__name__}: {message.content}" for message in chat_history)
    
    tool_prompt = PromptTemplate.from_template(f"Given the chat history, summarize the conversation in a few sentences. this is the chat history: {chat_history_str}")
    tool_string = tool_prompt.format(chat_history_str=chat_history_str)
    tool_message = SystemMessage(content=tool_string)
    return llm.invoke([tool_message])
    
def combine_flags(shared_dict):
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
    

########## LLM ##########
# TODO : temperature can be changed based on emotional state    

# set up hyperparameters
TEMPERATURE = 0.5

# set up LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)

########## Tools ##########

tools = get_tools()

########## Agent setup ##########  

