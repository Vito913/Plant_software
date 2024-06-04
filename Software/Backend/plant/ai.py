# real imports
import datetime
import os
import requests
import json
import logging

# Database
import mysql.connector

# huggingface stuff
from transformers import pipeline

# langchain stuff
from langchain.agents import tool, AgentExecutor
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain.prompts import PromptTemplate
from langchain.prompts.chat import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_function

from langchain_openai import ChatOpenAI

# from langchain_chroma import Chroma
# from langchain_community.embeddings.sentence_transformer import (
#     SentenceTransformerEmbeddings,
# )
# from langchain_text_splitters import CharacterTextSplitter
# from langchain_community.document_loaders import TextLoader


#logging
logger = logging.getLogger(__name__)

########## import information from files ##########


# get openai api key
with open ("./key","r") as f:
    OPENAI_API_KEY = f.read()

with open ("./plant_keys.json", "r") as f:
    template = json.load(f)
    API_KEY = template["API_KEY"]
    API_SECRET = template["API_SECRET"]

# open prompt
with open ("./prompts.json", "r") as f:
    templates = json.load(f)


# Get the credentials for the database
with open ("./credentials.json", "r") as f:
    creds = json.load(f)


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
    



########## LLM ##########
# set up hyperparameters
# TODO : temperature can be changed based on emotional state    
TEMPERATURE = 0.5

# set up LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)


########## HELPER FUNCTIONS ##########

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
    


def load_chat_history():
    if os.path.exists("chat_history.txt"):
        with open("chat_history.txt", "r") as f:
            return f.readlines()
    else:
        return []
    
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

    
########## TOOLS ##########

### TODO ###
# add a tool that will allow the agent to message the user
# add a tool that allows the agent to water the plant
# add tool that allows the agent to get the weather
# add a tool that allows the agent to contact other agents for help 


@tool
def get_sensor_data(plant_id: int = 1):
    """
    Get latest sensor data for the plant given a plant id
    Your plant id is 1
    Args:
        plant_id: int: The id of the plant
    Returns:
        dict: The latest sensor data for the plant
    """
    db1 = mysql.connector.connect(
        host=creds["host"],
        user=creds["user"],
        password=creds["password"],
        database=creds["database"])
    cursor = db1.cursor()
    sensor_types = ["light", "humidity", "temperature", "soil_moisture"]
    sensor_data = {}
    for sensor_type in sensor_types:
        cursor.execute(f"SELECT value FROM reading WHERE sensor_id = (SELECT sensor_id FROM sensor WHERE sensor_type = '{sensor_type}' AND plant_id = {plant_id}) ORDER BY reading_id DESC LIMIT 1")
        result = cursor.fetchone()
        if result is not None:
        # checks what the sensor data is returning and converting it to a string and the unit of measurement
            if sensor_type == "light":
                sensor_data[sensor_type] = f"{result[0]} %"
            elif sensor_type == "humidity":
                sensor_data[sensor_type] = f"{result[0]} %"
            elif sensor_type == "temperature":
                sensor_data[sensor_type] = f"{result[0]} °C"
            elif sensor_type == "soil_moisture":
                sensor_data[sensor_type] = f"{result[0]} %"
        else:
            sensor_data[sensor_type] = None
    db1.close()
    logger.info(f"Sensor data received from server: {sensor_data}")
    return sensor_data

### Needs to be implemented as soon as the server is connected and working
@tool
def chat_w_user(message: str):
    """Allows you to send a message to the user
    args:
        message: str: message to send to the user
    """
    print(message)

@tool
def get_time():
    """Return the current time in the format HH:MM:SS

    Returns:
        datetime: The current time
    """
    now = datetime.datetime.now()
    return now.strftime("%H:%M:%S")

@tool
def get_plant_information(plant_name):
    """With the name of the plant, return the detailed description of the plant
    args:
        plant_name: str: name of the plant
    returns:
        dict: detailed description of the plant
    """    
    # Get the access token for the plant API
    token = get_access_token(API_KEY, API_SECRET)
    # Search for the plant
    search_result = search_plants(token, plant_name)
    # Get PID of found plants
    if not search_result or not search_result['results']:
        return "No plants found for the given name."
    # Return only the pid from the plants
    pid_list = [result['pid'].lower() for result in search_result['results']]
    
    # generate a prompt for the llm
    tool_template = PromptTemplate.from_template(
                              template="Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and return just the latin name and nothing else from the following list: {pid_list}")
    plant_id_str = tool_template.format(plant_name=plant_name, pid_list=", ".join(pid_list))
    # creates a AI readable message
    prompt_tool = AIMessage(content=plant_id_str)

    # get the plant id using the llm
    selected_plant_id = llm.invoke([prompt_tool])
    # normalize the name so that it can be used to get the plant details
    plant_latin =selected_plant_id.content.lower()
    # return plant detail is exist
    if plant_latin in pid_list:
        # get the plant details
        plant_details = get_plant_details(token, plant_latin)
        if plant_details:
            return plant_details
        else:
            return f"No details found for plant ID '{plant_latin}'."
    else:
        return "No plant found with that name"
    
@tool
def get_emotions(text: str) -> dict:
    """Get a dictionary of emotions from a piece of text
        Tells you how much this text would affect the emotions of the reader
    Args:
        text (str): Text that will get classified

    Returns:
        dict: Dictionary with the emotions and their probabilities
    """
    classifier = pipeline("text-classification",model = "j-hartmann/emotion-english-distilroberta-base", top_k = None)
    return classifier(text)

# @tool
# def get_history_context(query):
#     """
#     If you have a chat history, this tool will return the context of the query
#     args:
#         query: str: query to search in the chat history
#     """    

#     if os.path.exists("chat_history.txt"):
#         loader =TextLoader("chat_history.txt")
#         documents = loader.load()
#         text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
#         docs = text_splitter.split(documents)
#         embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
#         db = Chroma.from_documents(docs, embedding_function)
#         docs = db.search(query)
#         return docs[0].page_content 
#     else:
#         return "No chat history found"
    
@tool
def get_weather(location:str) -> dict:
    """Get the weather for a given location

    Args:
        location (str): Location to get the weather for

    Returns:
        dict: Weather information
    """
    pass


# get tools and functions for the agent
tools = [get_time, get_plant_information, get_emotions, get_sensor_data, chat_w_user]
functions = [convert_to_openai_function(t) for t in tools]



########## AGENT ##########

### TODO ###
# NEED to add a retrieve from server function here to get the information about the plant here instead of plant input
# Add a template for the initial emotional state and response


MEMORY_KEY = "chat_history"
agent_prompt = ChatPromptTemplate.from_messages(
    [
        (templates["system"]),
        MessagesPlaceholder(variable_name=MEMORY_KEY),
        (templates["user_input"]),
        (templates["environment_input"]),
        (templates["emotionality"]),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

# add tools to the llm
llm_w_functions = llm.bind(functions=functions)


def run_agent(shared_dict, call_count, db):
    
    chat_history = load_chat_history()
        
    # check if the flag is a message
    string, author = combine_flags(shared_dict)
    if call_count == 0:
        emotionality = {"pleasure": 0, "arousal": 0, "dominance": 0}
        emotionality=update_emotionality(string, "dimensionality", emotionality)
    else:
        emotionality = update_emotionality(string, "dimensionality", emotionality)
    # if the author is a 0, then the message comes from the environment
    # otherwise it comes from the user
    if author == 0:
        environment_input = string
        human_input = ""
    else:
        environment_input = ""
        # add real user input
        human_input = string
    # create the agent
    ai_agent = (
        {
            "environment_input": lambda x: x["environment_input"],
            "emotionality": lambda x: x["emotionality"],
            "agent_scratchpad": lambda x: format_to_openai_function_messages(x["intermediate_steps"]),
            "plant_pid": lambda x: x["plant_pid"],
            "chat_history": lambda x: x.get("chat_history"),
            "user_input": lambda x: x["user_input"],
        }
        | agent_prompt
        | llm_w_functions
        | OpenAIFunctionsAgentOutputParser()
    )

    agent_executor = AgentExecutor(agent=ai_agent, tools=tools, verbose=True)

    output = agent_executor.invoke(
        {
            "environment_input":environment_input,
            "emotionality":emotionality,
            "user_input":human_input,
            "plant_pid":"Tabebuia rosea",
            "chat_history":chat_history
        })
    
    chat_history.extend(
        [
        HumanMessage(content=human_input),
        SystemMessage(content=environment_input),
        AIMessage(content=output["output"]),
        ("emotionality", emotionality),
        ]
    )
    
    logger.info(f"Agent output: {output['output']}")
    ## add a function to summarize the chat history after 4 back and fourths
    if call_count % 4 == 0:
        # can also add a side value corresponding to the agent's emotional state
        remember =  summarize_chat(chat_history)
        chat_history = []
        chat_history.extend([AIMessage(content=remember),
                             ("emotionality", emotionality)])
    save_chat_history(chat_history, db)
         
