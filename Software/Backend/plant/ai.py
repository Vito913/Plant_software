# real imports
import datetime
import json
import logging

# Database
import database as db

# huggingface stuff
from transformers import pipeline
import helper as help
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
with open ("./.secrets/key","r") as f:
    OPENAI_API_KEY = f.read()

# open prompt
with open ("./prompts.json", "r") as f:
    templates = json.load(f)


# Get the credentials for the database
with open ("./.secrets/credentials.json", "r") as f:
    creds = json.load(f)

with open ("./plant_keys.json", "r") as f:
    template = json.load(f)
    API_KEY = template["API_KEY"]
    API_SECRET = template["API_SECRET"]


########## LLM ##########
# set up hyperparameters
# TODO : temperature can be changed based on emotional state    
TEMPERATURE = 0.5

# set up LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)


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
    db1 = db.Database(creds)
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
    token = help.get_access_token(API_KEY, API_SECRET)
    # Search for the plant
    search_result = help.search_plants(token, plant_name)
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
        plant_details = help.get_plant_details(token, plant_latin)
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



MEMORY_KEY = "chat_history"
agent_prompt = ChatPromptTemplate.from_messages(
    [
        (templates["system"]),
        (templates["emotionality"]),
        MessagesPlaceholder(variable_name=MEMORY_KEY),
        (templates["user_input"]),
        (templates["environment_input"]),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

# add tools to the llm
llm_w_functions = llm.bind(functions=functions)


def run_agent(shared_dict, call_count, db):
    
    chat_history = help.load_chat_history()
        
    # check if the flag is a message
    string, author = help.combine_flags(shared_dict,llm)
    if call_count == 0:
        emotionality = {"pleasure": 0, "arousal": 0, "dominance": 0}
        emotionality=help.update_emotionality(string, "dimensionality", emotionality)
    else:
        emotionality = help.update_emotionality(string, "dimensionality", emotionality)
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
        remember =  help.summarize_chat(chat_history, llm)
        chat_history = []
        chat_history.extend([AIMessage(content=remember),
                             ("emotionality", emotionality)])
    help.save_chat_history(chat_history, db)
         
