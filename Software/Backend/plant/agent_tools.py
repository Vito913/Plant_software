import requests
import logging

import database as db
import datetime
import json
from langchain_openai import ChatOpenAI
from langchain.agents import tool
from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage, SystemMessage

# Set up logger 

logger = logging.getLogger(__name__)


########## API KEYS ##########
with open ("./.secrets/plant_keys.json", "r") as f:
    template = json.load(f)
    API_KEY = template["API_KEY"]
    API_SECRET = template["API_SECRET"]


# Get the credentials for the database
with open ("./.secrets/credentials.json", "r") as f:
    creds = json.load(f)

with open ("./.secrets/key","r") as f:
    OPENAI_API_KEY = f.read()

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
    
def summarize_chat(chat_history):
    """
    Summarize the chat history to shorter form for memory
    """ 
    chat_history_str = "\n".join(f"{type(message).__name__}: {message.content}" for message in chat_history)
    
    tool_prompt = PromptTemplate.from_template(f"Given the chat history, summarize the conversation in a few sentences. this is the chat history: {chat_history_str}")
    tool_string = tool_prompt.format(chat_history_str=chat_history_str)
    tool_message = SystemMessage(content=tool_string)
    return llm.invoke([tool_message])
    


########## LLM Setup ##########    


TEMPERATURE = 0.5

# set up LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)

########## TOOLS ##########

@tool("sensor_information_get")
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
@tool("message_user")
def chat_w_user(message: str):
    """Allows you to send a message to the user
    args:
        message: str: message to send to the user
    """
    print(message)

@tool("get_time_now")
def get_time():
    """Return the current time in the format HH:MM:SS

    Returns:
        datetime: The current time
    """
    now = datetime.datetime.now()
    return now.strftime("%H:%M:%S")

@tool("get_plant_information")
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
    # get the plant id using the llm
    selected_plant_id = llm.invoke([AIMessage(content=plant_id_str)])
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
   

# @tool("final_output")
# def format_last_message(message:str, ):
#     """Finalize the output message
#     Args:
#         message: str: The message to finalize
#     """
#     return ""

def get_tools():
    tool_list = []
    tool_list.append(get_sensor_data)
    tool_list.append(get_time)
    tool_list.append(chat_w_user)
    tool_list.append(get_plant_information)
    return tool_list