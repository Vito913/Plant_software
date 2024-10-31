import datetime
import json
import logging
from typing import Any

from langchain.agents import tool
from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage
from langchain_openai import ChatOpenAI

from custom_errors import ChromaError
import helper as help
from chroma_manager import ChromaManager
from database import Database
from emotional_model import EmotionalResponse

logger = logging.getLogger(__name__)

chroma_manager: ChromaManager | None = None
emotional_model: EmotionalResponse | None = None
llm: ChatOpenAI | None = None


def initialize_tools(
    chroma: ChromaManager, emotion_model: EmotionalResponse, llm_instance: ChatOpenAI
):
    global chroma_manager, emotional_model, llm
    chroma_manager = chroma
    emotional_model = emotion_model
    llm = llm_instance


########## API KEYS ##########
with open("./.secrets/plant_keys.json", "r") as f:
    template = json.load(f)
    API_KEY = template["API_KEY"]
    API_SECRET = template["API_SECRET"]

# Get the credentials for the database
with open("./.secrets/credentials.json", "r") as f:
    creds = json.load(f)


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
    db_instance = Database.get_instance(creds)
    sensor_types = ["light", "humidity", "temperature", "soil_moisture"]
    sensor_data = {}

    for sensor_type in sensor_types:
        query = """
        SELECT value 
        FROM reading 
        WHERE sensor_id = (
            SELECT sensor_id 
            FROM sensor 
            WHERE sensor_type = %s AND plant_id = %s
        ) 
        ORDER BY reading_id DESC 
        LIMIT 1
        """
        params = (sensor_type, plant_id)

        result = db_instance.execute_query(query, params)

        if result and result[0]["value"] is not None:
            value = result[0]["value"]
            if sensor_type == "light":
                sensor_data[sensor_type] = f"{value} %"
            elif sensor_type == "humidity":
                sensor_data[sensor_type] = f"{value} %"
            elif sensor_type == "temperature":
                sensor_data[sensor_type] = f"{value} °C"
            elif sensor_type == "soil_moisture":
                sensor_data[sensor_type] = f"{value} %"
        else:
            sensor_data[sensor_type] = None

    logger.debug(f"Sensor data received from server: {sensor_data}")
    return sensor_data


### Needs to be implemented as soon as the server is connected and working
@tool("message_user")
def chat_w_user(message: str):
    """Allows you to send a message to the user
    This needs to be done at the end only once you have all the relevant information
    Doing this will end the conversation and can be done only 2 times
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
def get_plant_information(plant_name: str) -> str | dict:
    """With the name of the plant, return the detailed description of the plant
    args:
        plant_name: str: name of the plant
        llm: ChatOpenAI instance to use for processing
    returns:
        dict: detailed description of the plant
    """
    # Get the access token for the plant API
    if llm is None:
        raise ValueError("LLM instance is not initialized. Please initialize it first.")
    try:
        token = help.get_access_token(API_KEY, API_SECRET)
    except Exception as e:
        logger.error(f"Error getting access token: {str(e)}")
    # Search for the plant
    search_result = help.search_plants(str(token), plant_name)
    # Get PID of found plants
    if (
        not isinstance(search_result, dict)
        or "results" not in search_result
        or not search_result["results"]
    ):
        return "No plants found for the given name."
    # Return only the pid from the plants
    pid_list = [result["pid"].lower() for result in search_result["results"]]

    tool_template = PromptTemplate.from_template(
        template="Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and return just the latin name and nothing else from the following list: {pid_list}"
    )
    plant_id_str = tool_template.format(
        plant_name=plant_name, pid_list=", ".join(pid_list)
    )

    selected_plant_id = llm.invoke([AIMessage(content=plant_id_str)])
    plant_latin = str(selected_plant_id.content).lower()

    if plant_latin in pid_list and token:
        plant_details = help.get_plant_details(token, plant_latin)
        if plant_details:
            return plant_details
        else:
            return f"No details found for plant ID '{plant_latin}'."
    else:
        return "No plant found with that name"


@tool("what_happened")
def get_recent_interactions(n: int = 5) -> str:
    """
    Get information about what happened recently

    params:
        n: int: number of recent interactions to retrieve. Default is 5.
    output:
    """
    try:
        if chroma_manager is None:
            return "Chroma manager is not initialized. Please initialize it first."
        interactions = chroma_manager.get_recent_interactions(n)
        formatted_interactions = []
        for interaction in interactions:
            formatted_interaction = (
                f"Time: {interaction['time']}\n"
                f"Emotionality: Pleasure={interaction['emotionality']['pleasure']:.2f}, "
                f"Arousal={interaction['emotionality']['arousal']:.2f}, "
                f"Dominance={interaction['emotionality']['dominance']:.2f}\n"
                f"Summary: {interaction['summary']}\n"
            )
            formatted_interactions.append(formatted_interaction)
        return "\n".join(formatted_interactions)
    except Exception as e:
        logger.error(f"Error retrieving recent interactions: {str(e)}")
        return "Unable to retrieve recent interactions due to an error."


@tool("search_memory")
def search_memory(query: str, n: int = 5) -> str:
    """
    Search your memory for relevant interactions based on a text query.

    Args:
        query (str): The text query to search for in the memory.
        n (int): Number of similar interactions to retrieve. Default is 5.

    Returns:
        str: A formatted string containing the most relevant interactions.
    """
    try:
        if chroma_manager is None:
            return "Chroma manager is not initialized. Please initialize it first."
        interactions = chroma_manager.search_by_text(query, n)
        return format_interactions(interactions)
    except Exception as e:
        logger.error(f"Error searching memory: {str(e)}")
        return "Unable to search memory due to an error."


# needs more work and testing
@tool("search_by_emotionality")
def search_by_emotionality(n: int = 5) -> str:
    """
    Returns the most relevant interactions based on the current emotionality.
    Args:
        n (int): Number of similar interactions to retrieve. Default is 5.

    Returns:
        str: A formatted string containing the most relevant interactions.
    """

    if emotional_model:
        emotionality_dict = emotional_model.get_pad()
        if chroma_manager:
            interactions = chroma_manager.search_by_emotionality(emotionality_dict, n)
            return format_interactions(interactions)
        else:
            raise ChromaError(
                "Chroma manager is not initialized. Please initialize it first."
            )
    else:
        raise ValueError(
            "Emotional model is not initialized. Please initialize it first."
        )


@tool("search_by_text_only")
def search_by_text_only(query: str, n: int = 5) -> str:
    """
    Search the agent's memory for relevant interactions based on text only, ignoring emotionality.
    Args:
        query (str): The text query to search for in the memory.
        n (int): Number of similar interactions to retrieve. Default is 5.

    Returns:
        str: A formatted string containing the most relevant interactions.
    """
    if chroma_manager:
        interactions = chroma_manager.search_by_text(query, n)
        return format_interactions(interactions)
    else:
        raise ChromaError(
            "Chroma manager is not initialized. Please initialize it first."
        )


def format_interactions(interactions: list[dict[str, Any]]) -> str:
    formatted_interactions = []
    for interaction in interactions:
        formatted_interaction = (
            f"Time: {interaction['time']}\n"
            f"Emotionality: Pleasure={interaction['emotionality']['pleasure']:.2f}, "
            f"Arousal={interaction['emotionality']['arousal']:.2f}, "
            f"Dominance={interaction['emotionality']['dominance']:.2f}\n"
            f"Summary: {interaction['summary']}\n"
        )
        formatted_interactions.append(formatted_interaction)
    return "\n\n".join(formatted_interactions)


def get_tools():
    """Get list of available tools
    args:
        llm: ChatOpenAI instance to use for tools that require LLM capabilities
    returns:
        list: List of available tools
    """

    tool_list = []
    tool_list.append(get_sensor_data)
    tool_list.append(get_time)
    tool_list.append(get_recent_interactions)
    tool_list.append(search_memory)
    tool_list.append(search_by_emotionality)
    tool_list.append(search_by_text_only)
    tool_list.append(get_plant_information)
    return tool_list


def basic_tools():
    """Get list of basic tools
    args:
        llm: ChatOpenAI instance to use for tools that require LLM capabilities
    returns:
        list: List of basic tools
    """

    tool_list = []
    tool_list.append(get_time)
    tool_list.append(get_plant_information)
    tool_list.append(get_sensor_data)
    return tool_list
