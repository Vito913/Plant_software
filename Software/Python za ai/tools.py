import datetime
import requests
import json
from langchain.prompts import PromptTemplate
from langchain.agents import tool
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain.agents import AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.prompts.chat import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools.render import format_tool_to_openai_function
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain.agents import AgentExecutor
from langchain.tools import StructuredTool
from langchain.pydantic_v1 import BaseModel, Field
from langchain.agents.agent_toolkits import (
    VectorStoreInfo,
    VectorStoreToolkit,
    create_vectorstore_agent,
)
from transformers import pipeline


## initiate llm
with open ("key","r") as f:
    OPENAI_API_KEY = f.read()

TEMPERATURE = 0.5
MEMORY_KEY = "chat_history"

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)


with open ("plant_keys.json", "r") as f:
    template = json.load(f)
    API_KEY = template["API_KEY"]
    API_SECRET = template["API_SECRET"]


with open ("prompts.json", "r") as f:
    templates = json.load(f)
## Create an agent that is only used to select tools

# Creating a prompt for the tool agent
tool_prompt = ChatPromptTemplate.from_messages(
    [
        (templates["tool_system"]),
        MessagesPlaceholder(variable_name=MEMORY_KEY),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

# Creating the tool agent
agent = (
    {
        "tool_system": lambda x: x["tool_system"],
        "agent_scratchpad": lambda x: format_to_openai_function_messages(x["intermediate_steps"]),
        "chat_history": lambda x: x.get("chat_history"),
    }
    |tool_prompt
    |llm
    |OpenAIFunctionsAgentOutputParser()
)


## Tool to get the exact time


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
        return response.json()["access_token"]
    else:
        print("Failed to get access token. error code: {}".format(response.status_code))
        return None

def search_plants(access_token, alias, limit=10, offset=0):
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print("Failed to search plants. error code: {}".format(response.status_code))
        return None

def get_plant_details(access_token,pid):
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    header = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=header)
    if response.status_code == 200:
        return response.json()
    else:
        print("Failed to get plant details. error code: {}".format(response.status_code))
        return None


@tool
def get_time():
    """Return the current time in the format HH:MM:SS

    Returns:
        datetime: The current time
    """
    now = datetime.datetime.now()
    return now.strftime("%H:%M:%S")



@tool
def get_plant_info(plant_name: str) -> dict | str:
    """Gets the information about a plant and its optimal conditions for growth"""
    token = get_access_token(API_KEY, API_SECRET)
    search_results = search_plants(token, plant_name)

    if not search_results or not search_results['results']:
        return "No plants found for the given name."

    plant_ids = [result['pid'] for result in search_results['results']]

    # Create a prompt for the LLM to select the plant ID
    prompt = PromptTemplate(
        input_variables=["plant_name", "plant_ids"],
        template="Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) from the following list: {plant_ids}",
    )

    plant_id_str = prompt.format(plant_name=plant_name, plant_ids=", ".join(plant_ids))
    plant_id = llm(plant_id_str)

    # Parse the LLM's output to extract the selected plant ID
    selected_plant_id = extract_plant_id(plant_id)

    if selected_plant_id in plant_ids:
        details = get_plant_details(token, selected_plant_id)
        if details:
            return str(details)
        else:
            return f"No details found for plant ID '{selected_plant_id}'."
    else:
        return "The LLM did not return a valid plant ID."

def extract_plant_id(text: str) -> str:
    # Implement a function to extract the plant ID from the LLM's output
    # This will depend on the format of the output
    # You may need to use regular expressions or other text processing techniques
    pass

@tool
def get_emotions(text: str) -> dict:
    """Get a dictionary of emotions from a piece of text

    Args:
        text (str): Text that will get classified

    Returns:
        dict: Dictionary with the emotions and their probabilities
    """
    classifier = pipeline("text-classification",model = "j-hartmann/emotion-english-distilroberta-base", top_k = None)
    return classifier(text)

class PlantInfoTool(BaseModel):
    plant_name: str= Field(description="The name of the plant to get the information for, need to be singular")


plant_lookup = StructuredTool.from_function(
    func=get_plant_info,
    name="lookup_plants",
    description="This tool uses the openplantbook api to get the information about the plant",
    args_schema=PlantInfoTool,
)

def get_tools():
    return [get_time,plant_lookup, get_emotions]

