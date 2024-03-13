import datetime
import requests
import json
from langchain.agents import tool
from langchain.vectorstores import Chroma
from langchain.document_loaders import TextLoader
from langchain.agents import AgentExecutor
from langchain.chat_models import ChatOpenAI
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

@tool
def get_time():
    """Return the current time in the format HH:MM:SS

    Returns:
        datetime: The current time
    """
    now = datetime.datetime.now()
    return now.strftime("%H:%M:%S")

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
def get_plant_info(plant_name: str) -> dict | str:

    """Gets the information about a plant and its optimal conditions for growth
    Uses the openplantbook api to get the information about the plant
    Uses a tool agent to select the best option from the search results
    Args:
        plant_name (str): The name of the plant to get the information for
        history ([str]): The history of the conversation to get more info about the plant
    Returns:
        dict | str: The information about the plant or a message saying that the plant was not found
    """
    # Gets the token for the api
    token =get_access_token(API_KEY, API_SECRET)
    ## Add a way to select the pid from the name of a plant
    search_results = search_plants(token, plant_name)
    agent_tool = AgentExecutor(agent)
    pid = agent_tool.execute({input:f"Here provided are the results of the search for the plant by the name, you need to specify which one of these is the plant id you are looking for and return just the pid(pid is the name of the plant usually in latin) {search_results['results'][0]['pid']}", "plant_name":plant_name,})
    if isinstance(pid, str):
        details = get_plant_details(token, pid)
        if details:
            return str(details)
        else:
            return "No plant with that pid found"
    else:
        return "the agent didnt return a valid pid"

# loader = TextLoader("data/plant_descriptions.txt")
# documents = loader.load()
# text_splitter = CharacterTextSplitter(chunk_size = 1000,chunk_overlap=0)
# texts = text_splitter.split_documents(documents)
# embeddings = OpenAIEmbeddings()
# plant_store = Chroma.from_documents(texts, embeddings,collection_name="plants")

# vectorstore_information = VectorStoreInfo(
#     name = "plants",
#     description="A vectorstore containing information about plants",
#     vectorstore=plant_store,
# )

# toolkit = VectorStoreToolkit(vectorstore_info=vectorstore_information)
class PlantInfoTool(BaseModel):
    plant_name: str= Field(description="The name of the plant to get the information for, need to be singular")

plant_lookup = StructuredTool.from_function(
    func=get_plant_info,
    name="lookup_plants",
    description="This tool uses the openplantbook api to get the information about the plant",
    args_schema=PlantInfoTool,
)

def get_tools():
    return [get_time,plant_lookup]

