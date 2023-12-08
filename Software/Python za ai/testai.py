from langchain.chat_models import ChatOpenAI
from langchain.prompts.chat import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.messages import AIMessage, HumanMessage
from langchain.tools.render import format_tool_to_openai_function
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain.agents import AgentExecutor
import tools
import json

# get the prompts and the api keys
with open ("prompts.json", "r") as f:
    templates = json.load(f)

with open ("key","r") as f:
    OPENAI_API_KEY = f.read()


TEMPERATURE = 0
MEMORY_KEY = "chat_history"

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)

# adding a chat prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (templates["system"]),
        MessagesPlaceholder(variable_name=MEMORY_KEY),
        (templates["human"]),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)
# adding tools to the llm
tool = tools.get_tools()
llm_with_tools = llm.bind(functions=[format_tool_to_openai_function(t) for t in tool])

# Creating the agent
chat_history = []
agent = (
    {
        "input":lambda x: x["input"],
        "agent_scratchpad": lambda x: format_to_openai_function_messages(x["intermediate_steps"]),
        "plant_pid": lambda x: x["plant_pid"],
        "chat_history": lambda x: x.get("chat_history"),
        "humidity": lambda x: x["humidity"],
        "temperature": lambda x: x["temperature"],
        "soil": lambda x: x["soil_moisture"],
    }
    | prompt
    | llm_with_tools
    | OpenAIFunctionsAgentOutputParser()
)

# Executing the agent
agent_executor = AgentExecutor(agent=agent, tools=tool,verbose=True)

human_input = input("say something to the ai: ")

output = agent_executor.invoke({"input":human_input, "plant_pid":"Tabebuia rosea", "chat_history":chat_history})
chat_history.extend(
    [
    HumanMessage(content=human_input),
    AIMessage(content=output["output"])
    ]
)

agent_executor.invoke({"input":input("how do you respond to that?"), "plant_pid":"Tabebuia rosea", "chat_history":chat_history})

def run_agent(input,pid,sensor_info):
    humidity = sensor_info["humidity"]
    temperature = sensor_info["temperature"]
    soil_moisture = sensor_info["soil_moisture"]
    light = sensor_info["light"]
    