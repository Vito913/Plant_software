# imports that aren't for AI
import json
import logging
import operator
import os
from typing import Annotated, TypedDict, Union

# from IPython.display import Image, display
# Langchain imports
from langchain.schema.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.agents import AgentAction, AgentFinish
from langchain.agents import create_openai_tools_agent
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

# Import custom modules
from agent_tools import get_tools
import helper as help
# Set up logger
logger = logging.getLogger(__name__)

########## import information from files ##########

# get openai api key
with open ("./.secrets/key","r") as f:
    OPENAI_API_KEY = f.read()

with open("./json/prompts.json", "r") as f:
    templates = json.load(f)

with open ("./.secrets/key2", "r") as f:
    langsmith = f.read()
    
    
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = langsmith
os.environ["LANGCHAIN_PROJECT"] = "plant"
########## LLM ##########
# TODO : temperature can be changed based on emotional state    

# set up hyperparameters
TEMPERATURE = 0.5

# set up LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)

########## Tools ##########

tools = get_tools()

########## Agent setup ##########  

MEMORY_KEY = "chat_history"
# getting the prompt that the agent will use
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

########## Agent state ##########

class PlantState(TypedDict):
    user_input: str
    environment_input: str
    plant_pid: str
    emotionality: dict
    agent_out: Union[AgentAction, AgentFinish, None]
    chat_history:  Annotated[list, add_messages]
    intermediate_steps: Annotated[list[tuple[AgentAction,str]], operator.add]
    
query_agent = create_openai_tools_agent(
    llm = llm,
    tools = tools,
    prompt = agent_prompt,
)

def appraisal(state:PlantState):
    # Get the user input or the agent output
    if not state["agent_out"]:
        if state["user_input"] == "":
            input_text = state["environment_input"]
        else:
            input_text = state["user_input"]
    else:
        input_text = state["agent_out"]
    updated_emotionality = help.update_emotionality(input_text, "dimensionality",state["emotionality"])
    return {"emotionality": updated_emotionality}

def use_tools(state:PlantState):
    agent_action = state["agent_out"]
    output = query_agent.invoke(agent_action)
    return {"intermediate_steps": [(agent_action, str(output))]}


def llm_run(state:PlantState):
    return {"agent_out": query_agent.invoke(state)}

def should_continue(state:PlantState):
    if isinstance(state["agent_out"], AgentFinish):
        return "end"
    else:
        return "continue"
    
def final_appraisal(state:PlantState):
    if 'agent_out' in state and state["agent_out"]:
        return "no"
    else:
        return "yes"


graph = StateGraph(PlantState)
graph.add_node("appraisal", appraisal)
graph.add_node("use_tools", use_tools)
graph.add_node("llm_run", llm_run)

graph.set_entry_point("appraisal")
graph.add_conditional_edges(
    "llm_run",
    should_continue,
    {
        "continue": "use_tools",
        "end": "appraisal",
    }
)



graph.add_conditional_edges(
    "appraisal",
    final_appraisal,
    {
        "yes": "llm_run",
        "no": END,
    }
)
graph.add_edge("appraisal", "llm_run")
graph.add_edge("use_tools", "llm_run")

app = graph.compile()

inputs = {
    "intermediate_steps": [],
    "plant_pid": "Red rose", 
}

def run_agent_2(shared_dict,db,call_count):
    logger.info(f"Call count: {call_count}")
    if call_count == 0:
        inputs["chat_history"] = []
        inputs['emotionality'] = {"pleasure": 0, "arousal": 0, "dominance": 0}
    if call_count != 0:
        inputs["chat_history"] = help.load_chat_history()
    string, author = help.combine_flags(shared_dict, llm)
    if author == 0:
        logger.info("using only user input")
        inputs['user_input'] = string
        inputs["environment_input"]= ""
    else:
        logger.info("using only environment input")
        inputs['environment_input'] = string
        inputs["user_input"]= ""
    
    logger.info(f"Agent inputs: {inputs}")
    output = app.invoke(inputs)
    logger.info(f"Agent output: {output['output']}")
    if call_count % 5 == 0:
        logger.info("Summarizing chat history")
        output["chat_history"] = help.summarize_chat(chat_history=output["chat_history"], llm=llm)
        logger.info(f"Summarized chat history: {output['chat_history']}")
    logger.info("Saving chat history")
    help.save_chat_history(output['chat_history'],db=db)
    