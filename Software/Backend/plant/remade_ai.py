# imports that aren't for AI
import json
import logging
import operator
import os
from typing import Annotated, Any, Dict, TypedDict, Union

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.agents import AgentAction, AgentFinish
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

import helper as help

# Import custom modules
from agent_tools import get_tools

# Set up logger
logger = logging.getLogger(__name__)

########## import information from files ##########

# get openai api key
with open("./.secrets/key", "r") as f:
    OPENAI_API_KEY = f.read()

with open("./json/prompts.json", "r") as f:
    templates = json.load(f)

with open("./.secrets/key2", "r") as f:
    langsmith = f.read()


os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = langsmith
os.environ["LANGCHAIN_PROJECT"] = "plant"
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
########## LLM ##########
# TODO : temperature can be changed based on emotional state

# set up hyperparameters
TEMPERATURE = 0.5

# set up LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=TEMPERATURE)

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
    chat_history: Annotated[list, add_messages]
    intermediate_steps: Annotated[list[tuple[AgentAction, str]], operator.add]


query_agent = create_openai_tools_agent(
    llm=llm,
    tools=tools,
    prompt=agent_prompt,
)


# New agent for tool usage
tool_agent_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an AI assistant designed to use tools to gather information. "
            "Use the tools available to you to collect the necessary information. "
            "Once you have enough information, provide a final response.",
        ),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

tool_agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=tool_agent_prompt)

tool_agent_executor = AgentExecutor(agent=tool_agent, tools=tools, verbose=True)


def appraisal(state: Dict[str, Any]) -> Dict[str, Any]:
    # Determine the text to be classified
    if state.get("agent_out") is None:
        # First time in this state
        input_text = state.get("user_input") or state.get("environment_input", "")
    else:
        # Subsequent runs
        if isinstance(state["agent_out"], AgentFinish):
            input_text = state["agent_out"].return_values.get("output", "")
        else:
            # If it's not AgentFinish, it might be AgentAction or something else
            input_text = "Agent is still processing."

    # Ensure input_text is a non-empty string
    input_text = str(input_text).strip()
    
    # Always include the emotionality key in the return dictionary
    return_dict = {"emotionality": state.get("emotionality", {})}
    
    if input_text:
        try:
            updated_emotionality = help.update_emotionality(
                text=input_text,
                model_type="dimensionality",
                emotions=state.get("emotionality", {}),
            )
            return_dict["emotionality"] = updated_emotionality
        except Exception as e:
            logger.error(f"Error in emotional classification: {str(e)}")
    
    # Ensure we're always updating at least one field
    return_dict["chat_history"] = state.get("chat_history", []) + [{"role": "system", "content": "Emotional appraisal performed."}]
    
    return return_dict

def use_tools(state: Dict[str, Any]) -> Dict[str, Any]:
    agent = tool_agent_executor
    full_input = f"""
    User Input: {state.get('user_input', '')}
    Environment Input: {state.get('environment_input', '')}
    Plant: {state.get('plant_pid', '')}
    Current Emotional State: {state.get('emotionality', {})}
    Chat History: {state.get('chat_history', [])}
    
    Based on the above information, determine if you need to use any tools to gather more information. 
    If you need more information, use the appropriate tool(s). 
    If you have enough information to respond, provide your final response.
    """
    
    result = agent.invoke({"input": full_input})
    
    if isinstance(result['output'], str) and "Final Answer:" in result['output']:
        return {
            "agent_out": AgentFinish(return_values={"output": result['output']}, log=result['output']),
            "intermediate_steps": state.get("intermediate_steps", []) + [("Final Answer", result['output'])]
        }
    else:
        return {
            "agent_out": AgentAction(tool="", tool_input="", log=str(result['output'])),
            "intermediate_steps": state.get("intermediate_steps", []) + [("Tool Use", str(result['output']))]
        }



def llm_run(state: PlantState):
    return {"agent_out": query_agent.invoke(state)}


def should_continue(state: Dict[str, Any]) -> str:
    if isinstance(state.get("agent_out"), AgentFinish):
        return "final_appraisal"
    if len(state.get("intermediate_steps", [])) >= 10:  # Safety check to prevent infinite loops
        return "final_appraisal"
    return "continue"

def final_step(state: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(state.get("agent_out"), AgentFinish):
        return {"output": state["agent_out"].return_values["output"]}
    else:
        return {"output": "Agent stopped without providing a final response."}


def final_appraisal(state: PlantState):
    if "agent_out" in state and state["agent_out"]:
        return "no"
    else:
        return "yes"


# Redefine the graph
graph = StateGraph(PlantState)

# Add nodes
graph.add_node("initial_appraisal", appraisal)
graph.add_node("use_tools", use_tools)
graph.add_node("final_appraisal", appraisal)
graph.add_node("final", final_step)

# Set the entrypoint
graph.set_entry_point("initial_appraisal")

# Add edges
graph.add_edge("initial_appraisal", "use_tools")

# Add conditional edges
graph.add_conditional_edges(
    "use_tools",
    should_continue,
    {
        "continue": "use_tools",
        "final_appraisal": "final_appraisal",
    },
)

graph.add_edge("final_appraisal", "final")
graph.add_edge("final", END)

# Compile the graph
app = graph.compile()

inputs = {
    "intermediate_steps": [],
    "plant_pid": "Red rose",
}


def run_agent_2(shared_dict, db, call_count):
    logger.info(f"Call count: {call_count}")
    if call_count == 0:
        inputs["chat_history"] = []
        inputs["emotionality"] = {"pleasure": 0, "arousal": 0, "dominance": 0}
    if call_count != 0:
        inputs["chat_history"] = help.load_chat_history()

    string, author = help.combine_flags(shared_dict=shared_dict, llm=llm)
    if author == 1:
        logger.info("using only user input")
        inputs["user_input"] = string
        inputs["environment_input"] = ""
    else:
        logger.info("using only environment input")
        inputs["environment_input"] = string
        inputs["user_input"] = ""

    logger.info(f"Agent inputs: {inputs}")
    output = app.invoke(inputs)
    logger.info(f"Agent output: {output['output']}")
    if call_count % 5 == 0:
        logger.info("Summarizing chat history")
        output["chat_history"] = help.summarize_chat(
            chat_history=output["chat_history"], llm=llm
        )
        logger.info(f"Summarized chat history: {output['chat_history']}")
    logger.info("Saving chat history")
    help.save_chat_history(output["chat_history"], db=db, chat_file=False)
