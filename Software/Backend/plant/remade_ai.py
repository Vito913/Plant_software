import json
import logging
import operator
import os
from typing import Annotated, Any, Dict, TypedDict, Union
from functools import wraps

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.agents import AgentAction, AgentFinish
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

import helper as help
from agent_tools import get_tools

# Set up logger
logger = logging.getLogger(__name__)

# Load configuration
with open("./.secrets/key", "r") as f:
    OPENAI_API_KEY = f.read().strip()

with open("./json/prompts.json", "r") as f:
    templates = json.load(f)

with open("./.secrets/key2", "r") as f:
    langsmith = f.read().strip()

# Set environment variables
os.environ.update({
    "LANGCHAIN_TRACING_V2": "true",
    "LANGCHAIN_API_KEY": langsmith,
    "LANGCHAIN_PROJECT": "plant",
    "OPENAI_API_KEY": OPENAI_API_KEY
})

# LLM setup
TEMPERATURE = 0.7
llm = ChatOpenAI(model="gpt-4o-mini", temperature=TEMPERATURE)

# Get tools
tools = get_tools()

# Agent setup
MEMORY_KEY = "chat_history"
agent_prompt = ChatPromptTemplate.from_messages([
    (templates["system"]),
    (templates["emotionality"]),
    MessagesPlaceholder(variable_name=MEMORY_KEY),
    (templates["user_input"]),
    (templates["environment_input"]),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
    ("human", "Based on the information above, provide a final response to the plant's situation. "
              "Include your emotional state and any actions you want to take. "
              "Start your response with 'Final Answer: '"),
])

# Define PlantState
class PlantState(TypedDict):
    user_input: str
    environment_input: str
    plant_pid: str
    emotionality: dict
    agent_out: Union[AgentAction, AgentFinish, None]
    chat_history: Annotated[list, add_messages]
    intermediate_steps: Annotated[list[tuple[AgentAction, str]], operator.add]
    output: str

# Create agents
query_agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=agent_prompt)

tool_agent_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI assistant designed to use tools to gather information. "
               "Use the tools available to you to collect the necessary information. "
               "Once you have enough information, provide a final response starting with 'Final Answer: '."),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

tool_agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=tool_agent_prompt)
tool_agent_executor = AgentExecutor(agent=tool_agent, tools=tools, verbose=True) #type: ignore

# Decorator to ensure valid updates
def ensure_valid_update(func):
    @wraps(func)
    def wrapper(state: Dict[str, Any]) -> Dict[str, Any]:
        result = func(state)
        if not any(key in result for key in PlantState.__annotations__):
            logger.warning(f"Function {func.__name__} did not update any required fields. Returning current state.")
            return {key: state.get(key) for key in PlantState.__annotations__}
        return result
    return wrapper

@ensure_valid_update
def appraisal(state: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("Starting appraisal")
    input_text = state.get("user_input") or state.get("environment_input", "")
    if state.get("agent_out"):
        input_text = state["agent_out"].return_values.get("output", "") if isinstance(state["agent_out"], AgentFinish) else "Agent is still processing."
    
    input_text = str(input_text).strip()
    return_dict = {"emotionality": state.get("emotionality", {})}
    
    if input_text:
        try:
            return_dict["emotionality"] = help.update_emotionality(text=input_text, model_type="dimensionality", emotions=state.get("emotionality", {}))
            logger.info(f"Updated emotionality: {return_dict['emotionality']}")
        except Exception as e:
            logger.error(f"Error in emotional classification: {str(e)}")
    
    return_dict["chat_history"] = state.get("chat_history", []) + [{"role": "system", "content": "Emotional appraisal performed."}]
    logger.info("Appraisal completed")
    return return_dict

@ensure_valid_update
def use_tools(state: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("Starting tool use")
    full_input = f"""
    User Input: {state.get('user_input', '')}
    Environment Input: {state.get('environment_input', '')}
    Plant: {state.get('plant_pid', '')}
    Current Emotional State: {state.get('emotionality', {})}
    Chat History: {state.get('chat_history', [])}
    
    Based on the above information, determine if you need to use any tools to gather more information. 
    If you need more information, use the appropriate tool(s). 
    If you have enough information to respond, provide your final response starting with 'Final Answer: '.
    """
    
    result = tool_agent_executor.invoke({"input": full_input})
    logger.info(f"Tool use result: {result['output']}")
    
    if isinstance(result['output'], str) and "Final Answer:" in result['output']:
        logger.info("Final answer provided")
        return {
            "agent_out": AgentFinish(return_values={"output": result['output']}, log=result['output']),
            "intermediate_steps": state.get("intermediate_steps", []) + [("Final Answer", result['output'])]
        }
    else:
        logger.info("Continuing with tool use")
        return {
            "agent_out": AgentAction(tool="", tool_input="", log=str(result['output'])),
            "intermediate_steps": state.get("intermediate_steps", []) + [("Tool Use", str(result['output']))]
        }

def should_continue(state: Dict[str, Any]) -> str:
    if isinstance(state.get("agent_out"), AgentFinish):
        logger.info("Agent finished, moving to final appraisal")
        return "final_appraisal"
    if len(state.get("intermediate_steps", [])) >= 10:
        logger.warning("Maximum steps reached, forcing final appraisal")
        return "final_appraisal"
    logger.info("Continuing agent execution")
    return "continue"

@ensure_valid_update
def final_step(state: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("Executing final step")
    if isinstance(state.get("agent_out"), AgentFinish):
        final_output = state["agent_out"].return_values["output"]
        emotionality = state.get("emotionality", {"pleasure": 0, "arousal": 0, "dominance": 0})
        
        # Generate a response influenced by PAD values
        pad_prompt = f"""
        As a {state['plant_pid']}, respond to your current situation:
        Your PAD state: Pleasure: {emotionality['pleasure']:.2f}, Arousal: {emotionality['arousal']:.2f}, Dominance: {emotionality['dominance']:.2f}
        Your environment: {state.get('environment_input', '')}
        User input: {state.get('user_input', '')}
        Current conditions: {final_output}
        
        Provide a brief response (1-2 sentences) that subtly reflects your emotional state based on the PAD values. 
        Don't explicitly mention emotions or PAD values, just let them influence the tone and content of your response.
        """
        
        pad_response = llm.invoke([{"role": "system", "content": pad_prompt}])
        
        logger.info(f"PAD-influenced response: {pad_response.content}")
        return {
            "output": pad_response.content,
            "chat_history": state.get("chat_history", []) + [{"role": "assistant", "content": pad_response.content}]
        }
    else:
        logger.warning("Agent stopped without providing a final response")
        return {
            "output": "The conditions seem... unclear at the moment.",
            "chat_history": state.get("chat_history", []) + [{"role": "system", "content": "Agent stopped without providing a final response."}]
        }

# Define and compile the graph
graph = StateGraph(PlantState)
graph.add_node("initial_appraisal", appraisal)
graph.add_node("use_tools", use_tools)
graph.add_node("final_appraisal", appraisal)
graph.add_node("final", final_step)

graph.set_entry_point("initial_appraisal")
graph.add_edge("initial_appraisal", "use_tools")
graph.add_conditional_edges("use_tools", should_continue, {
    "continue": "use_tools",
    "final_appraisal": "final_appraisal",
})
graph.add_edge("final_appraisal", "final")
graph.add_edge("final", END)

app = graph.compile()

# Main execution function
def run_agent_2(shared_dict, db, call_count):
    logger.info(f"Starting agent run. Call count: {call_count}")
    plant_id = 1  # Assuming plant_id is 1, adjust as necessary
    inputs = {
        "intermediate_steps": [],
        "plant_pid": "Red rose",
        "chat_history": help.load_chat_from_db(db) if call_count != 0 else [],
        "emotionality": help.get_emotionality(db, plant_id)
    }

    if call_count == 0:
        inputs["chat_history"] = []
        inputs["emotionality"] = {"pleasure": 0, "arousal": 0, "dominance": 0}
    else:
        inputs["chat_history"] = help.load_chat_history()
        help.get_emotionality(plant_id=plant_id,db=db)
        # Note: We're not updating emotionality here as it should be handled in the graph

    string, author = help.combine_flags(shared_dict=shared_dict, llm=llm)
    if author == 1:
        inputs["user_input"] = string
        inputs["environment_input"] = ""
    else:
        inputs["environment_input"] = string
        inputs["user_input"] = ""

    logger.info(f"Agent inputs: {inputs}")
    output = app.invoke(inputs)
    logger.info(f"Agent output: {output['output']}")

    if call_count % 5 == 0:
        logger.info("Summarizing chat history")
        output["chat_history"] = help.summarize_chat(chat_history=output["chat_history"], llm=llm)
        logger.info(f"Summarized chat history: {output['chat_history']}")
    if 'output' in output:
        new_emotionality = help.update_emotionality(db, plant_id, output['output'], "dimensionality")
        output['emotionality'] = new_emotionality
    
    logger.info("Saving chat history")
    help.save_chat_history(output["chat_history"], db=db, chat_file=False)
    logger.info("Agent run completed")
    return output