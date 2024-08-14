import json
import logging
import operator
import os
from typing import Annotated, Any, Dict, List, TypedDict, Union, Tuple
from functools import wraps

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.agents import AgentAction, AgentFinish
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

import helper as help
from agent_tools import get_tools
from emotional_mode import EmotionalResponse

logger = logging.getLogger(__name__)

with open("./json/prompts.json", "r") as f:
    templates = json.load(f)

with open("./.secrets/key2", "r") as f:
    langsmith = f.read().strip()
    
# Set environment variables
os.environ.update({
    "LANGCHAIN_TRACING_V2": "true",
    "LANGCHAIN_API_KEY": langsmith,
    "LANGCHAIN_PROJECT": "plant",
})

# Decorator to ensure valid updates
def ensure_valid_update(func):
    @wraps(func)
    def wrapper(state: 'PlantState') -> 'PlantState':
        result = func(state)
        if not any(key in result for key in PlantState.__annotations__):
            logger.warning(f"Function {func.__name__} did not update any required fields. Returning current state.")
            return {key: state.get(key) for key in PlantState.__annotations__}
        return result
    return wrapper

class PlantState(TypedDict):
    user_input: str
    environment_input: str
    plant_type: str
    emotionality: Dict[str, Any]  # This will now contain the focused emotional state
    agent_out: Union[AgentAction, AgentFinish, None]
    chat_history: Annotated[List[Dict[str, str]], add_messages]
    intermediate_steps: Annotated[List[Tuple[AgentAction, str]], operator.add]
    emotional_response: EmotionalResponse

# Get the tools for the LLM
tools = get_tools()

# Temperature for how random the responses are
TEMPERATURE = 0.8
# Select the large language model to use for the agents
llm = ChatOpenAI(model="gpt-4o-mini", temperature=TEMPERATURE)

MEMORY_KEY = "chat_history"

agent_prompt = ChatPromptTemplate.from_messages([
    (templates["System"]),
    MessagesPlaceholder("messages"),    
    (templates["emotionality"]),
    MessagesPlaceholder(variable_name=MEMORY_KEY),
    (templates["user_input"]),
    (templates["environment_input"]),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

emo_agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=agent_prompt)
execute_emo = AgentExecutor(agent=emo_agent, tools=tools, verbose=True)

@ensure_valid_update
def appraisal(state: PlantState) -> PlantState:
    logger.info("Starting appraisal")
    input_text = state.get("user_input") or state.get("environment_input", "")
    if state.get("agent_out"):
        input_text = state["agent_out"].return_values.get("output", "") if isinstance(state["agent_out"], AgentFinish) else "Agent is still processing."
    
    input_text = str(input_text).strip()
    
    if input_text:
        updated_state = state["emotional_response"].appraise(state)
        logger.info(f"Updated emotionality: {updated_state['emotionality']}")
    
    logger.info("Appraisal completed")
    return updated_state

@ensure_valid_update
def use_tools(state: PlantState) -> PlantState:
    logger.info("Starting tool use")
    emotional_state = state["emotional_response"].get_focused_emotional_state()
    
    full_input = f"""
    User Input: {state.get('user_input', '')}
    Environment Input: {state.get('environment_input', '')}
    Plant Type: {state.get('plant_type', '')}
    Current Emotional State:
      PAD Values: {json.dumps(emotional_state['current_pad'])}
      Current Episode: {json.dumps(emotional_state['current_episode']) if emotional_state['current_episode'] else 'None'}
      Latest Event: {json.dumps(emotional_state['latest_event']) if emotional_state['latest_event'] else 'None'}
    Chat History: {state.get('chat_history', [])}
    
    Based on the above information, determine if you need to use any tools to gather more information. 
    If you need more information, use the appropriate tool(s). 
    If you have enough information to respond, provide your final response starting with 'Final Answer: '.
    """
    
    result = execute_emo.invoke({"input": full_input})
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

def should_continue(state: PlantState) -> str:
    if isinstance(state.get("agent_out"), AgentFinish):
        logger.info("Agent finished, moving to final appraisal")
        return "final_appraisal"
    if len(state.get("intermediate_steps", [])) >= 10:
        logger.warning("Maximum steps reached, forcing final appraisal")
        return "final_appraisal"
    logger.info("Continuing agent execution")
    return "continue"

@ensure_valid_update
def final_step(state: PlantState) -> PlantState:
    logger.info("Executing final step")
    if isinstance(state.get("agent_out"), AgentFinish):
        final_output = state["agent_out"].return_values["output"]
        emotional_state = state["emotional_response"].get_focused_emotional_state()
        
        pad_prompt = f"""
        As a {state['plant_type']}, respond to your current situation:
        Your emotional state: 
          PAD Values: {json.dumps(emotional_state['current_pad'])}
          Current Episode: {json.dumps(emotional_state['current_episode']) if emotional_state['current_episode'] else 'None'}
          Latest Event: {json.dumps(emotional_state['latest_event']) if emotional_state['latest_event'] else 'None'}
        Your environment: {state.get('environment_input', '')}
        User input: {state.get('user_input', '')}
        Current conditions: {final_output}
        
        Provide a brief response (1-2 sentences) that subtly reflects your emotional state.
        Don't explicitly mention emotions or PAD values, just let them influence the tone and content of your response.
        """
        
        pad_response = llm.invoke([{"role": "system", "content": pad_prompt}])
        
        logger.info(f"Emotionally-influenced response: {pad_response.content}")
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

def run_agent(shared_dict, db, call_count):
    logger.info(f"Starting agent run. Call count: {call_count}")
    plant_id = 1  # Assuming plant_id is 1, adjust as necessary
    
    emotional_response = EmotionalResponse(
        initial_pad=help.get_emotionality(db, plant_id),
        decay_rate=0.1,
        emotional_stability=0.5
    )
    
    initial_state = PlantState(
        user_input="",
        environment_input="",
        plant_type="Red rose",
        emotionality=emotional_response.get_emotional_state(),
        agent_out=None,
        chat_history=help.load_chat_from_db(db) if call_count != 0 else [],
        intermediate_steps=[],
        emotional_response=emotional_response
    )

    if call_count == 0:
        initial_state["emotionality"] = emotional_response.get_emotional_state()

    string, author = help.combine_flags(shared_dict=shared_dict, llm=llm)
    if author == 1:
        initial_state["user_input"] = string
    else:
        initial_state["environment_input"] = string

    logger.info(f"Agent inputs: {initial_state}")
    output = app.invoke(initial_state)
    logger.info(f"Agent output: {output['output']}")

    logger.info("Saving chat history")
    help.save_chat_history(output["chat_history"], db=db, chat_file=False)
    logger.info("Agent run completed")
    
    return {
        "output": output['output'],
        "emotionality": output['emotional_response'].get_emotional_state()
    }