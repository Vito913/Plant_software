import json
import logging
from typing import Any, Dict, Literal
import os

from langchain.agents import create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.agents import AgentAction, AgentFinish
from langchain.agents import AgentExecutor
from langgraph.graph import END, StateGraph
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode
# from langgraph.checkpoint.memory import MemorySaver

import helper as help
from agent_tools import get_tools
from database import Database
from plant_state import PlantState
from emotional_model import EmotionalResponse

logger = logging.getLogger(__name__)

# Load templates and set up environment variables
with open("./json/prompts.json", "r") as f:
    templates = json.load(f)

# Loads langsmith API key for tracking and testing
with open("./.secrets/key2", "r") as f:
    langsmith = f.read().strip()

os.environ.update({
    "LANGCHAIN_TRACING_V2": "true",
    "LANGCHAIN_API_KEY": langsmith,
    "LANGCHAIN_PROJECT": "plant",
})

# Set up tools, LLM, and agent
tools = get_tools()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

agent_prompt = ChatPromptTemplate.from_messages([
    (templates["system"]), # Used the prompt found in the prompts.json file
    ("system", "values of the current emotional state: {emotionality}"), # emotionality
    ("system", "Response mood: {current_episodes}"),
    MessagesPlaceholder(variable_name="chat_history"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_tools_agent(llm, tools, prompt=agent_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools)

def appraise(state: PlantState) -> PlantState:
    logger.info("Performing appraisal")

    input_text = state['input_text'] if state['agent_out'] is None else state['agent_out']['output']

    if state['emotional_model'] is not None:
        logger.info("performing appraisal with emotional model")
        # get text from chat history
        return {
            "emotional_model": state['emotional_model'].appraise(state["chat_history"], input_text),
            "current_episodes": state['emotional_model'].get_episodes(),
            "emotionality": state['emotional_model'].get_focused_emotional_state()['current_pad']
        }
    else:
        logger.warning("Emotional model is None, skipping appraisal")
        return {
            "current_episodes": [],
            "emotionality": {'pleasure': 0, 'arousal': 0, 'dominance': 0}
        }

def agent_run(state: PlantState) -> Dict[str, Any]:
    logger.info("Running agent")

    if state["input_type"] == "human":
        new_message = HumanMessage(content=state["input_text"])
    else:  # environment
        new_message = SystemMessage(content=f"Environmental Input: {state['input_text']}")

    chat_history = state["chat_history"] + [new_message]

    full_input = {
        "plant_type": state["plant_type"],
        "chat_history": chat_history,
        "emotionality": json.dumps(state["emotionality"]),
        "current_episodes": state["current_episodes"],
        "context": state["context"],
        "input": state["input_text"],
    }
    response = agent_executor.invoke(full_input)
    new_message = SystemMessage(content=str(response["output"]) if response["output"] is not None else "")
    return {
        "messages": chat_history + [new_message],
        "agent_out": response,  # Store the entire response
        "intermediate_steps": state.get("intermediate_steps", []) + [response],
        "step_count": state.get("step_count", 0) + 1,
    }
tool_node = ToolNode(tools)

def should_continue(state: PlantState) -> Literal["tool_execution", "appraise", "agent_run", "evaluate_response"]:
    MAX_STEPS = 5
    if state.get("step_count", 0) >= MAX_STEPS:
        return "evaluate_response"
    
    if isinstance(state["agent_out"], dict):
        output = state["agent_out"].get("output", "")
        if "TASK_COMPLETE" in output:

            state["agent_out"]["output"] = output.replace("TASK_COMPLETE", "").strip()
            return "evaluate_response"
    
    if isinstance(state["agent_out"], AgentAction):
        return "tool_execution"
    elif isinstance(state["agent_out"], AgentFinish):
        return "evaluate_response"
    else:
        return "agent_run"

def evaluate_response(state: PlantState) -> PlantState:
    logger.info("Evaluating agent response")
    
    if isinstance(state["agent_out"], dict) and "output" in state["agent_out"]:
        response = state["agent_out"]["output"]
    else:
        logger.warning("Unexpected agent_out format. Unable to evaluate response.")
        state["response_evaluation"] = "NEEDS_IMPROVEMENT"
        return state

    task_complete = "TASK_COMPLETE" in response

    if task_complete:
        state["response_evaluation"] = "SATISFACTORY"
        return state

    evaluation_prompt = ChatPromptTemplate.from_messages([
        ("system", "Evaluate the quality and completeness of the following response:"),
        ("system", "{response}\n\nIs this response satisfactory and complete? Respond with 'SATISFACTORY' or 'NEEDS_IMPROVEMENT'."),
    ])
    
    evaluation = llm.invoke(evaluation_prompt.format(response=response))
    
    state["response_evaluation"] = "SATISFACTORY" if "SATISFACTORY" in evaluation.content else "NEEDS_IMPROVEMENT"
    return state

def should_finalize(state: PlantState) -> Literal["agent_run", "end"]:
    return "end" if state["response_evaluation"] == "SATISFACTORY" else "agent_run"

# Define and compile the graph
graph = StateGraph(PlantState)

graph.add_node("appraise", appraise)
graph.add_node("agent_run", agent_run)
graph.add_node("tool_execution", tool_node)
graph.add_node("evaluate_response", evaluate_response)

graph.set_entry_point("appraise")
graph.add_edge("appraise", "agent_run")
graph.add_conditional_edges(
    "agent_run",
    should_continue,
    {
        "tool_execution": "tool_execution",
        "agent_run": "agent_run",
        "appraise": "appraise",
        "evaluate_response": "evaluate_response",
    },
)
graph.add_edge("tool_execution", "agent_run")
graph.add_conditional_edges(
    "evaluate_response",
    should_finalize,
    {
        "agent_run": "agent_run",
        "end": END,
    },
)

app = graph.compile()

def run_agent(
    shared_dict: dict = {},
    db: Database = None,
    call_count: int = 0,
    current_emotionality: EmotionalResponse = None,
) -> Dict[str, Any]:
    logger.info(f"Starting agent run. Call count: {call_count}")
    if current_emotionality is None:
        logger.warning("EmotionalResponse is None, initializing with default values")
        current_emotionality = EmotionalResponse()
    if call_count == 0:
        latest_emotionality = {
            "pleasure": 0,
            "arousal": 0,
            "dominance": 0
        }
    else: 
        latest_emotionality = current_emotionality.get_focused_emotional_state()["current_pad"]

    current_emotionality.update_current_pad(latest_emotionality)
    
    pad_values = current_emotionality.get_focused_emotional_state().get('current_pad', {'pleasure': 0, 'arousal': 0, 'dominance': 0})
    content = shared_dict.get('content', '')
    input_type = shared_dict.get('input_type', 'human')
    recent_interactions, summarized_history = help.load_chat_history(db, 1)  # Assuming plant_id is 1
    context = help.prepare_agent_input(recent_interactions, summarized_history)
    
    # Add the new input to the messages
    new_message = {"role": "user" if input_type == "human" else "system", "content": content}
    messages = recent_interactions + [new_message]
    
    initial_state = PlantState(
        messages=messages,
        plant_type="great basil",  
        current_episodes=current_emotionality.get_episodes(),
        agent_out=None,
        intermediate_steps=[],
        input_type=input_type,
        input_text=content,
        tool_state={},
        context=context,
        emotional_model=current_emotionality,
        emotionality=pad_values,
        step_count=0,  
    )

    output = app.invoke(initial_state)

    final_message = output.get("agent_out", {}).get("output", "")
    if not final_message:
        final_message = "I'm not sure how to respond to that. Could you please rephrase or ask something else?"

    final_emotionality = output["emotional_model"].get_focused_emotional_state()

    # Save the updated emotionality to the database
    help.set_emotionality(db, 1, final_emotionality['current_pad'])  # Assuming plant_id is 1

    logger.info(f"Agent run completed. Final message: {final_message}")

    return {
        "output": final_message,
        "emotionality": final_emotionality,
    }