import json
import logging
import os
from typing import Any, Dict, List, Union

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.graph import END, StateGraph
from typing import Annotated, TypedDict
from langchain_core.agents import AgentAction, AgentFinish
from langgraph.graph.message import add_messages
from emotional_model import EmotionalResponse, PadValues

from agent_tools import get_tools

# Set up logging
logger = logging.getLogger(__name__)

# Load templates and set up environment variables
with open("./json/prompts.json", "r") as f:
    templates = json.load(f)

# Loads langsmith API key for tracking and testing
with open("./.secrets/key2", "r") as f:
    langsmith = f.read().strip()

# Set up environment variables for LangChain
os.environ.update(
    {
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": langsmith,
        "LANGCHAIN_PROJECT": "plant",
    }
)

class PlantState(TypedDict):
    plant_type: str
    messages: Annotated[List[BaseMessage], add_messages]
    agent_out: Union[AgentAction, AgentFinish, None]
    pad_before: PadValues
    emotional_model: EmotionalResponse
    is_last_step: bool

# Set up tools, LLM, and agent
tools = get_tools()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# Create the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sentient {plant_type}. Your responses should reflect your current state and environment without explicitly mentioning technical terms that you will receive or percentages from the sensors. Keep your responses brief and natural, focusing on your needs and observations as a plant. Use the available tools to address your needs or improve your condition."),
    ("system", "Your emotional state (PAD values): {emotionality}"),
    ("system", "Your emotional episodes: {current_episodes}"),
    MessagesPlaceholder(variable_name="messages"),
])

# Define the state modifier function
def input_modifier(state: PlantState) -> PlantState:
    emotional_model = state["emotional_model"]
    if emotional_model is None:
        logger.warning("Emotional model is None in state_modifier")
        emotionality = "Unknown"
        current_episodes = "None"
    else:
        emotionality = emotional_model.get_pad()
        episodes = emotional_model.get_episodes()
        current_episodes = " ".join([f"{episode['stimulus']} ({episode['intensity']})" for episode in episodes])

    return prompt.invoke({
        "plant_type": state.get("plant_type", "unknown"),
        "emotionality": emotionality,
        "current_episodes": current_episodes,
        "messages": state["messages"],
    })

# Function to preview the prompt
def preview_prompt(state: PlantState) -> str:
    messages = input_modifier(state)
    
    def format_message(msg):
        if isinstance(msg, BaseMessage):
            return f"{msg.type}: {msg.content}"
        elif isinstance(msg, tuple):
            return f"{msg[0]}: {msg[1]}"
        else:
            return str(msg)
    
    return "\n".join([format_message(msg) for msg in messages])
# Create the React agent with the state modifier
react_agent = create_react_agent(model=llm, tools=tools, state_modifier=state_modifier)

def appraise(state: PlantState) -> PlantState:
    logger.info("Performing appraisal")

    if state["emotional_model"] is not None:
        if state["agent_out"] is None:
            logger.info("performing appraisal on input text")
            input_text = state["messages"][-1].content
            state["emotional_model"].appraise(input_text)
            return {"pad_before": state["emotional_model"].get_pad()}
        else:
            logger.info("performing appraisal on agent output")
            input_text = state["agent_out"]["output"]
            state["emotional_model"].appraise(input_text)
            return state
    else:
        logger.warning("Emotional model is None, skipping appraisal")
        return state


def agent_run(state: PlantState) -> PlantState:
    logger.info("Running agent")
    response = react_agent.invoke(state)
    logger.debug(f"Agent response: {response}")  # Log the full response for debugging
    
    if isinstance(response, dict) and "messages" in response:
        new_messages = response["messages"]
        if new_messages and isinstance(new_messages[-1], AIMessage):
            new_message = new_messages[-1]
        else:
            new_message = AIMessage(content="I couldn't generate a proper response.")
    else:
        new_message = AIMessage(content="Unexpected response format from the agent.")
    
    updated_messages = state["messages"] + [new_message]
    return {
        "agent_out": {"output": new_message.content},
        "messages": updated_messages,
    }

def create_agent_workflow():
    workflow = StateGraph(PlantState)

    workflow.add_node("appraise", appraise)
    workflow.add_node("agent", agent_run)
    workflow.add_node("second_appraise", appraise)
    
    workflow.set_entry_point("appraise")
    workflow.add_edge("appraise", "agent")
    workflow.add_edge("agent", "second_appraise")
    workflow.add_edge("second_appraise", END)
    return workflow.compile()

app = create_agent_workflow()


def run_agent(
    chat_history: List[Union[BaseMessage, tuple]] = [],
    current_message: Union[BaseMessage, tuple] = None,
    plant_type: str = "",
    call_count: int = 0,
    emotional_model: EmotionalResponse = None,
) -> Dict[str, Any]:
    logger.info(f"Starting agent run. Call count: {call_count}")

    if emotional_model is None:
        logger.warning("EmotionalResponse is None, initializing with default values")
        emotional_model = EmotionalResponse()

    if current_message:
        if isinstance(current_message, tuple):
            current_message = HumanMessage(content=current_message[1])
        chat_history.append(current_message)

    initial_state = PlantState(
        messages=chat_history,
        plant_type=plant_type,
        agent_out=None,
        pad_before=None,
        emotional_model=emotional_model,
        is_last_step=False,
    )

    # Preview the prompt before running the agent
    prompt_preview = preview_prompt(initial_state)
    logger.info(f"Prompt preview:\n{prompt_preview}")

    config = {"configurable": {"thread_id": call_count}}
    # Run the agent
    output = app.invoke(input=initial_state, config=config)

    final_message = output["agent_out"]["output"] if output.get("agent_out") else "I'm not sure what I just did."
    pad_before = output.get("pad_before")
    logger.info(f"Agent run completed. Final message: {final_message}")
    
    return {
        "pad_before": pad_before,
        "output": final_message,
    }
