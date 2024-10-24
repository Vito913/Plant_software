import json
import logging
import os
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langgraph.graph import END, StateGraph
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from emotional_model import EmotionalResponse, PadValues
# from IPython.display import Image, display

from langgraph.prebuilt import ToolNode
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
    plant_type: str # The type of plant
    messages: Annotated[List[BaseMessage], add_messages] # Chat history
    pad_before: PadValues # The PAD values before last appraisal
    emotional_model: EmotionalResponse # The emotional model
    first_appraisal: bool # Whether this is the first appraisal or not
    memory_about: str
    memory_emotions: list[PadValues]
    
    
def tools_condition(state: PlantState):
    if isinstance(state, list):
        ai_message = state[-1]
    elif isinstance(state, dict) and (messages := state.get("messages", [])):
        ai_message = messages[-1]
    elif messages := getattr(state, "messages", []):
        ai_message = messages[-1]
    else:
        raise ValueError(f"No messages found in input state to tool_edge: {state}")
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "second_appraise"
    

# Set up tools, LLM, and agent
tools = get_tools()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# Bind the tools to the LLM
llm_with_tools = llm.bind_tools(tools)

# Create the prompt template
agent_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a sentient {plant_type}. Your responses should reflect your current state and environment without explicitly mentioning technical terms that you will receive or percentages from the sensors. Keep your responses brief and natural, focusing on your needs and observations as a plant. Use the available tools to address your needs or improve your condition."),
    ("system", "Your emotional state (PAD values): {emotionality}"),
    ("system", "Your emotional episodes: {current_episodes}"),
    MessagesPlaceholder(variable_name="messages"),
])


def appraise(state: PlantState) -> PlantState:
    logger.info("Performing appraisal")
    if state["first_appraisal"]:
        logger.info("First appraisal")
        input_text = state["messages"][-1].content
        state["emotional_model"].appraise(input_text)
        return {"pad_before": state["emotional_model"].get_pad(), "first_appraisal": False}
    else:
        logger.info("Second appraisal")
        input_text = state["messages"][-1].content
        state["emotional_model"].appraise(input_text)
        return state

def reasoner(state: PlantState) -> PlantState:
    logger.info("performing reasoning on input")
    finalized_prompt =agent_prompt_template.invoke({
        "plant_type": state["plant_type"],
        "emotionality": state["emotional_model"].get_pad(),
        "current_episodes": state["emotional_model"].get_episodes(),
        "messages": state["messages"],
    })
    return {"messages": llm_with_tools.invoke(finalized_prompt)}



def create_agent_workflow():
    workflow = StateGraph(PlantState)

    workflow.add_node("appraise", appraise)
    workflow.add_node("reasoner", reasoner)
    workflow.add_node("tools", ToolNode(tools=tools))
    workflow.add_node("second_appraise", appraise)
    workflow.add_conditional_edges(
        "reasoner",
        tools_condition,
    )
    workflow.set_entry_point("appraise")
    workflow.add_edge("tools", "reasoner")
    workflow.add_edge("appraise", "reasoner")
    workflow.add_edge("second_appraise", END)
    
    return workflow.compile()

app = create_agent_workflow()

def run_agent(
    chat_history: List[BaseMessage] = [],
    plant_type: str = "",
    call_count: int = 0,
    emotional_model: EmotionalResponse = None,
) -> Dict[str, Any]:
    logger.info(f"Starting agent run. Call count: {call_count}")

    if emotional_model is None:
        logger.warning("EmotionalResponse is None, initializing with default values")
        emotional_model = EmotionalResponse()
    
    initial_state = PlantState(
        messages=chat_history,
        plant_type=plant_type,
        pad_before=None,
        emotional_model=emotional_model,
        first_appraisal=True,
    )
    config = {"configurable": {"thread_id": call_count}}
    # Run the agent
    output = app.invoke(input=initial_state, config=config)

    final_message = output.get("messages")[-1].content
    logger.info(f"Final message: {final_message}")
    pad_before = output.get("pad_before")
    logger.info(f"Agent run completed. Final message: {final_message}")
    
    return {
        "pad_before": pad_before,
        "final_message": final_message,
    }
