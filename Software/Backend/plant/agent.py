import json
import logging
import os
from typing import Any, Dict

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from typing import Annotated, List, TypedDict, Union, Tuple
from langchain_core.agents import AgentAction, AgentFinish
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from emotional_model import EmotionalResponse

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
os.environ.update({
    "LANGCHAIN_TRACING_V2": "true",
    "LANGCHAIN_API_KEY": langsmith,
    "LANGCHAIN_PROJECT": "plant",
})


class PlantState(TypedDict):
    chat_history: Annotated[List[BaseMessage], add_messages] # what happened recently in message format
    plant_type: str
    current_message: BaseMessage # the current message
    agent_out: Union[AgentAction, AgentFinish, None] # The output of the agent
    intermediate_steps: List[Tuple[AgentAction, str]] # The intermediate steps used by the agent to remember steps
    emotional_model: EmotionalResponse # The emotional model


# Set up tools, LLM, and agent
tools = get_tools()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

prompts = ChatPromptTemplate.from_messages([
    (templates["system"]),
    ("system", "pad values of the current emotional state: {emotionality}"),
    ("system", "Response mood: {current_episodes}"),
    MessagesPlaceholder(variable_name="chat_history"),
    MessagesPlaceholder(variable_name="current_input"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])



# Create the React agent using the prebuilt component
react_agent = create_react_agent(
    model=llm,
    tools=tools,
    messages_modifier=prompts
    )


def appraise(state: PlantState) -> PlantState:
    logger.info("Performing appraisal")

    input_text = state['input_text']["output"] if state['agent_out'] is None else state['agent_out']['output']

    if state['emotional_model'] is not None:
        state['emotional_model'].appraise(input_text)
        return {
            "current_episodes": state['emotional_model'].get_episodes() ,
        }
    else:
        logger.warning("Emotional model is None, skipping appraisal")
        return 

def agent_run(state: PlantState) -> PlantState:
    logger.info("Running agent")
    current_episodes = state["emotional_model"].get_episodes()
    descriptions = []
    for episode in current_episodes:
        descriptions.append(state["emotional_model"].get_episode_description(episode))
    full_input = {
        "plant_type": state["plant_type"],
        "chat_history": ["chat_history"],
        "emotionality": state["emotional_model"].get_pad(),
        "current_episodes": descriptions,
    }
    
    response = react_agent.invoke(full_input)
    new_message = AIMessage(content=response["output"])
    state["chat_history"] = state["chat_history"] + [new_message]
    return {
        "chat_history": state["chat_history"] + [new_message],
        "intermediate_steps": response,
    }
    
# Create a checkpointer for persisting state
checkpointer = MemorySaver()

    
def create_agent_workflow():
    workflow = StateGraph(PlantState)

    workflow.add_node("appraise", appraise)
    workflow.add_node("agent", agent_run)
    workflow.add_node("second_appraisal", appraise)

    workflow.set_entry_point("appraise")
    workflow.add_edge("appraise", "agent")
    workflow.add_edge("agent", "second_appraisal")
    workflow.add_edge("second_appraisal", END)
    return workflow.compile(checkpointer=checkpointer)

app = create_agent_workflow()

def run_agent(
    chat_history: List[BaseMessage] = [],
    current_message: BaseMessage = None,
    call_count: int = 0,
    emotional_model: EmotionalResponse = None,
) -> Dict[str, Any]:
    logger.info(f"Starting agent run. Call count: {call_count}")

    if emotional_model is None:
        logger.warning("EmotionalResponse is None, initializing with default values")
        emotional_model = EmotionalResponse()

    
    
    initial_state = PlantState(
        chat_history=chat_history,
        plant_type="great basil",  
        agent_out=None,
        intermediate_steps=[],
        emotional_model=emotional_model,

    )
    config = {"configurable": {"thread_id": f"thread-{call_count}"}}  # noqa: F841
    
    # Run the agent
    output = app.invoke(initial_state)
    # Get the final message
    final_message = output.get("agent_out", {}).get("output", "")
    if not final_message:
        final_message = "I'm not sure how to respond to that. Could you please rephrase or ask something else?"

    final_emotionality = output["emotional_model"].get_focused_emotional_state()
    
    logger.info(f"Agent run completed. Final message: {final_message}")

    return {
        "output": final_message,
        "emotionality": final_emotionality,
    }