import json
import logging
import os
from typing import Any, Dict, List, Union

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langgraph.graph import END, StateGraph
from typing import Annotated, TypedDict
from langchain_core.agents import AgentAction, AgentFinish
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
    plant_type: str
    user_or_environment_input: BaseMessage
    messages: Annotated[List[BaseMessage], add_messages]

    pad_before: PadValues
    emotional_model: EmotionalResponse
    first_appraisal: bool
    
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
    
    
# def final_message_condition(state: PlantState):
#     pass

# Set up tools, LLM, and agent
tools = get_tools()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

llm_with_tools = llm.bind_tools(tools)

# Create the prompt template
agent_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a sentient {plant_type}. Your responses should reflect your current state and environment without explicitly mentioning technical terms that you will receive or percentages from the sensors. Keep your responses brief and natural, focusing on your needs and observations as a plant. Use the available tools to address your needs or improve your condition."),
    ("system", "Your emotional state (PAD values): {emotionality}"),
    ("system", "Your emotional episodes: {current_episodes}"),
    MessagesPlaceholder(variable_name="messages"),
    ("system", "This is the question by the environment or user, focus on answering this: {current_input}"),
])

# final_prompt_template = ChatPromptTemplate.from_messages([
#     ("system", "You are a sentient {plant_type}. Your responses should reflect your current state and environment without explicitly mentioning technical terms that you will receive or percentages from the sensors. Keep your responses brief and natural, focusing on your needs and observations as a plant. Use the available tools to address your needs or improve your condition."),
#     ("system", "Your emotional state (PAD values): {emotionality}"),
#     ("system", "Your emotional episodes: {current_episodes}"),
#     MessagesPlaceholder(variable_name="messages"),
#     ("system", "Using the information provided, please provide a response to input input.{user_input} allow the emotionality to play a role in your response."),
# ])

def appraise(state: PlantState) -> PlantState:
    logger.info("Performing appraisal")
    if state["first_appraisal"]:
        logger.info("First appraisal")
        state["first_appraisal"] = False
        input_text = state["user_or_environment_input"].content
        state["emotional_model"].appraise(input_text)
        return {"pad_before": state["emotional_model"].get_pad()}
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
        "current_input": state["user_or_environment_input"].content,
    })
    return {"messages": llm_with_tools.invoke(finalized_prompt)}


# def final_output(state: PlantState) -> PlantState:
#     logger.info("Final output")
#     final_prompt = final_prompt_template.invoke({
#         "plant_type": state["plant_type"],
#         "emotionality": state["emotional_model"].get_pad(),
#         "current_episodes": state["emotional_model"].get_episodes(),
#         "messages": state["messages"],
#         "user_input": state["user_or_environment_input"].content,
#     })
#     return {"agent_out": llm.invoke(final_prompt)}

def create_agent_workflow():
    workflow = StateGraph(PlantState)

    workflow.add_node("appraise", appraise)
    workflow.add_node("reasoner", reasoner)
    workflow.add_node("tools", ToolNode(tools=tools))
    # workflow.add_node("final_output", final_output)
    workflow.add_node("second_appraise", appraise)
    workflow.set_entry_point("appraise")
    workflow.add_conditional_edges(
        "reasoner",
        tools_condition,
    )
    workflow.add_edge("tools", "reasoner")
    workflow.add_edge("appraise", "reasoner")

    # workflow.add_edge("second_appraise","final_output")
    workflow.add_edge("second_appraise", END)
    
    return workflow.compile()

app = create_agent_workflow()
# display(Image(app.get_graph(xray=True).draw_mermaid_png()))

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
    chat_history = chat_history + [current_message]
    
    initial_state = PlantState(
        user_or_environment_input= current_message,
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
        "output": final_message,
    }
