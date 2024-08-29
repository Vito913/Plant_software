import json
import logging
from typing import Annotated, Any, Dict, List, TypedDict, Union, Tuple
import os

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.agents import AgentAction, AgentFinish
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage

import helper as help
from agent_tools import get_tools
from emotional_model import EmotionalResponse

logger = logging.getLogger(__name__)

# Load templates and set up environment variables
with open("./json/prompts.json", "r") as f:
    templates = json.load(f)

with open("./.secrets/key2", "r") as f:
    langsmith = f.read().strip()

os.environ.update(
    {
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": langsmith,
        "LANGCHAIN_PROJECT": "plant",
    }
)

MEMORY_KEY = "chat_history"


class PlantState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    plant_type: str
    emotionality: Dict[str, Any]
    agent_out: Union[AgentAction, AgentFinish, None]
    emotional_response: EmotionalResponse
    user_input: str
    environment_input: str
    chat_history: List[Dict[str, str]]
    intermediate_steps: List[Tuple[str, str]]
    message_user_count: int
    recent_interactions: List[Dict[str, Any]]
    summarized_history: str


# Set up tools, LLM, and agent
tools = get_tools()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

agent_prompt = ChatPromptTemplate.from_messages(
    [
        (templates["system"]),
        (templates["emotionality"]),
        MessagesPlaceholder(variable_name=MEMORY_KEY),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

agent = create_openai_tools_agent(llm, tools, prompt=agent_prompt)
execute_emo = AgentExecutor(agent=agent, tools=tools, verbose=True)


def process_input(state: PlantState) -> PlantState:
    logger.info("Processing input")
    last_message = state["messages"][-1] if state["messages"] else None
    input_text = last_message.content if isinstance(last_message, BaseMessage) else ""

    updated_state = state.copy()
    updated_state = state["emotional_response"].appraise(
        {"input_text": input_text, **updated_state}
    )
    return updated_state


def chatbot_interaction(state: PlantState) -> Dict[str, Any]:
    logger.info("Chatbot interaction")
    emotionality = state["emotional_response"].get_focused_emotional_state()

    full_input = {
        "messages": state["messages"],
        "plant_type": state["plant_type"],
        "emotionality": json.dumps(emotionality),
        "input": state["user_input"] or state["environment_input"],
        MEMORY_KEY: state.get("chat_history", []),
    }

    response = execute_emo.invoke(full_input)

    output_content = str(response["output"]) if response["output"] is not None else ""
    new_message = SystemMessage(content=output_content)

    return {
        "messages": state["messages"] + [new_message],
        "agent_out": response,
        "intermediate_steps": state.get("intermediate_steps", [])
        + [("Chatbot", output_content)],
    }


def evaluate_output(state: PlantState) -> PlantState:
    logger.info("Evaluating output")
    last_message = state["messages"][-1] if state["messages"] else None
    output_content = (
        last_message.content if isinstance(last_message, SystemMessage) else ""
    )

    evaluation_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Evaluate the quality and completeness of the following output:",
            ),
            (
                "human",
                "{output}\n\nIs this output satisfactory? Respond with 'SATISFACTORY' or 'NEEDS_IMPROVEMENT'.",
            ),
        ]
    )

    evaluation_result = llm.invoke(evaluation_prompt.format(output=output_content))

    state["evaluation_result"] = {
        "status": "SATISFACTORY"
        if "SATISFACTORY" in evaluation_result.content
        else "NEEDS_IMPROVEMENT"
    }
    return state


def should_continue_interaction(state: PlantState) -> str:
    return (
        "chatbot_interaction"
        if state["evaluation_result"]["status"] == "NEEDS_IMPROVEMENT"
        else "evaluate_plant"
    )


def evaluate_plant(state: PlantState) -> PlantState:
    logger.info("Evaluating plant state")

    # Get the get_sensor_data tool
    get_sensor_data_tool = next(
        (tool for tool in tools if tool.name == "sensor_information_get"), None
    )

    if get_sensor_data_tool:
        # Use the tool to get sensor data
        sensor_data = get_sensor_data_tool.invoke(
            {"plant_id": 1}
        )  # Assuming plant_id is 1
    else:
        logger.error("sensor_information_get tool not found")
        sensor_data = {}

    context = f"History: {state['summarized_history']}\nRecent: {state['recent_interactions'][-5:]}"

    evaluation_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Evaluate if the plant owner needs to be notified based on the following information:",
            ),
            (
                "human",
                "Sensor Data: {sensor_data}\nEmotional State: {emotional_state}\nContext: {context}\n\nShould a message be sent? Respond in JSON format: {{'should_message': true/false, 'message': 'Your message here or null'}}",
            ),
        ]
    )

    evaluation_result = llm.invoke(
        evaluation_prompt.format(
            sensor_data=json.dumps(sensor_data),
            emotional_state=json.dumps(state["emotionality"]),
            context=context,
        )
    )

    try:
        state["evaluation_result"] = json.loads(evaluation_result.content)
    except json.JSONDecodeError:
        state["evaluation_result"] = {"should_message": False, "message": None}

    return state


def should_message_user(state: PlantState) -> str:
    return (
        "message_user"
        if state["evaluation_result"].get("should_message", False)
        else "end"
    )


def message_user(state: PlantState) -> Dict[str, Any]:
    logger.info("Messaging user")
    message_tool = next((tool for tool in tools if tool.name == "message_user"), None)

    if not message_tool:
        logger.error("message_user tool not found")
        return {
            "agent_out": AgentFinish(
                return_values={"output": "Failed to send message: Tool not found"},
                log="Tool not found",
            ),
            "message_user_count": state.get("message_user_count", 0),
        }

    message = state["evaluation_result"].get("message", "Check on your plant")

    try:
        tool_response = message_tool.invoke(message)
        return {
            "agent_out": AgentFinish(
                return_values={"output": f"Message sent: {message}"},
                log=f"Tool response: {tool_response}",
            ),
            "message_user_count": state.get("message_user_count", 0) + 1,
        }
    except Exception as e:
        logger.error(f"Error using message_user tool: {str(e)}")
        return {
            "agent_out": AgentFinish(
                return_values={"output": f"Failed to send message: {str(e)}"},
                log=str(e),
            ),
            "message_user_count": state.get("message_user_count", 0),
        }


# Define and compile the graph
graph = StateGraph(PlantState)

graph.add_node("process_input", process_input)
graph.add_node("chatbot_interaction", chatbot_interaction)
graph.add_node("evaluate_output", evaluate_output)
graph.add_node("evaluate_plant", evaluate_plant)
graph.add_node("message_user", message_user)

graph.set_entry_point("process_input")
graph.add_edge("process_input", "chatbot_interaction")
graph.add_edge("chatbot_interaction", "evaluate_output")
graph.add_conditional_edges(
    "evaluate_output",
    should_continue_interaction,
    {
        "chatbot_interaction": "chatbot_interaction",
        "evaluate_plant": "evaluate_plant",
    },
)
graph.add_conditional_edges(
    "evaluate_plant",
    should_message_user,
    {
        "message_user": "message_user",
        "end": END,
    },
)
graph.add_edge("message_user", END)

app = graph.compile()


def run_agent(shared_dict, db, call_count):
    logger.info(f"Starting agent run. Call count: {call_count}")
    plant_id = 1  # Assuming plant_id is 1

    recent_interactions, summarized_history = help.load_chat_history(db, plant_id)
    emotional_response = EmotionalResponse(
        initial_pad=help.get_emotionality(db, plant_id),
        decay_rate=0.1,
        emotional_stability=0.5,
    )

    content, author = help.combine_flags(shared_dict=shared_dict, llm=llm)
    content = content if isinstance(content, str) else str(content)

    initial_message = (
        HumanMessage(content=content) if author == 1 else SystemMessage(content=content)
    )

    initial_state = PlantState(
        messages=[initial_message],
        plant_type="great basil",
        emotionality=emotional_response.get_focused_emotional_state(),
        agent_out=None,
        emotional_response=emotional_response,
        user_input=content if author == 1 else "",
        environment_input=content if author != 1 else "",
        chat_history=[],
        intermediate_steps=[],
        message_user_count=0,
        recent_interactions=recent_interactions,
        summarized_history=summarized_history,
    )

    output = app.invoke(initial_state)

    final_message = (
        output["messages"][-1].content
        if output.get("messages")
        else "No output generated"
    )
    final_emotionality = output.get(
        "emotionality", emotional_response.get_focused_emotional_state()
    )

    new_interaction = {
        "time": help.get_time(),
        "content": final_message,
        "emotionality": final_emotionality,
    }

    updated_recent, updated_summary = help.manage_memory(
        output.get("recent_interactions", recent_interactions),
        output.get("summarized_history", summarized_history),
        new_interaction,
        llm,
    )
    help.save_chat_history(updated_recent, updated_summary, db, plant_id)

    logger.info("Agent run completed")

    return {
        "output": final_message,
        "emotionality": final_emotionality,
    }
