"""
This module defines the PlantAgent class and associated state 
types for simulating a sentient plant agent with reasoning and emotional capabilities.
Classes:
    BasePlantState (TypedDict): A base state for the plant agent containing plant type and messages.
    EmotionalPlantState (BasePlantState): An extended state 
    that includes emotional model and appraisal information.
    PlantAgent: A class representing a plant agent with reasoning and emotional capabilities.
Functions:
    __init__: Initializes the PlantAgent with specified parameters.
    _get_state_class: Returns the appropriate state class based on agent capabilities.
    _create_prompt_template: Creates a dynamic prompt template based on agent capabilities.
    reasoner: Core reasoning functionality for the agent.
    appraise: Performs emotional appraisal if enabled.
    _create_agent_workflow: Creates a workflow graph based on agent capabilities.
    run: Runs the agent with the appropriate state and 
    returns the final message and PAD values if applicable.
    logger: Logger instance for logging information."""
import logging

from typing import Annotated, TypedDict, Callable

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.graph import CompiledGraph

from langgraph.prebuilt import ToolNode, tools_condition
from database.chroma_manager import ChromaManager
from agent.agent_tools import get_tools, basic_tools, tool_manager
from agent.emotional_model import EmotionalResponse, PadValues
from agent.agent_types import AgentCapabilities, AgentType
logger = logging.getLogger(__name__)


# Base state with required fields
class BasePlantState(TypedDict):
    """
    BasePlantState is a TypedDict used as a base for agent states.

    Attributes:
        plant_type (str): The type of the plant.
        messages (list[BaseMessage]): A list of messages, annotated with add_messages.
    """
    plant_type: str
    messages: Annotated[list[BaseMessage], add_messages]


# Extended state for emotional capabilities
class EmotionalPlantState(BasePlantState):
    """more advanced state based on emotional capabilities"""
    pad_before: PadValues
    emotional_model: EmotionalResponse
    first_appraisal: bool


# Union type for state handling
PlantState = BasePlantState | EmotionalPlantState


class PlantAgent:
    """Defines a plant agent with reasoning and emotional capabilities"""
    def __init__(
        self,
        plant_type: str,
        llm: ChatOpenAI,
        plant_id: int,
        capabilities: AgentCapabilities | None,
        emotional_model: EmotionalResponse | None,
        chroma_manager: ChromaManager | None,
        tools: list[Callable] | None = None,
    ):
        self.plant_type = plant_type
        self.plant_id = plant_id
        self.llm = llm
        self.capabilities = capabilities or AgentCapabilities(
            input_type="raw",
            pad_values=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            available_tools=basic_tools(),
            agent_type=AgentType.SENSOR_RAW,
        )
        self.emotional_model = emotional_model
        self.chroma_manager = chroma_manager
        self.call_count = 0

        # Update emotional model in tool manager if needed
        if self.capabilities.agent_type in [AgentType.COMPLEX, AgentType.PAD_COMPLEX]:

            tool_manager.emotional_model = emotional_model
            tool_manager.llm = llm  # Update LLM instance if needed

        # Initialize tools based on hierarchy
        self.tools = (
            tools
            if tools is not None
            else (
                get_tools()
                if self.capabilities.agent_type
                in [AgentType.COMPLEX, AgentType.PAD_COMPLEX]
                else basic_tools()
            )
        )

        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        # Initialize workflow and prompt template
        self.app = self._create_agent_workflow()
        self.agent_prompt_template = self._create_prompt_template()

    def _get_state_class(self) -> type[PlantState]:
        """Returns appropriate state class based on capabilities"""
        if self.capabilities.pad_values or self.capabilities.pad_text:
            return EmotionalPlantState
        return BasePlantState

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Creates dynamic prompt template based on capabilities"""
        messages = [
            (
                "system",
                """You are a sentient {plant_type}. 
                You will be given sensor information, and you need to respond based on that information.""",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]

        if self.capabilities.input_type == "processed":
            messages.insert(
                1, ("system", "You receive processed sensor data as meaningful flags.")
            )

        if self.capabilities.pad_values:
            messages.insert(
                1, ("system", "Your emotional state (PAD values): {emotionality}")
            )

        if self.capabilities.pad_text:
            messages.insert(
                1, ("system", "Your emotional episodes: {current_episodes}")
            )

        return ChatPromptTemplate.from_messages(messages)

    def reasoner(self, state: PlantState) -> PlantState:
        """Core reasoning functionality"""
        logger.info("Performing reasoning")
        prompt_vars = {
            "plant_type": state["plant_type"],
            "messages": state["messages"],
        }

        if "emotional_model" in state:
            prompt_vars.update(
                {
                    "emotionality": state["emotional_model"].get_pad(),
                    "current_episodes": state["emotional_model"].get_episodes(),
                }
            )

        finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)
        messages = self.llm_with_tools.invoke(finalized_prompt)
        state["messages"].append(messages)
        return state

    def appraise(self, state: EmotionalPlantState) -> EmotionalPlantState:
        """Emotional appraisal if enabled"""
        logger.info("Performing appraisal")
        input_text = str(state["messages"][-1].content)
        state["emotional_model"].appraise(input_text)

        if state["first_appraisal"]:
            state["first_appraisal"] = False
            state["pad_before"] = state["emotional_model"].get_pad()

        return state

    def _create_agent_workflow(self) -> CompiledGraph:
        """Creates workflow graph based on capabilities"""
        workflow = StateGraph(self._get_state_class())

        # Add base reasoning
        workflow.add_node("reasoner", self.reasoner)

        # Add tools if available
        if self.capabilities.available_tools:
            workflow.add_node("tools", ToolNode(tools=get_tools()))
            workflow.add_conditional_edges("reasoner", tools_condition)
            workflow.add_edge("tools", "reasoner")

        # Configure appraisal nodes
        if self.capabilities.appraisal_type in ["post", "both"]:
            workflow.add_node("post_appraise", self.appraise)

        if self.capabilities.appraisal_type == "both":
            workflow.add_node("pre_appraise", self.appraise)
            workflow.set_entry_point("pre_appraise")
            workflow.add_edge("pre_appraise", "reasoner")
        else:
            workflow.set_entry_point("reasoner")

        # Set final edges
        if self.capabilities.appraisal_type in ["post", "both"]:
            workflow.add_edge("reasoner", "post_appraise")
            workflow.add_edge("post_appraise", END)
        else:
            workflow.add_edge("reasoner", END)

        return workflow.compile()

    def run(self, chat_history: list[BaseMessage]) -> dict:
        """Runs agent with appropriate state"""
        logger.info("Starting agent run. Call count: %s",self.call_count)

        state: PlantState = {"messages": chat_history, "plant_type": self.plant_type}

        if (
            self._get_state_class() is EmotionalPlantState
            and self.emotional_model is not None
        ):
            state = EmotionalPlantState(
                messages=chat_history,
                plant_type=self.plant_type,
                pad_before=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
                emotional_model=self.emotional_model,
                first_appraisal=True,
            )

        config = RunnableConfig(
            configurable={"thread_id": f"{self.plant_id}_{self.call_count}"}
        )

        output = self.app.invoke(input=state, config=config)
        self.call_count += 1

        result = {
            "final_message": output.get("messages", [])[-1].content
            if output.get("messages")
            else None
        }

        if self.capabilities.pad_values:
            result["pad_before"] = output.get("pad_before")

        return result
