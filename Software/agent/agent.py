"""
This module defines the PlantAgent class and associated state 
types for simulating a sentient plant agent with reasoning and emotional capabilities.
Classes:
    BasePlantState (TypedDict): A base state for the plant agent containing plant type and messages 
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

from typing import Annotated, Any, Callable, TypedDict, Union

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.graph import CompiledGraph

from langgraph.prebuilt import ToolNode, tools_condition

from agent.agent_types import AgentCapabilities, AgentType, AgentConfig, PadValues
from agent.emotional_model import EmotionalResponse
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
class EmotionalPlantState(TypedDict):
    """Emotional state extending base state"""
    plant_type: str
    messages: Annotated[list[BaseMessage], add_messages]
    pad_before: PadValues
    emotional_model: "EmotionalResponse"
    first_appraisal: bool


PlantState = Union[BasePlantState, EmotionalPlantState]

# Type alias for state handler functions
StateHandler = Callable[[PlantState], PlantState]
class PlantAgent:
    """Defines a plant agent with reasoning and emotional capabilities"""
    def __init__(
        self,
        plant_type: str,
        llm: ChatOpenAI,
        agent_id: int,
        tools: list[Callable],
        capabilities: AgentCapabilities,
        emotional_model: "EmotionalResponse | None" = None,
    ) -> None:
        self.plant_type: str = plant_type
        self.agent_id: int = agent_id
        self.llm: ChatOpenAI = llm
        self.capabilities: AgentCapabilities = capabilities
        self.emotional_model: EmotionalResponse | None = emotional_model
        self.call_count = 0
        self.tools = tools
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.app: CompiledGraph = self._create_agent_workflow()
        self.agent_prompt_template: ChatPromptTemplate = self._create_prompt_template()
        self.state_class: type = self._get_state_class()
        if self.capabilities.pad_values and not self.emotional_model:
            raise ValueError("Emotional model is required for agents with PAD capabilities")

    def reasoner(self, state: PlantState) -> PlantState:
        """Core reasoning functionality"""
        logger.info("Performing reasoning")
        prompt_vars = {
            "plant_type": state["plant_type"],
            "messages": state["messages"],
        }
        if type(state) is EmotionalPlantState:
            if "emotional_model" in state and "pad_before" in state:
                pad_values: PadValues = state["emotional_model"].get_pad()
                prompt_vars.update(
                    {
                        "emotionality": [pad_values["pleasure"], pad_values["arousal"], pad_values["dominance"]],
                        "current_episodes": state["emotional_model"].get_episodes(),
                    }
                )
        try:
            finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)
            messages = self.llm_with_tools.invoke(finalized_prompt)
            state["messages"].append(messages)
        except Exception as e:
            logger.error("Error in reasoning: %s", e)
            raise
        return state       
        
    def appraise(self, state: EmotionalPlantState) -> EmotionalPlantState:
        """Emotional appraisal if enabled"""
        logger.info("Performing appraisal")
        input_text = state["messages"][-1].content
        state["emotional_model"].appraise(str(input_text))

        if state["first_appraisal"]:
            state["first_appraisal"] = False
            state["pad_before"] = state["emotional_model"].get_pad()
        return state


    def run(self, chat_history: list[BaseMessage]) -> dict[str,Any]:
        """Runs agent with appropriate state"""
        logger.info("Starting agent run. Call count: %s",self.call_count)

        state: PlantState = {"messages": chat_history, "plant_type": self.plant_type}

        if (
            self.state_class is EmotionalPlantState
            and self.emotional_model is not None
        ):
            state = EmotionalPlantState(
                messages=chat_history,
                plant_type=self.plant_type,
                pad_before=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
                emotional_model=self.emotional_model,
                first_appraisal=True,
            )
        else:
            state = BasePlantState(messages=chat_history, plant_type=self.plant_type)
            
        config = RunnableConfig(
            configurable={"thread_id": f"{self.agent_id}_{self.call_count}"}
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
    
    def _create_agent_workflow(self) -> CompiledGraph:
        """Creates workflow graph based on capabilities."""
        workflow = StateGraph(self._get_state_class())

        # Add base reasoning
        workflow.add_node("reasoner", self.reasoner)

        # Add tools if available
        if self.tools:
            workflow.add_node("tools", ToolNode(tools=self.tools))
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

    def _get_state_class(self) -> type:
        """Returns appropriate state class based on capabilities"""
        if self.capabilities.pad_values or self.capabilities.pad_text:
            return EmotionalPlantState
        return BasePlantState
    
    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Creates dynamic prompt template based on capabilities"""
        # Base system message
        system_message = """You are a sentient {plant_type}.
        You will be given sensor information, and you need to respond based on that information."""
        
        # Add capability-specific instructions
        if self.capabilities.input_type == "processed":
            system_message += """
            You receive processed sensor data as meaningful flags."""
        
        if self.capabilities.pad_values:
            system_message += """
            Your emotional state (PAD values): {emotionality}"""
            
        if self.capabilities.emotional_episodes:
            system_message += """
            Your emotional episodes: {current_episodes}"""

        return ChatPromptTemplate.from_messages([
            SystemMessage(content=system_message),
            MessagesPlaceholder(variable_name="messages"),
        ])

def get_agent_capabilities(agent_type: AgentType) -> AgentCapabilities:
    """Define agent capabilities based on agent type."""
    capabilities_map = {
        AgentType.SENSOR_RAW: AgentCapabilities(
            input_type="raw",
            pad_values=False,
            pad_text=False,
            appraisal_type="none",
            memory_enabled=False,
            emotional_episodes=False,
            agent_type=AgentType.SENSOR_RAW,
        ),
        AgentType.SENSOR_PROCESSED: AgentCapabilities(
            input_type="processed",
            pad_values=False,
            pad_text=False,
            appraisal_type="none",
            emotional_episodes=False,
            memory_enabled=False,
            agent_type=AgentType.SENSOR_PROCESSED,
        ),
        AgentType.PAD_BASIC: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            appraisal_type="post",
            memory_enabled=False,
            emotional_episodes=False,
            agent_type=AgentType.PAD_BASIC,
        ),
        AgentType.PAD_TEXT: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="post",
            memory_enabled=False,
            agent_type=AgentType.PAD_TEXT,
            emotional_episodes=False,
        ),
        AgentType.COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            agent_type=AgentType.COMPLEX,
            emotional_episodes=True,
        ),
        AgentType.APPRAISE_BEFORE: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=False,
            appraisal_type="both",
            memory_enabled=False,
            emotional_episodes=False,
            agent_type=AgentType.APPRAISE_BEFORE,
        ),
        AgentType.APPRAISE_BEFORE_TEXT_PAD: AgentCapabilities(
            input_type="processed",
            pad_text=True,
            pad_values=False,
            appraisal_type="both",
            memory_enabled=False,
            emotional_episodes=False,
            agent_type=AgentType.APPRAISE_BEFORE_TEXT_PAD,
        ),
        AgentType.PAD_COMPLEX: AgentCapabilities(
            input_type="processed",
            pad_values=True,
            pad_text=True,
            appraisal_type="both",
            memory_enabled=True,
            emotional_episodes=True,
            agent_type=AgentType.PAD_COMPLEX,
        ),
    }
    return capabilities_map[agent_type]


def create_agent(config: AgentConfig) -> PlantAgent:
    """Creates progressively capable agents based on configuration"""
    base_params: dict[str, Any] = {
        "plant_type": config.plant_type,
        "llm": config.llm,
        "agent_id": config.agent_id,
        "tools": config.tools,
        "capabilities": config.capabilities,
        "emotional_model": config.emotional_model,
    }

    match config.capabilities.agent_type:
        case AgentType.SENSOR_RAW:
            return PlantAgent(**base_params)

        case AgentType.SENSOR_PROCESSED:
            if config.capabilities.input_type != "processed":
                raise ValueError("Processed input capability required")
            return PlantAgent(**base_params)

        case AgentType.PAD_BASIC:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.emotional_model,
                ]
            ):
                raise ValueError("PAD values and emotional model required")
            return PlantAgent(**base_params)

        case AgentType.PAD_TEXT:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.pad_text,
                    config.emotional_model,
                ]
            ):
                raise ValueError("PAD text capabilities required")
            return PlantAgent(**base_params)

        case AgentType.COMPLEX:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.pad_text,
                    config.capabilities.memory_enabled,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Complex agent requires all capabilities")
            return PlantAgent(**base_params)

        case AgentType.APPRAISE_BEFORE:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Pre-appraisal capabilities required")
            return PlantAgent(**base_params)

        case AgentType.APPRAISE_BEFORE_TEXT_PAD:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_text,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Pre-appraisal text PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.PAD_COMPLEX:
            if not all(
                [
                    config.capabilities.input_type == "processed",
                    config.capabilities.pad_values,
                    config.capabilities.memory_enabled,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("PAD Complex agent requires all capabilities")
            return PlantAgent(**base_params)
