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
    logger: Logger instance for logging information.
"""

import logging
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from used_types import AgentCapabilities, AgentConfig, AgentType, PadValues

from .emotional_model import EmotionalResponse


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


PlantState = BasePlantState | EmotionalPlantState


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
        self.logger = logging.getLogger(__name__)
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

    def reasoner(self, state: PlantState) -> PlantState:
        """Core reasoning functionality"""
        self.logger.info("Performing reasoning")
        prompt_vars = {
            "plant_type": state["plant_type"],
            "messages": state["messages"],
        }
        if "emotional_model" in state:
            if "pad_before" in state:
                pad_values: PadValues = state["emotional_model"].get_pad()
                prompt_vars["emotionality"] = {
                    pad_values["pleasure"],
                    pad_values["arousal"],
                    pad_values["dominance"],
                }
            if self.capabilities.emotional_episodes:
                prompt_vars["current_episodes"] = state[
                    "emotional_model"
                ].get_current_episode_description()
            if self.capabilities.pad_text:
                prompt_vars["emotionality"] = state["emotional_model"].get_pad_text()

        finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)
        messages = self.llm_with_tools.invoke(finalized_prompt)
        if not messages:
            raise ValueError("No messages returned from LLM")
        state["messages"].append(messages)
        return state

    def appraise(self, state: EmotionalPlantState) -> EmotionalPlantState:
        """Emotional appraisal if enabled"""
        self.logger.info("Performing appraisal")
        input_text = state["messages"][-1].content
        state["emotional_model"].appraise(str(input_text))

        if state["first_appraisal"]:
            state["first_appraisal"] = False
            state["pad_before"] = state["emotional_model"].get_pad()
        return state

    def run(self, chat_history: list[BaseMessage]) -> dict[str, Any]:
        """Runs agent with appropriate state"""
        self.logger.info("Starting agent run. Call count: %s", self.call_count)

        state: PlantState = {"messages": chat_history, "plant_type": self.plant_type}

        if self.emotional_model is not None:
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

        if not output:
            raise ValueError("No output from agent")

        result = {
            "final_message": output["messages"][-1],
            "metadata": {
                "thread_id": f"{self.agent_id}_{self.call_count}",
                "call_count": self.call_count,
            },
        }
        if self.capabilities.appraisal_type in ["both", "pre"]:
            result["pad_before"] = output["pad_before"]

        if self.tools:
            used_tools = []
            for msg in output["messages"]:
                tool_calls = getattr(msg, "additional_kwargs", {}).get("tool_calls", [])
                if tool_calls:
                    for call in tool_calls:
                        tool_name = call.get("function", {}).get("name")
                        if tool_name:
                            used_tools.append(tool_name)
            if used_tools:
                result["used_tools"] = used_tools

        return result

    def _tool_condition_post(self, state: PlantState) -> str:
        if isinstance(state, dict) and (messages := state.get("messages", [])):
            ai_message = messages[-1]
        elif messages := getattr(state, "messages", []):
            ai_message = messages[-1]
        else:
            raise ValueError(f"No messages found in input state to tool_edge: {state}")
        if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:  # type: ignore
            return "tools"
        return "post_appraise"

    def _create_agent_workflow(self) -> CompiledGraph:
        """Creates workflow graph based on capabilities."""
        workflow = StateGraph(self._get_state_class())

        # Add base reasoning
        workflow.add_node("reasoner", self.reasoner)

        # Add tools if available
        if self.tools:
            workflow.add_node("tools", ToolNode(tools=self.tools))
            workflow.add_edge("tools", "reasoner")
            if self.capabilities.appraisal_type in ["both", "post"]:
                workflow.add_conditional_edges("reasoner", self._tool_condition_post)
            else:
                workflow.add_conditional_edges("reasoner", tools_condition)
        # Configure appraisal nodes
        if self.capabilities.appraisal_type in ["both", "post"]:
            workflow.add_node("post_appraise", self.appraise)

        if self.capabilities.appraisal_type == ["pre", "both"]:
            workflow.add_node("pre_appraise", self.appraise)
            workflow.set_entry_point("pre_appraise")
            workflow.add_edge("pre_appraise", "reasoner")
        else:
            workflow.set_entry_point("reasoner")

        # Set final edges
        if self.capabilities.appraisal_type in ["both", "post"]:
            workflow.add_edge("post_appraise", END)
        return workflow.compile()

    def _get_state_class(self) -> type:
        """Returns appropriate state class based on capabilities"""
        if self.capabilities.emodel:
            return EmotionalPlantState
        return BasePlantState

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Creates dynamic prompt template based on capabilities"""
        # Base system message
        system_message = """You are a living {plant_type}, experiencing the world through your leaves and roots. 
        You sense your environment through various tools and sensors, responding naturally to changes around you. 
        Think internally and react to environmental inputs. 
        Keep responses concise - conserve energy like a real plant would."""

        if self.capabilities.emodel:
            if self.capabilities.pad_text:
                system_message += """
                Your emotional state: {emotionality}"""
            else:
                system_message += """
                Your emotional state (PAD values): {emotionality}"""
            if self.capabilities.emotional_episodes:
                system_message += """
                Your current emotional episode: {current_episodes}"""

            system_message += """ Dont mention explicit emotions, just respond naturally to the environment.
            """

        return ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=system_message),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )


def create_agent(config: AgentConfig, agent_type: AgentType) -> PlantAgent:
    """Creates progressively capable agents based on configuration"""
    base_params: dict[str, Any] = {
        "plant_type": config.plant_type,
        "llm": config.llm,
        "agent_id": config.agent_id,
        "tools": config.tools,
        "capabilities": config.capabilities,
        "emotional_model": config.emotional_model,
    }

    match agent_type:
        case AgentType.SENSOR_RAW:
            if config.capabilities.raw_input:
                raise ValueError("Raw input capability required")
            return PlantAgent(**base_params)

        case AgentType.BASIC_AGENT:
            if not config.capabilities.raw_input:
                raise ValueError("Processed input capability required")
            return PlantAgent(**base_params)

        case AgentType.POST_BASIC:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.appraisal_type == "post",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Post-appraisal PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.POST_BASIC_TEXT:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.pad_text,
                    config.capabilities.appraisal_type == "post",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Post-appraisal text PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.PRE_BASIC:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.appraisal_type == "pre",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Pre-appraisal PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.PRE_BASIC_TEXT:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.pad_text,
                    config.capabilities.appraisal_type == "pre",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Pre-appraisal text PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.BOTH_BASIC:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError("Both pre/post appraisal PAD capabilities required")
            return PlantAgent(**base_params)

        case AgentType.BOTH_BASIC_TEXT:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.pad_text,
                    config.capabilities.appraisal_type == "both",
                    config.emotional_model,
                ]
            ):
                raise ValueError(
                    "Both pre/post appraisal text PAD capabilities required"
                )
            return PlantAgent(**base_params)

        case AgentType.ADVANCE_EMOTIONAL:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.appraisal_type == "both",
                    config.capabilities.emotional_episodes,
                    config.emotional_model,
                ]
            ):
                raise ValueError("Advanced emotional capabilities required")
            return PlantAgent(**base_params)

        case AgentType.ADVANCE_EMOTIONAL_TEXT:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.pad_text,
                    config.capabilities.appraisal_type == "both",
                    config.capabilities.emotional_episodes,
                    config.capabilities.memory_enabled,
                    config.emotional_model,
                ]
            ):
                raise ValueError("Advanced emotional text capabilities required")
            return PlantAgent(**base_params)

        case AgentType.COMPLEX:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.appraisal_type == "both",
                    config.capabilities.emotional_episodes,
                    config.capabilities.memory_enabled,
                    config.emotional_model,
                ]
            ):
                raise ValueError("Complex agent capabilities required")
            return PlantAgent(**base_params)

        case AgentType.COMPLEX_TEXT:
            if not all(
                [
                    not config.capabilities.raw_input,
                    config.capabilities.emodel,
                    config.capabilities.pad_text,
                    config.capabilities.appraisal_type == "both",
                    config.capabilities.emotional_episodes,
                    config.capabilities.memory_enabled,
                    config.emotional_model,
                ]
            ):
                raise ValueError("Complex text agent capabilities required")
            return PlantAgent(**base_params)
