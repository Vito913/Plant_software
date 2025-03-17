"""Core agent functionality including plant agent implementation, workflow management, and checkpoint handling.

This combined module provides the core implementation of plant agents with different
capabilities including emotional modeling, reasoning, and tool usage.
"""

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.prebuilt import ToolNode

from src.errors import AgentConfigError, AgentRuntimeError
from src.used_types import (
    AgentProfile,
    BasePlantState,
    EmotionalPlantState,
    PadValues,
    PlantState,
)
from src.utils.logging_config import get_component_logger

StateType = TypeVar("StateType", BasePlantState, EmotionalPlantState)


class AgentWorkflowManager:
    """Manages the creation and configuration of LangGraph workflows for plant agents."""

    def __init__(
        self,
        reasoner: Callable[[BasePlantState], BasePlantState],
        appraiser: Callable[[EmotionalPlantState], EmotionalPlantState] | None,
        tools: list[Callable[..., object]],
        profile: AgentProfile,
    ) -> None:
        """Initialize the workflow manager.

        Args:
            reasoner: The core reasoning function for the agent.
            appraiser: Optional emotional appraisal function.
            tools: List of tool functions.
            profile: The agent's profile with type and capabilities.
        """
        self.logger = get_component_logger("agent", "workflow", level=logging.INFO)
        self.reasoner = reasoner
        self.appraiser = appraiser
        self.tools = tools
        self.profile = profile

        # Log tool information for debugging
        tool_names = [getattr(tool, "__name__", str(tool)) for tool in tools]
        self.logger.info(
            "Initialized workflow manager",
            extra={
                "agent_id": profile.agent_id,
                "agent_type": profile.agent_type.value,
                "has_appraiser": appraiser is not None,
                "appraisal_type": profile.appraisal_type,
                "tools_count": len(tools),
                "available_tools": tool_names,
            },
        )

    def _get_state_class(self) -> type:
        """Returns appropriate state class based on capabilities."""
        if self.profile.emotional_model:
            self.logger.debug("Using EmotionalPlantState for workflow")
            return EmotionalPlantState
        self.logger.debug("Using BasePlantState for workflow")
        return BasePlantState

    def _tool_condition(self, state: BasePlantState) -> str:
        """Determines the next node based on recent tool calls and appraisal configuration."""
        # Extract latest message
        if (isinstance(state, dict) and (messages := state.get("messages", []))) or (messages := getattr(state, "messages", [])):
            if not messages:
                self.logger.warning("No messages in state for tool condition check")
                return "__end__"

            ai_message = messages[-1]
        else:
            error_info = {"messages": str(messages) if "messages" in locals() else "messages not defined"}
            self.logger.error("Failed to check tool condition: No messages found in state", extra=error_info)
            raise AgentRuntimeError(
                operation="Checking tool condition",
                message=Exception("No messages found in state"),
                context=error_info,
            )

        tool_calls = getattr(ai_message, "additional_kwargs", {}).get("tool_calls", [])

        self.logger.debug(
            "Checking for tool calls",
            extra={
                "has_additional_kwargs": hasattr(ai_message, "additional_kwargs"),
                "additional_kwargs_keys": list(getattr(ai_message, "additional_kwargs", {}).keys()),
                "tool_calls_found": bool(tool_calls),
                "tool_calls_count": len(tool_calls) if tool_calls else 0,
                "message_type": type(ai_message).__name__,
            },
        )

        if tool_calls:
            tool_names = [call.get("function", {}).get("name") for call in tool_calls if isinstance(call, dict) and "function" in call]
            self.logger.debug(
                "Detected tool calls, routing to tools node",
                extra={
                    "tool_calls": len(tool_calls),
                    "tool_names": tool_names,
                },
            )
            return "tools"

        # If post appraisal is enabled, route to it
        if self.profile.appraisal_type in ["both", "post"] and self.appraiser:
            self.logger.debug("No tool calls, routing to post-appraisal")
            return "post_appraise"

        self.logger.debug("No tool calls or post-appraisal, routing to end")
        return "__end__"

    def create_workflow(
        self,
        interrupt_before: list[str] | None = None,
        interrupt_after: list[str] | None = None,
        debug: bool = False,
    ) -> CompiledGraph:
        """Create and compile the agent workflow graph.

        Args:
            interrupt_before: Node names to interrupt before execution.
            interrupt_after: Node names to interrupt after execution.
            debug: Whether to enable debug mode.

        Returns:
            A compiled LangGraph workflow.
        """
        self.logger.info("Creating workflow graph")

        workflow = StateGraph(self._get_state_class())

        self.logger.debug("Adding reasoner node")
        workflow.add_node("reasoner", self.reasoner)

        # Add tool node if tools are provided
        if self.tools:
            self.logger.debug("Adding tools node", extra={"tools_count": len(self.tools)})
            # Use ToolNode as recommended in LangGraph documentation
            workflow.add_node("tools", ToolNode(tools=self.tools))
            workflow.add_edge("tools", "reasoner")
            workflow.add_conditional_edges("reasoner", self._tool_condition)
            self.logger.debug("Added conditional edge from reasoner to tools")

        # Configure appraisal nodes
        if self.profile.appraisal_type in ["both", "post"] and self.appraiser:
            self.logger.debug("Adding post-appraisal node")
            workflow.add_node("post_appraise", self.appraiser)
            workflow.add_edge("post_appraise", "__end__")
            self.logger.debug("Added edge from post-appraise to end")
        else:
            workflow.add_edge("reasoner", "__end__")
            self.logger.debug("Added direct edge from reasoner to end")

        # Configure entry point
        if self.profile.appraisal_type in ["both", "pre"] and self.appraiser:
            self.logger.debug("Adding pre-appraisal node")
            workflow.add_node("pre_appraise", self.appraiser)
        else:
            workflow.set_entry_point("reasoner")
            self.logger.debug("Set entry point to reasoner")

        try:
            self.logger.info("Compiling workflow graph")
            graph = workflow.compile(
                interrupt_before=interrupt_before,
                interrupt_after=interrupt_after,
                debug=debug,
            )
            self.logger.info("Workflow compilation successful")
        except Exception as e:
            self.logger.exception(
                "Workflow compilation failed",
                extra={
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                },
            )
            raise AgentConfigError(component="Workflow compilation", message=e) from e
        return graph


class PlantAgent:
    """Plant agent with reasoning, emotional capabilities, and checkpointing support.

    This class implements a plant-based agent that can:
    - Process and respond to messages using LLM reasoning
    - Use tools to interact with its environment
    - Model emotional responses to stimuli (if enabled)
    - Maintain conversation history
    - Save and restore agent state through checkpoints
    """

    def __init__(
        self,
        profile: AgentProfile,
    ) -> None:
        """Initialize a new plant agent.

        Args:
            profile: Agent profile containing configuration and capabilities
        """
        self.profile: AgentProfile = profile
        self.plant_type = profile.plant_type
        self.agent_id = profile.agent_id
        self.llm = profile.llm
        self.call_count = 0
        self.tools = profile.tools
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.emotional_model = profile.emotional_model

        self.logger = get_component_logger("agent", level=logging.INFO)

        # Create workflow manager
        self.workflow_manager = AgentWorkflowManager(
            reasoner=self.reasoner,
            appraiser=self.appraise if profile.emotional_model else None,
            tools=list(self.tools),
            profile=profile,
        )

        self.logger.info(
            "Creating agent workflow",
            extra={
                "agent_id": self.agent_id,
                "emotional_model": bool(profile.emotional_model),
                "appraisal_type": profile.appraisal_type,
                "tool_count": len(self.tools) if self.tools else 0,
            },
        )

        self.app = self.workflow_manager.create_workflow()

        # Create prompt template
        self.agent_prompt_template = self._create_prompt_template()

        self.logger.info(
            "Initialized plant agent",
            extra={
                "agent_id": self.agent_id,
                "plant_type": self.plant_type,
                "agent_type": self.profile.agent_type.value,
                "emodel": bool(self.profile.emotional_model),
                "model_name": getattr(self.llm, "model_name", "unknown"),
                "memory_enabled": bool(self.profile.memory_enabled),
                "tool_count": len(self.tools) if self.tools else 0,
            },
        )

    def reasoner(self, state: PlantState) -> PlantState:
        """Core reasoning functionality that processes input and generates responses.

        Args:
            state: Current agent state containing messages and context

        Returns:
            Updated state with new messages
        """
        try:
            msg_count = len(state["messages"]) if "messages" in state else 0
            self.logger.info(
                "Performing reasoning",
                extra={
                    "message_count": msg_count,
                    "agent_id": self.agent_id,
                    "step_count": state.get("step_count", 0),
                },
            )

            prompt_vars = {
                "plant_type": state["plant_type"],
                "messages": state["messages"],
            }

            # Add emotional context if available
            if self.emotional_model and self.profile.emodel:
                if self.profile.pad_text:
                    emotional_text = self.emotional_model.get_pad_text()
                    prompt_vars["emotionality"] = emotional_text
                    self.logger.debug("Adding emotional text to prompt", extra={"emotional_text": emotional_text})
                else:
                    pad_values = self.emotional_model.get_pad()
                    prompt_vars["emotionality"] = (
                        f"Pleasure: {pad_values['pleasure']:.4f}, "
                        f"Arousal: {pad_values['arousal']:.4f}, "
                        f"Dominance: {pad_values['dominance']:.4f}"
                    )
                    self.logger.debug("Adding PAD values to prompt", extra={"pad_values": pad_values})

                if self.profile.emotional_episodes:
                    episode = self.emotional_model.get_most_severe_episode_description()
                    prompt_vars["current_episodes"] = episode or ""
                    if episode:
                        self.logger.debug(
                            "Adding emotional episode to prompt",
                            extra={"episode": episode[:100] + ("..." if len(episode) > 100 else "")},
                        )

            self.logger.debug("Finalizing prompt template")
            finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)

            self.logger.debug("Invoking LLM with tools")
            response = self.llm_with_tools.invoke(finalized_prompt)

            self.logger.info(
                "Generated response",
                extra={
                    "response_length": len(response.content) if hasattr(response, "content") else 0,
                    "has_tool_calls": bool(getattr(response, "additional_kwargs", {}).get("tool_calls", [])),
                },
            )

            state["messages"].append(response)

        except Exception as e:
            self.logger.exception(
                "Reasoning failed",
                extra={
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                },
            )
            raise AgentRuntimeError(operation="reasoning", message=e) from e
        else:
            return state

    def appraise(self, state: EmotionalPlantState) -> EmotionalPlantState:
        """Perform emotional appraisal of the current state.

        Args:
            state: Current emotional state

        Returns:
            Updated state with new emotional values
        """
        try:
            input_text = state["messages"][-1].content

            self.logger.info(
                "Performing appraisal",
            )

            # Get PAD values before appraisal if it's not the first appraisal
            if not state.get("first_appraisal", True) and "emotional_model" in state:
                pad_before = state["emotional_model"].get_pad()
                self.logger.debug("PAD values before appraisal", extra={"pad_before": pad_before})

            state["emotional_model"].appraise(input_text=str(input_text))

            # Get PAD values after appraisal
            if "emotional_model" in state:
                pad_after = state["emotional_model"].get_pad()
                self.logger.debug("PAD values after appraisal", extra={"pad_after": pad_after})

            if state.get("first_appraisal", False):
                state["first_appraisal"] = False
                state["pad_before"] = state["emotional_model"].get_pad()
                self.logger.debug("Recorded initial PAD values", extra={"pad_before": state["pad_before"]})

        except Exception as e:
            self.logger.exception(
                "Appraisal failed",
                extra={
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                },
            )
            raise AgentRuntimeError(operation="appraisal", message=e) from e
        else:
            return state

    def run(self, chat_history: list[BaseMessage]) -> dict[str, Any]:
        """Run the agent with the given chat history.

        Args:
            chat_history: List of previous messages

        Returns:
            Dictionary containing final message and metadata
        """
        thread_id = f"{self.agent_id}_{self.call_count}"
        self.logger.info(
            "Starting agent run",
            extra={
                "agent_id": self.agent_id,
                "call_count": self.call_count,
                "thread_id": thread_id,
                "history_length": len(chat_history),
            },
        )

        # Initialize appropriate state
        if self.emotional_model:
            state = {
                "messages": chat_history,
                "plant_type": self.plant_type,
                "pad_before": PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
                "emotional_model": self.emotional_model,
                "first_appraisal": True,
                "step_count": 1,
            }
            self.logger.debug("Initialized emotional state")
        else:
            state = {
                "messages": chat_history,
                "plant_type": self.plant_type,
                "step_count": 1,
            }
            self.logger.debug("Initialized basic state")

        # Run workflow
        config = RunnableConfig(configurable={"thread_id": thread_id})
        try:
            self.logger.debug("Invoking agent workflow")
            output = self.app.invoke(input=state, config=config)
            self.logger.debug("Workflow completed successfully", extra={"step_count": output.get("step_count", 1)})
        except Exception as e:
            self.logger.exception(
                "Agent workflow execution failed",
                extra={
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "thread_id": thread_id,
                },
            )
            raise AgentRuntimeError(operation="execution", message=e) from e

        self.call_count += 1

        # Process results
        result = {
            "final_message": output["messages"][-1],
            "metadata": {
                "thread_id": thread_id,
                "call_count": self.call_count,
            },
        }

        # Add emotional data if available
        if self.profile.appraisal_type in ["both", "pre"]:
            result["pad_before"] = output.get("pad_before")

        # Add tool usage data if available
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
                self.logger.info(
                    "Tools used in this run",
                    extra={
                        "tools_used": used_tools,
                        "tool_count": len(used_tools),
                    },
                )

        self.logger.info(
            "Agent run completed",
            extra={
                "agent_id": self.agent_id,
                "thread_id": thread_id,
                "response_length": len(result["final_message"].content) if hasattr(result["final_message"], "content") else 0,
            },
        )

        return result

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create the prompt template for agent responses."""
        # Base system message
        system_message = """
        You are a sentient {plant_type}. Your task is to think of responses that this plant would give based on your surroundings.
        The plant has the ability to sense its environment and that will be given to you as text input.
        If the message comes from system then this is used for introspection,
        if the user sends you a message you need to respond to it directly.
        """
        if self.profile.emodel:
            system_message += """
            Your responses should be based on the current emotionality.
            Don't cite numbers or technical terms but use them to generate your final response.
            """
            if self.profile.pad_text:
                system_message += """
                Currently feeling: {emotionality}
                """
            else:
                system_message += """
                Your emotional state (PAD values): {emotionality}
                """
                if self.profile.emotional_episodes:
                    system_message += """
                Here given are current moods that are affecting you.
                How you are feeling overall: {current_episodes}.
                """

        system_message += """
        Keep your reflections brief and sincere as this will be you talking to yourself.
        Be sure to use tools often even if you don't need them.
        Share only what feels meaningful, avoiding excessive detail and technical detail or exact values.
        """

        self.logger.debug(
            "Created prompt template",
            extra={
                "has_emotional_content": self.profile.emodel,
                "has_pad_text": self.profile.pad_text if self.profile.emodel else False,
                "has_episodes": self.profile.emotional_episodes if self.profile.emodel else False,
            },
        )

        return ChatPromptTemplate(
            [
                ("system", system_message),
                MessagesPlaceholder(variable_name="messages"),
            ],
        )
