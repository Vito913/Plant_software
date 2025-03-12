"""LangGraph workflow management for plant agents."""

import logging
from collections.abc import Callable

from langgraph.graph import StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.prebuilt import ToolNode

from src.errors import AgentConfigError, AgentRuntimeError
from src.used_types import AgentProfile, BasePlantState, EmotionalPlantState
from src.utils.logging_config import get_component_logger


class AgentWorkflowManager:
    """Manages the creation and configuration of LangGraph workflows for plant agents."""

    def __init__(
        self,
        reasoner: Callable[[BasePlantState], BasePlantState],
        appraiser: Callable[[EmotionalPlantState], EmotionalPlantState] | None,
        tools: list[Callable[..., object]],
        profile: AgentProfile,
    ) -> None:
        """
        Initialize the workflow manager.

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

    def _get_state_class(self) -> type:
        """Returns appropriate state class based on capabilities."""
        if self.profile.emotional_model:
            return EmotionalPlantState
        return BasePlantState

    def _tool_condition(self, state: BasePlantState) -> str:
        """Determines the next node based on recent tool calls and appraisal configuration."""
        # Extract latest message
        if (isinstance(state, dict) and (messages := state.get("messages", []))) or (messages := getattr(state, "messages", [])):
            ai_message = messages[-1]
        else:
            raise AgentRuntimeError(
                "Checking tool condition",
                Exception("No messages found in state"),
                {"messages": str(messages)},
            )

        # Check for tool calls in additional_kwargs
        tool_calls = getattr(ai_message, "additional_kwargs", {}).get("tool_calls", [])

        if tool_calls:
            return "tools"

        # If post appraisal is enabled, route to it
        if self.profile.appraisal_type in ["both", "post"] and self.appraiser:
            return "post_appraise"

        return "__end__"

    def create_workflow(
        self,
        interrupt_before: list[str] | None = None,
        interrupt_after: list[str] | None = None,
        debug: bool = False,
    ) -> CompiledGraph:
        """
        Create and compile the agent workflow graph.

        Args:
            agent_id: Optional agent ID for checkpointing.
            checkpoint_interval: Number of steps between checkpoints.
            stream_handler: Optional handler for streaming output.
            interrupt_before: Node names to interrupt before execution.
            interrupt_after: Node names to interrupt after execution.
            debug: Whether to enable debug mode.

        Returns:
            A compiled LangGraph workflow.
        """

        workflow = StateGraph(self._get_state_class())

        workflow.add_node("reasoner", self.reasoner)

        # Add tool node if tools are provided
        if self.tools:
            workflow.add_node("tools", ToolNode(tools=self.tools))
            workflow.add_edge("tools", "reasoner")
            workflow.add_conditional_edges("reasoner", self._tool_condition)

        # Configure appraisal nodes
        if self.profile.appraisal_type in ["both", "post"] and self.appraiser:
            workflow.add_node("post_appraise", self.appraiser)
            workflow.add_edge("post_appraise", "__end__")
        else:
            workflow.add_edge("reasoner", "__end__")

        if self.profile.appraisal_type in ["both", "pre"] and self.appraiser:
            workflow.add_node("pre_appraise", self.appraiser)
            workflow.add_edge("pre_appraise", "reasoner")
            workflow.set_entry_point("pre_appraise")
        else:
            workflow.set_entry_point("reasoner")

        try:
            graph = workflow.compile(
                interrupt_before=interrupt_before,
                interrupt_after=interrupt_after,
                debug=debug,
            )
        except Exception as e:
            raise AgentConfigError("Workflow compilation", e) from e
        return graph
