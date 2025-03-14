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

        self.logger.info(
            "Initialized workflow manager",
            extra={
                "agent_id": profile.agent_id,
                "agent_type": profile.agent_type.value,
                "has_appraiser": appraiser is not None,
                "appraisal_type": profile.appraisal_type,
                "tools_count": len(tools),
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
            ai_message = messages[-1]
        else:
            error_info = {"messages": str(messages) if "messages" in locals() else "messages not defined"}
            self.logger.error("Failed to check tool condition: No messages found in state", extra=error_info)
            raise AgentRuntimeError(
                "Checking tool condition",
                Exception("No messages found in state"),
                error_info,
            )

        # Check for tool calls in additional_kwargs
        tool_calls = getattr(ai_message, "additional_kwargs", {}).get("tool_calls", [])

        if tool_calls:
            tool_names = [call.get("function", {}).get("name") for call in tool_calls if "function" in call]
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
        self.logger.info(
            "Creating workflow graph",
            extra={
                "debug_mode": debug,
                "interrupt_before": interrupt_before or [],
                "interrupt_after": interrupt_after or [],
            },
        )

        workflow = StateGraph(self._get_state_class())

        self.logger.debug("Adding reasoner node")
        workflow.add_node("reasoner", self.reasoner)

        # Add tool node if tools are provided
        if self.tools:
            self.logger.debug("Adding tools node", extra={"tools_count": len(self.tools)})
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

        if self.profile.appraisal_type in ["both", "pre"] and self.appraiser:
            self.logger.debug("Adding pre-appraisal node")
            workflow.add_node("pre_appraise", self.appraiser)
            workflow.add_edge("pre_appraise", "reasoner")
            workflow.set_entry_point("pre_appraise")
            self.logger.debug("Set entry point to pre-appraise")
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
            self.logger.error(
                "Workflow compilation failed",
                extra={
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                },
            )
            raise AgentConfigError("Workflow compilation", e) from e
        return graph
