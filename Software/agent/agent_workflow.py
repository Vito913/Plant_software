"""LangGraph workflow management for plant agents."""

import logging
from collections.abc import AsyncGenerator, Sequence
from typing import Any
from collections.abc import Callable

from langchain.callbacks.base import BaseCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.prebuilt import ToolNode, tools_condition
from transformers.pipelines import Pipeline

from errors import AgentRuntimeError
from helpers.logging_config import get_component_logger
from used_types import AgentCapabilities, BasePlantState, EmotionalPlantState

from .agent_checkpoint import AgentCheckpointManager
# Set up component loggers with debug level




class AgentWorkflowManager:
    """Manages the creation and configuration of LangGraph workflows for plant agents."""

    def __init__(
        self,
        reasoner: Callable[[BasePlantState], BasePlantState],
        appraiser: Callable[[EmotionalPlantState], EmotionalPlantState] | None,
        tools: list[Callable] | None,
        capabilities: AgentCapabilities,
        checkpoint_dir: str = ".checkpoints",
        llm: ChatOpenAI | None = None,
        classifier: Pipeline | None = None,
    ) -> None:
        """
        Initialize the workflow manager.

        Args:
            reasoner: The core reasoning function for the agent.
            appraiser: Optional emotional appraisal function.
            tools: Optional list of tool functions.
            capabilities: The agent's capability configuration.
            checkpoint_dir: Directory for storing checkpoints.
            llm: Optional language model for checkpoint restoration.
            classifier: Optional classifier for checkpoint restoration.
        """
        self.logger = get_component_logger("agent", "workflow", level=logging.INFO)
        self.reasoner = reasoner
        self.appraiser = appraiser
        self.tools = tools
        self.capabilities = capabilities
        self.checkpoint_manager = AgentCheckpointManager(
            checkpoint_dir=checkpoint_dir, llm=llm, classifier=classifier
        )

    def _get_state_class(self) -> type[BasePlantState]:
        """Returns appropriate state class based on capabilities."""
        if self.capabilities.emodel:
            return EmotionalPlantState
        return BasePlantState

    def _tool_condition_post(self, state: BasePlantState) -> str:
        """Determines the next node after tool usage."""
        if isinstance(state, dict) and (messages := state.get("messages", [])):
            ai_message = messages[-1]
        elif messages := getattr(state, "messages", []):
            ai_message = messages[-1]
        else:
            raise AgentRuntimeError(
                "tool_condition",
                "No messages found in state",
                {"state_type": type(state).__name__},
            )

        if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:  # type: ignore
            return "tools"
        return "post_appraise"

    def create_workflow(
        self,
        agent_id: int | None = None,
        checkpoint_interval: int = 10,
        stream_handler: BaseCallbackHandler | None = None,
        interrupt_before: Sequence[str] | None = None,
        interrupt_after: Sequence[str] | None = None,
        debug: bool = False,
    ) -> CompiledGraph:
        """
        Creates and compiles the agent workflow graph.

        The workflow structure depends on the agent's capabilities:
        - Basic agents only have a reasoner
        - Tool-enabled agents add tool nodes
        - Emotional agents add appraisal nodes

        Args:
            agent_id: Optional agent ID for checkpointing.
            checkpoint_interval: Number of steps between checkpoints.
            stream_handler: Optional handler for streaming output.
            interrupt_before: Node names to interrupt before execution.
            interrupt_after: Node names to interrupt after execution.
            debug: Whether to enable debug mode.

        Returns:
            A compiled LangGraph workflow.

        Raises:
            AgentRuntimeError: If workflow creation fails.
        """
        try:
            workflow = StateGraph(self._get_state_class())

            # Add base reasoning with optional checkpointing
            if agent_id is not None:

                def checkpoint_reasoner(state: BasePlantState) -> BasePlantState:
                    """Wrapper to add checkpointing to reasoner."""
                    state = self.reasoner(state)
                    if "step_count" not in state:
                        state["step_count"] = 0  # type: ignore
                    state["step_count"] += 1  # type: ignore

                    # Create checkpoint if interval reached
                    if state["step_count"] % checkpoint_interval == 0:  # type: ignore
                        try:
                            self.checkpoint_manager.save_checkpoint(agent_id, state)
                        except Exception as e:
                            self.logger.error(
                                "Failed to create checkpoint",
                                extra={
                                    "error": str(e),
                                    "agent_id": agent_id,
                                    "step": state["step_count"],  # type: ignore
                                },
                            )
                    return state

                workflow.add_node("reasoner", checkpoint_reasoner)
            else:
                workflow.add_node("reasoner", self.reasoner)

            # Add tools if available
            if self.tools:
                workflow.add_node("tools", ToolNode(tools=self.tools))
                workflow.add_edge("tools", "reasoner")
                if self.capabilities.appraisal_type in ["both", "post"]:
                    workflow.add_conditional_edges(
                        "reasoner", self._tool_condition_post
                    )
                else:
                    workflow.add_conditional_edges("reasoner", tools_condition)

            # Configure appraisal nodes
            if self.capabilities.appraisal_type in ["both", "post"] and self.appraiser:
                workflow.add_node("post_appraise", self.appraiser)

            if self.capabilities.appraisal_type in ["pre", "both"] and self.appraiser:
                workflow.add_node("pre_appraise", self.appraiser)
                workflow.set_entry_point("pre_appraise")
                workflow.add_edge("pre_appraise", "reasoner")
            else:
                workflow.set_entry_point("reasoner")

            # Set final edges
            if self.capabilities.appraisal_type in ["both", "post"] and self.appraiser:
                workflow.add_edge("post_appraise", END)

            # Compile with configuration
            compile_config = {
                "interrupt_before": interrupt_before,
                "interrupt_after": interrupt_after,
                "debug": debug,
            }
            if stream_handler:
                compile_config["callbacks"] = [stream_handler]

            return workflow.compile(**compile_config)

        except Exception as e:
            raise AgentRuntimeError(
                "workflow_creation",
                str(e),
                {
                    "capabilities": self.capabilities.__dict__,
                    "has_tools": bool(self.tools),
                    "has_appraiser": bool(self.appraiser),
                },
            ) from e

    async def stream_workflow(
        self, state: BasePlantState, config: RunnableConfig | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Stream the workflow execution.

        Args:
            state: Initial state.
            config: Optional configuration.

        Yields:
            Updated states as they are processed.
        """
        workflow = self.create_workflow()
        async for new_state in workflow.astream(state, config or {}):
            yield new_state
