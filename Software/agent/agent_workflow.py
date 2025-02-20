"""LangGraph workflow management for plant agents."""

import logging
from collections.abc import AsyncGenerator, Callable
from typing import Any

from langchain.callbacks.base import BaseCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.prebuilt import ToolNode
from transformers.pipelines import Pipeline

from .agent_checkpoint import AgentCheckpointManager
from errors import AgentRuntimeError
from used_types import AgentCapabilities, BasePlantState, EmotionalPlantState

from helpers.logging_config import get_component_logger


class AgentWorkflowManager:
    """Manages the creation and configuration of LangGraph workflows for plant agents.
    Updated to follow new LangGraph multi-agent workflow standards.
    """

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

    def _tool_condition(self, state: BasePlantState) -> str:
        """Determines the next node based on recent tool calls and appraisal configuration."""
        # Extract latest message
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


        if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
            return "tools"

        # If post appraisal is enabled, route to it
        if self.capabilities.appraisal_type in ["both", "post"] and self.appraiser:
            return "post_appraise"

        return "__END__"
        

    def create_workflow(
        self,
        agent_id: int | None = None,
        checkpoint_interval: int = 5,
        stream_handler: BaseCallbackHandler | None = None,
        interrupt_before: list[str] | None = None,
        interrupt_after: list[str] | None = None,
        debug: bool = False,
    ) -> CompiledGraph:
        """
        Create CompiledGraph and compiles the agent workflow graph.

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

            # Define checkpointed reasoner
            def reasoner_with_checkpoint(state: BasePlantState) -> BasePlantState:

                state["step_count"] += 1
                new_state = self.reasoner(state)
                if not agent_id:
                    self.logger.debug("No agent ID provided, skipping checkpoint.")
                    return new_state
                
                if state["step_count"] % checkpoint_interval == 0:
                    try:
                        self.checkpoint_manager.save_checkpoint(agent_id, state)
                    except Exception as e:
                        self.logger.error(
                            "Failed to create checkpoint",
                            extra={
                                "error": str(e),
                                "agent_id": agent_id,
                                "step": state["step_count"],
                            },
                        )
                return new_state

            # Add reasoner node with checkpointing
            workflow.add_node("reasoner", reasoner_with_checkpoint)

            # Add tool node if tools are provided
            if self.tools:
                workflow.add_node("tools", ToolNode(tools=self.tools))
                workflow.add_edge("tools", "reasoner")
                workflow.add_conditional_edges("reasoner", self._tool_condition)

            # Configure appraisal nodes
            if self.capabilities.appraisal_type in ["both", "post"] and self.appraiser:
                workflow.add_node("post_appraise", self.appraiser)
                workflow.add_edge("post_appraise", "__END__")

            if self.capabilities.appraisal_type in ["both", "pre"] and self.appraiser:
                workflow.add_node("pre_appraise", self.appraiser)
                workflow.add_edge("pre_appraise", "reasoner")
                workflow.set_entry_point("pre_appraise")
            else:
                workflow.set_entry_point("reasoner")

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
