"""Core agent functionality including plant agent implementation, workflow management, and checkpoint handling.

This combined module provides the core implementation of plant agents with different
capabilities including emotional modeling, reasoning, and tool usage.
"""

import logging
from typing import Any, TypeVar

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.errors import AgentConfigError, AgentRuntimeError
from src.used_types import (
    AgentProfile,
    BasePlantState,
    EmotionalPlantState,
    PadValues,
    PlantState,
    ProcessedInteraction,
)
from src.utils.logging_config import get_component_logger

StateType = TypeVar("StateType", BasePlantState, EmotionalPlantState)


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
        verbose: bool,
    ) -> None:
        """Initialize a new plant agent.

        Args:
            profile: Agent profile containing configuration and capabilities
            verbose: Whether to enable verbose logging
        """
        self.verbose = verbose
        self.logger = get_component_logger(
            component="agent",
            name=f"number:{profile.agent_id}",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.profile = profile
        self.plant_type = profile.plant_type
        self.call_count = 0
        self.tools = profile.tools
        self.llm_with_tools = self.profile.llm.bind_tools(tools=self.tools)
        self.emotional_model = profile.emotional_model
        self.app = self.create_workflow()
        self.agent_prompt_template = self._create_prompt_template()
        self.logger.info("Initialized plant agent")

    def reasoner(self, state: PlantState) -> PlantState:
        """Core reasoning functionality that processes input and generates responses.

        Args:
            state: Current agent state containing messages and context

        Returns:
            Updated state with new messages
        """
        try:
            self.logger.info("Performing reasoning")

            prompt_vars = {
                "plant_type": state["plant_type"],
                "messages": state["messages"],
                "recalled_memories": self._describe_memories(state.get("recalled", [])),
            }

            # Add emotional context if available
            if self.emotional_model and self.profile.emodel:
                if self.profile.pad_text:
                    emotional_text = self.emotional_model.get_pad_text()
                    prompt_vars["emotionality"] = emotional_text
                else:
                    pad_values = self.emotional_model.get_pad().copy()
                    prompt_vars["emotionality"] = (
                        f"Pleasure: {pad_values['pleasure']:.4f}, "
                        f"Arousal: {pad_values['arousal']:.4f}, "
                        f"Dominance: {pad_values['dominance']:.4f}"
                    )
                    self.logger.debug("Adding PAD values to prompt")

                if self.profile.emotional_episodes:
                    episode = self.emotional_model.get_most_severe_episode_description()
                    prompt_vars["current_episodes"] = episode or ""
                    if episode:
                        self.logger.debug("Adding emotional episode to prompt")

            self.logger.debug("Finalizing prompt template")
            finalized_prompt = self.agent_prompt_template.invoke(input=prompt_vars)

            self.logger.debug("Invoking LLM with tools")
            response = self.llm_with_tools.invoke(input=finalized_prompt)
            self.logger.info("Generated response")

            state["messages"].append(response)

        except Exception as e:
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
            appraisal_type = self.profile.appraisal_type

            self.logger.info("Performing %s appraisal", appraisal_type)
            # Events are felt through the body and memories; the agent's own reply is only judged
            is_event = state["first_appraisal"]
            state["emotional_model"].appraise(
                input_text=str(input_text),
                recent_occurrence=state["recent_interaction"],
                conditions=state["conditions"] if is_event else None,
                recalled=state["recalled"] if is_event else None,
            )
            if judgement := getattr(state["emotional_model"], "last_appraisal", None):
                state["appraised_by"] = [*state["appraised_by"], judgement.source]
            if is_event:
                state["first_appraisal"] = False
                state["pad_before"] = state["emotional_model"].get_pad().copy()
            else:
                state["pad_after"] = state["emotional_model"].get_pad().copy()

        except Exception as e:
            raise AgentRuntimeError(operation="appraisal", message=e) from e
        else:
            return state

    def create_workflow(self) -> CompiledGraph:
        """Create and compile the agent workflow graph.

        Returns:
            A compiled LangGraph workflow.
        """
        self.logger.info("Creating workflow graph")
        workflow = StateGraph(self._get_state_class())

        # APPRAISAL
        workflow.add_node("reasoner", self.reasoner)

        # TOOLS
        if self.tools:
            workflow.add_node("tools", ToolNode(tools=self.tools))
            workflow.add_edge("tools", "reasoner")

        # PRE-APPRAISAL
        if self.profile.appraisal_type in {"both", "pre"}:
            workflow.add_node("pre_appraise", self.appraise)
            workflow.add_edge("pre_appraise", "reasoner")
            workflow.set_entry_point("pre_appraise")
        else:
            workflow.set_entry_point("reasoner")

        # POST-APPRAISAL
        if self.profile.appraisal_type in {"both", "post"}:
            workflow.add_node("post_appraise", self.appraise)
            workflow.add_edge("post_appraise", END)
            workflow.add_conditional_edges(
                source="reasoner",
                path=tools_condition,
                path_map={"tools": "tools", END: "post_appraise"},
            )
        else:
            workflow.add_conditional_edges(source="reasoner", path=tools_condition)

        try:
            self.logger.info("Compiling workflow graph")
            graph = workflow.compile(debug=self.verbose)
            self.logger.info("Workflow compilation successful")
        except Exception as e:
            raise AgentConfigError(component="Workflow compilation", message=e) from e
        return graph

    def run(
        self,
        chat_history: list[BaseMessage],
        recent_interaction: BaseMessage | None,
        *,
        conditions: dict[str, float] | None = None,
        recalled: list[ProcessedInteraction] | None = None,
    ) -> dict[str, Any]:
        """Run the agent with the given chat history.

        Args:
            chat_history: List of previous messages
            recent_interaction: Optional recent interaction to consider
            conditions: Sensor readings at the event
            recalled: Memories that the event brought back, best first

        Returns:
            Dictionary containing final message and metadata
        """
        thread_id = f"{self.profile.agent_id}_{self.call_count}"
        self.logger.info("Starting agent run")
        has_pre_appraisal = self.profile.appraisal_type in {"both", "pre"}
        # Initialize appropriate state
        if self.emotional_model:
            state = {
                "messages": chat_history,
                "plant_type": self.plant_type,
                "pad_before": PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
                "pad_after": PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
                "emotional_model": self.emotional_model,
                "first_appraisal": has_pre_appraisal,
                "recent_interaction": str(recent_interaction.content) if recent_interaction else None,
                "conditions": conditions or {},
                "recalled": recalled or [],
                "appraised_by": [],
            }
            self.logger.debug("Initialized emotional state")
        else:
            state = {
                "messages": chat_history,
                "plant_type": self.plant_type,
            }
            self.logger.debug("Initialized basic state")

        # Run workflow
        config = RunnableConfig(configurable={"thread_id": thread_id})
        self.logger.debug("Invoking agent workflow")
        try:
            output = self.app.invoke(input=state, config=config)
            self.logger.debug("Workflow completed successfully")
        except Exception as e:
            raise AgentRuntimeError(operation="execution", message=e) from e

        self.call_count += 1

        # Process results
        result = {
            "final_message": output["messages"][-1],
            "all_messages": output["messages"],
            "call_count": self.call_count,
        }

        # Add emotional data if available
        if has_pre_appraisal:
            result["pad_before"] = output.get("pad_before")
        if self.profile.appraisal_type in {"both", "post"}:
            result["pad_after"] = output.get("pad_after")
        if output.get("appraised_by"):
            result["appraised_by"] = output["appraised_by"]

        # Add tool usage and tool call/response info (old robust logic)
        tool_calls = []
        tool_responses = {}
        for msg in output["messages"]:
            # Tool calls (OpenAI tool calling format)
            tool_call_list = getattr(msg, "additional_kwargs", {}).get("tool_calls", [])
            if tool_call_list:
                for call in tool_call_list:
                    tool_info = {
                        "name": call.get("function", {}).get("name"),
                        "args": call.get("function", {}).get("arguments"),
                        "id": call.get("id"),
                        "type": call.get("type"),
                    }
                    tool_calls.append(tool_info)

            # Tool responses (ToolMessage)
            tool_call_id = getattr(msg, "tool_call_id", None)
            if tool_call_id and hasattr(msg, "content"):
                tool_responses[tool_call_id] = msg.content

        if tool_calls:
            result["tool_calls"] = tool_calls

        if tool_responses:
            result["tool_responses"] = tool_responses
        reasoning_blocks = []
        final_msg = result["final_message"]
        additional_kwargs = getattr(final_msg, "additional_kwargs", {})
        reasoning = additional_kwargs.get("reasoning")
        if reasoning and "summary" in reasoning:
            reasoning_blocks = [block["text"] for block in reasoning["summary"] if "text" in block]

        if reasoning_blocks:
            result["reasoning"] = reasoning_blocks

        return result

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create the prompt template for agent responses."""
        # Base system message
        system_message = """
        You are a {plant_type} experiencing life in your environment.

        You have access to various capabilities to sense and understand your surroundings.
        """

        if self.profile.emodel:
            if self.profile.pad_text:
                system_message += """
                Current state: {emotionality}
                """
            else:
                system_message += """
                Internal state (PAD): {emotionality}
                """
            if self.profile.emotional_episodes:
                system_message += """
                Current context: {current_episodes}
                """

        if self.profile.chroma:
            system_message += """
        Memories that came back to you just now, on their own:
        {recalled_memories}

        You have access to your stored memories and can recall past experiences using the following abilities:
        - Recall recent interactions to understand what has happened lately.
        - Remember specific details or events from your memory.
        - Search your memories by emotional content or similarity.
        - Memorize new experiences or information for future recall.

        Use these memory abilities when you need to reference the past, search for emotional context, or store new information.
        """

        system_message += """

        Respond naturally based on your current situation and available information. Never respond with numbers or code.
        Respond based on all your knowledge and experiences in natural language.
        """

        self.logger.debug("Created prompt template")

        return ChatPromptTemplate(
            [
                ("system", system_message),
                MessagesPlaceholder(variable_name="messages"),
            ],
        )

    @staticmethod
    def _describe_memories(recalled: list[ProcessedInteraction]) -> str:
        """Write recalled memories as lines for the prompt, with how each one felt."""
        lines = []
        for memory in recalled:
            felt = f" How it felt: {memory['felt']}" if memory.get("felt") else ""
            lines.append(f"- {memory['summary']}{felt}")
        return "\n".join(lines) or "Nothing in particular."

    def _get_state_class(self) -> type:
        """Returns appropriate state class based on capabilities."""
        if self.profile.emotional_model:
            self.logger.debug("Using EmotionalPlantState for workflow")
            return EmotionalPlantState
        self.logger.debug("Using BasePlantState for workflow")
        return BasePlantState
