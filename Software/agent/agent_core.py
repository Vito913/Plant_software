"""
Core agent functionality including plant agent implementation and checkpoint management.
"""

import logging
from typing import Any, TypeVar

from langchain.callbacks.base import BaseCallbackHandler
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables.config import RunnableConfig

from errors import AgentRuntimeError
from logging_config import get_component_logger
from used_types import (
    AgentProfile,
    BasePlantState,
    EmotionalPlantState,
    PadValues,
    PlantState,
)

from .agent_workflow import AgentWorkflowManager

StateType = TypeVar("StateType", BasePlantState, EmotionalPlantState)

# Message type mapping for checkpoint serialization
MESSAGE_TYPES = {
    "AIMessage": AIMessage,
    "HumanMessage": HumanMessage,
    "SystemMessage": SystemMessage,
    "ToolMessage": ToolMessage,
}


class PlantAgent:
    """
    Plant agent with reasoning, emotional capabilities, and checkpointing support.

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
        stream_handler: BaseCallbackHandler | None = None,
    ) -> None:
        """
        Initialize a new plant agent.

        Args:
            profile: Agent profile containing configuration and capabilities
            checkpoint_dir: Directory for storing checkpoints
            stream_handler: Optional handler for streaming output
        """
        self.logger = get_component_logger("agent", level=logging.INFO)
        self.profile = profile
        self.plant_type = profile.plant_type
        self.agent_id = profile.agent_id
        self.llm = profile.llm
        self.call_count = 0
        self.tools = profile.tools or []
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.emotional_model = profile.emotional_model
        self.stream_handler = stream_handler


        # Create workflow manager
        self.workflow_manager = AgentWorkflowManager(
            reasoner=self.reasoner,
            appraiser=self.appraise if profile.emotional_model else None,
            tools=self.tools,
            profile=profile,
            # checkpoint_manager=self.checkpoint_manager,
        )
        self.app = self.workflow_manager.create_workflow(
            agent_id=self.agent_id, stream_handler=stream_handler
        )

        # Create prompt template
        self.agent_prompt_template = self._create_prompt_template()

        self.logger.info(
            "Initialized plant agent",
            extra={
                "agent_id": self.agent_id,
                "plant_type": self.plant_type,
                "agent_type": self.profile.agent_type.value,
                "emodel": bool(self.profile.emotional_model),
            },
        )

    def reasoner(self, state: PlantState) -> PlantState:
        """
        Core reasoning functionality that processes input and generates responses.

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
            }

            # Add emotional context if available
            if self.emotional_model and self.profile.emodel:
                if self.profile.pad_text:
                    prompt_vars["emotionality"] = self.emotional_model.get_pad_text()
                else:
                    pad_values = self.emotional_model.get_pad()
                    prompt_vars["emotionality"] = (
                        f"Pleasure: {pad_values['pleasure']:.4f}, "
                        f"Arousal: {pad_values['arousal']:.4f}, "
                        f"Dominance: {pad_values['dominance']:.4f}"
                    )

                if self.profile.emotional_episodes:
                    prompt_vars["current_episodes"] = (
                        self.emotional_model.get_most_severe_episode_description() or ""
                    )

            finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)
            response = self.llm_with_tools.invoke(finalized_prompt)
            state["messages"].append(response)

            return state

        except Exception as e:
            raise AgentRuntimeError("reasoning", str(e))

    def appraise(self, state: EmotionalPlantState) -> EmotionalPlantState:
        """
        Perform emotional appraisal of the current state.

        Args:
            state: Current emotional state

        Returns:
            Updated state with new emotional values
        """
        try:
            self.logger.info("Performing appraisal")
            input_text = state["messages"][-1].content
            state["emotional_model"].appraise(str(input_text))

            if state["first_appraisal"]:
                state["first_appraisal"] = False
                state["pad_before"] = state["emotional_model"].get_pad()
            return state

        except Exception as e:
            raise AgentRuntimeError("appraisal", str(e))

    def run(self, chat_history: list[BaseMessage]) -> dict[str, Any]:
        """
        Run the agent with the given chat history.

        Args:
            chat_history: List of previous messages

        Returns:
            Dictionary containing final message and metadata
        """
        self.logger.info("Starting agent run. Call count: %s", self.call_count)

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
        else:
            state = {
                "messages": chat_history,
                "plant_type": self.plant_type,
                "step_count": 1,
            }

        # Run workflow
        config = RunnableConfig(
            configurable={"thread_id": f"{self.agent_id}_{self.call_count}"}
        )
        try:
            output = self.app.invoke(input=state, config=config)
        except Exception:
            raise AgentRuntimeError("execution", "No output from agent")

        self.call_count += 1

        # Process results
        result = {
            "final_message": output["messages"][-1],
            "metadata": {
                "thread_id": f"{self.agent_id}_{self.call_count}",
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

        return result

    # def save_checkpoint(self, state: PlantState) -> str:
    #     """Save current agent state as a checkpoint."""
    #     return self.checkpoint_manager.save_checkpoint(self.agent_id, state)

    # def load_checkpoint(self, checkpoint_id: str) -> PlantState:
    #     """Load agent state from a checkpoint."""
    #     return self.checkpoint_manager.load_checkpoint(checkpoint_id)

    # def list_checkpoints(self) -> list[str]:
    #     """List available checkpoints for this agent."""
    #     return self.checkpoint_manager.list_checkpoints(self.agent_id)

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create the prompt template for agent responses."""
        # Base system message
        system_message = """
        You are a sentient {plant_type}. Your task is to think of responses that this plant would give based on your surroundings.  
        The plant has the ability to sense its environment and that will be given to you as text input.  
        If the message comes from system then this is used for introspection, if the user sends you a message you need to respond to it directly.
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
        Share only what feels meaningful, avoiding excessive detail and technical detail or exact values.
        """
        return ChatPromptTemplate(
            [
                ("system", system_message),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )


def create_agent(profile: AgentProfile, *args, **kwargs) -> PlantAgent:
    """
    Create a PlantAgent from an agent profile.

    Args:
        profile: Agent profile containing configuration and capabilities
        *args, **kwargs: Additional arguments passed to PlantAgent constructor

    Returns:
        Configured PlantAgent instance
    """
    return PlantAgent(profile=profile, *args, **kwargs)
