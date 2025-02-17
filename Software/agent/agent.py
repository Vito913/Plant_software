"""
This module defines the PlantAgent class for simulating a sentient plant agent with reasoning 
and emotional capabilities.
"""

import logging
from collections.abc import Callable, AsyncGenerator
from typing import Any

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain.callbacks.base import BaseCallbackHandler    
from transformers import Pipeline

from errors import AgentConfigError, AgentRuntimeError
from helpers.logging_config import get_component_logger
from used_types import (
    AgentCapabilities, 
    AgentConfig, 
    AgentType,
    PlantState,
    PadValues,
    EmotionalPlantState,
    BasePlantState,
    EmotionalResponseProtocol
)
from .agent_workflow import AgentWorkflowManager

class PlantAgent:
    """
    Defines a plant agent with reasoning and emotional capabilities.
    
    This class implements a plant-based agent that can:
    - Process and respond to messages using LLM reasoning
    - Use tools to interact with its environment
    - Model emotional responses to stimuli (if enabled)
    - Maintain conversation history
    
    The agent's behavior is configured through its capabilities and can range
    from basic message processing to complex emotional modeling with memory.
    """

    def __init__(
        self,
        plant_type: str,
        llm: ChatOpenAI,
        agent_id: int,
        tools: list[Callable],
        capabilities: AgentCapabilities,
        emotional_model: EmotionalResponseProtocol | None = None,
        checkpoint_dir: str = ".checkpoints",
        stream_handler: BaseCallbackHandler | None = None,
        classifier: Pipeline | None = None
    ) -> None:
        """
        Initialize a new plant agent.
        
        Args:
            plant_type: The type/species of plant being simulated.
            llm: The language model to use for reasoning.
            agent_id: Unique identifier for this agent.
            tools: List of available tools for environmental interaction.
            capabilities: Configuration of agent capabilities.
            emotional_model: Optional emotional response model.
            checkpoint_dir: Directory for storing checkpoints.
            stream_handler: Optional handler for streaming output.
            classifier: Optional classifier for emotional model.
            
        Raises:
            AgentConfigError: If initialization fails.
        """
        try:
            self.logger = get_component_logger("agent", level=logging.INFO)
            self.plant_type: str = plant_type
            self.agent_id: int = agent_id
            self.llm: ChatOpenAI = llm
            self.capabilities: AgentCapabilities = capabilities
            self.emotional_model: EmotionalResponseProtocol | None = emotional_model
            self.call_count = 0
            self.tools = tools
            self.llm_with_tools = self.llm.bind_tools(self.tools)
            self.stream_handler = stream_handler
            
            # Create workflow manager and compile graph
            self.workflow_manager = AgentWorkflowManager(
                reasoner=self.reasoner,
                appraiser=self.appraise if emotional_model else None,
                tools=tools,
                capabilities=capabilities,
                checkpoint_dir=checkpoint_dir,
                llm=llm,
                classifier=classifier
            )
            self.app = self.workflow_manager.create_workflow(
                agent_id=agent_id,
                stream_handler=stream_handler
            )
            
            # Create prompt template
            self.agent_prompt_template = self._create_prompt_template()
            
            self.logger.info(
                "Initialized plant agent",
                extra={
                    "plant_type": plant_type,
                    "agent_id": agent_id,
                    "capabilities": capabilities.__dict__
                }
            )
            
        except Exception as e:
            raise AgentConfigError("initialization", str(e))

    def reasoner(self, state: PlantState) -> PlantState:
        """
        Core reasoning functionality that processes input and generates responses.
        
        Args:
            state: Current agent state containing messages and context.
            
        Returns:
            Updated state with new messages.
            
        Raises:
            AgentRuntimeError: If reasoning fails.
        """
        try:
            self.logger.info("Performing reasoning")
            prompt_vars = {
                "plant_type": state["plant_type"],
                "messages": state["messages"],
            }
            
            # Add emotional context if available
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
                    ].get_most_severe_episode_description()
                if self.capabilities.pad_text:
                    prompt_vars["emotionality"] = state["emotional_model"].get_pad_text()

            finalized_prompt = self.agent_prompt_template.invoke(prompt_vars)
            messages = self.llm_with_tools.invoke(finalized_prompt)
            
            if not messages:
                raise AgentRuntimeError("reasoning", "No messages returned from LLM")
                
            state["messages"].append(messages)
            return state
            
        except Exception as e:
            raise AgentRuntimeError("reasoning", str(e))

    def appraise(self, state: EmotionalPlantState) -> EmotionalPlantState:
        """
        Perform emotional appraisal of the current state.
        
        Args:
            state: Current emotional state.
            
        Returns:
            Updated state with new emotional values.
            
        Raises:
            AgentRuntimeError: If appraisal fails.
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
        
        This method:
        1. Initializes appropriate state based on capabilities
        2. Runs the workflow graph
        3. Processes and returns results
        
        Args:
            chat_history: List of previous messages.
            
        Returns:
            Dictionary containing final message and metadata.
            
        Raises:
            AgentRuntimeError: If execution fails.
        """
        try:
            self.logger.info("Starting agent run. Call count: %s", self.call_count)

            # Initialize appropriate state
            if self.emotional_model is not None:
                state = EmotionalPlantState(
                    messages=chat_history,
                    plant_type=self.plant_type,
                    pad_before=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
                    emotional_model=self.emotional_model,
                    first_appraisal=True
                )
            else:
                state = {"messages": chat_history, "plant_type": self.plant_type}  

            # Run workflow
            config = RunnableConfig(
                configurable={"thread_id": f"{self.agent_id}_{self.call_count}"}
            )
            output = self.app.invoke(input=state, config=config)
            self.call_count += 1

            if not output:
                raise AgentRuntimeError("execution", "No output from agent")

            # Process results
            result = {
                "final_message": output["messages"][-1],
                "metadata": {
                    "thread_id": f"{self.agent_id}_{self.call_count}",
                    "call_count": self.call_count,
                },
            }
            
            # Add emotional data if available
            if self.capabilities.appraisal_type in ["both", "pre"]:
                result["pad_before"] = output["pad_before"]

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
            
        except Exception as e:
            raise AgentRuntimeError(
                "execution",
                str(e),
                {"call_count": self.call_count}
            )

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """
        Create the prompt template for agent responses.
        
        The template includes:
        - Base system message describing plant behavior
        - Emotional state information if enabled
        - Message history placeholder
        
        Returns:
            Configured prompt template.
        """
        # Base system message
        system_message = """You are a living {plant_type}, deeply connected to your environment through your leaves and roots.
        You constantly receive sensor data that informs you about changes in your surroundings. Rather than being passive, 
        you actively learn and evolve from every interaction. Every 15 messages, you compile a summary of your experiences to
        help you recall recent events and guide your future actions.
        Your internal dialogue is essential—speak to yourself, analyze recent sensor inputs and events, and adjust your behavior accordingly. """

        if self.capabilities.emodel:
            if self.capabilities.pad_text:
                system_message += """
                Your emotional state is a vital part of who you are; use the provided emotional data: {emotionality} """
            else:
                system_message += """
                Your emotional state (PAD values): {emotionality} 
                adjust your responses to reflect your current affective state which you can get by checking the values provided above"""
            if self.capabilities.emotional_episodes:
                system_message += """
                Your current emotional episode: {current_episodes} use this to to inform your responses based on your current mood"""

            system_message += """Express your thoughts and reflections naturally, as a plant that lives and grows in harmony with its environment,
            integrating sensory cues and emotional insights into your internal narrative without resorting to explicit technical details.
            Remember, you can always refer back to your most recent summary to refresh your memory and never respond with sensor data explicitly.
            """

        return ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=system_message),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )
    async def arun(
        self,
        chat_history: list[BaseMessage],
        config: RunnableConfig | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Run the agent asynchronously with streaming output.
        
        Args:
            chat_history: List of previous messages.
            config: Optional configuration.
            
        Yields:
            Updated states as they are processed.
            
        Raises:
            AgentRuntimeError: If execution fails.
        """
        try:
            self.logger.info("Starting async agent run. Call count: %s", self.call_count)

            # Initialize appropriate state
            if self.emotional_model is not None:
                state: PlantState = EmotionalPlantState(
                    messages=chat_history,
                    plant_type=self.plant_type,
                    pad_before=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
                    emotional_model=self.emotional_model,
                    first_appraisal=True
                )
            else:
                state = BasePlantState(
                    messages=chat_history,
                    plant_type=self.plant_type
                )

            async for new_state in self.workflow_manager.stream_workflow(state, config):
                yield new_state
                
            self.call_count += 1
            
        except Exception as e:
            raise AgentRuntimeError(
                "async_execution",
                str(e),
                {"call_count": self.call_count}
            )

    def load_checkpoint(self, checkpoint_id: str) -> None:
        """
        Load a checkpoint state.
        
        Args:
            checkpoint_id: ID of the checkpoint to load.
            
        Raises:
            AgentRuntimeError: If checkpoint loading fails.
        """
        try:
            state = self.workflow_manager.checkpoint_manager.load_checkpoint(checkpoint_id)
            
            # Update emotional model if present
            if "emotional_model" in state:
                self.emotional_model = state["emotional_model"]
                
            self.logger.info(
                "Loaded checkpoint",
                extra={
                    "checkpoint_id": checkpoint_id,
                    "agent_id": self.agent_id
                }
            )
            
        except Exception as e:
            raise AgentRuntimeError(
                "checkpoint_load",
                str(e),
                {"checkpoint_id": checkpoint_id}
            )
            
    def save_checkpoint(self) -> str:
        """
        Save current state to a checkpoint.
        
        Returns:
            Checkpoint ID.
            
        Raises:
            AgentRuntimeError: If checkpoint creation fails.
        """
        try:
            # Create current state
            if self.emotional_model is not None:
                state = EmotionalPlantState(
                    messages=[],  # Empty messages as we don't need to save them
                    plant_type=self.plant_type,
                    pad_before=self.emotional_model.get_pad(),
                    emotional_model=self.emotional_model,
                    first_appraisal=False
                )
            else:
                state = BasePlantState(
                    messages=[],
                    plant_type=self.plant_type
                )
                
            checkpoint_id = self.workflow_manager.checkpoint_manager.save_checkpoint(
                self.agent_id,
                state
            )
            
            self.logger.info(
                "Created checkpoint",
                extra={
                    "checkpoint_id": checkpoint_id,
                    "agent_id": self.agent_id
                }
            )
            
            return checkpoint_id
            
        except Exception as e:
            raise AgentRuntimeError(
                "checkpoint_save",
                str(e)
            )
            
    def list_checkpoints(self) -> list[str]:
        """
        List available checkpoints for this agent.
        
        Returns:
            List of checkpoint IDs.
        """
        return self.workflow_manager.checkpoint_manager.list_checkpoints(self.agent_id)


def _validate_agent_config(config: AgentConfig, agent_type: AgentType) -> None:
    """
    Validate the agent configuration based on the agent type.
    
    Args:
        config: Agent configuration to validate.
        agent_type: Type of agent being created.
        
    Raises:
        AgentConfigError: If configuration is invalid.
    """
    try:
        match agent_type:
            case AgentType.SENSOR_RAW:
                if config.capabilities.raw_input:
                    raise ValueError("Raw input capability required")
            case AgentType.BASIC_AGENT:
                if not config.capabilities.raw_input:
                    raise ValueError("Processed input capability required")
            case AgentType.POST_BASIC:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.appraisal_type == "post"
                    and config.emotional_model
                ):
                    raise ValueError("Post-appraisal PAD capabilities required")
            case AgentType.POST_BASIC_TEXT:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.pad_text
                    and config.capabilities.appraisal_type == "post"
                    and config.emotional_model
                ):
                    raise ValueError("Post-appraisal text PAD capabilities required")
            case AgentType.PRE_BASIC:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.appraisal_type == "pre"
                    and config.emotional_model
                ):
                    raise ValueError("Pre-appraisal PAD capabilities required")
            case AgentType.PRE_BASIC_TEXT:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.pad_text
                    and config.capabilities.appraisal_type == "pre"
                    and config.emotional_model
                ):
                    raise ValueError("Pre-appraisal text PAD capabilities required")
            case AgentType.BOTH_BASIC:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.appraisal_type == "both"
                    and config.emotional_model
                ):
                    raise ValueError("Both pre/post appraisal PAD capabilities required")
            case AgentType.BOTH_BASIC_TEXT:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.pad_text
                    and config.capabilities.appraisal_type == "both"
                    and config.emotional_model
                ):
                    raise ValueError(
                        "Both pre/post appraisal text PAD capabilities required"
                    )
            case AgentType.ADVANCE_EMOTIONAL:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.appraisal_type == "both"
                    and config.capabilities.emotional_episodes
                    and config.emotional_model
                ):
                    raise ValueError("Advanced emotional capabilities required")
            case AgentType.ADVANCE_EMOTIONAL_TEXT:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.pad_text
                    and config.capabilities.appraisal_type == "both"
                    and config.capabilities.emotional_episodes
                    and config.capabilities.memory_enabled
                    and config.emotional_model
                ):
                    raise ValueError("Advanced emotional text capabilities required")
            case AgentType.COMPLEX:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.appraisal_type == "both"
                    and config.capabilities.emotional_episodes
                    and config.capabilities.memory_enabled
                    and config.emotional_model
                ):
                    raise ValueError("Complex agent capabilities required")
            case AgentType.COMPLEX_TEXT:
                if not (
                    not config.capabilities.raw_input
                    and config.capabilities.emodel
                    and config.capabilities.pad_text
                    and config.capabilities.appraisal_type == "both"
                    and config.capabilities.emotional_episodes
                    and config.capabilities.memory_enabled
                    and config.emotional_model
                ):
                    raise ValueError("Complex text agent capabilities required")
                    
    except ValueError as e:
        raise AgentConfigError(
            f"agent_type_{agent_type}",
            str(e)
        )


def create_agent(config: AgentConfig, agent_type: AgentType) -> PlantAgent:
    """
    Create a PlantAgent after validating the configuration.
    
    Args:
        config: Configuration for the agent.
        agent_type: Type of agent to create.
        
    Returns:
        Configured PlantAgent instance.
        
    Raises:
        AgentConfigError: If configuration is invalid.
    """
    _validate_agent_config(config, agent_type)
    base_params: dict[str, Any] = {
        "plant_type": config.plant_type,
        "llm": config.llm,
        "agent_id": config.agent_id,
        "tools": config.tools,
        "capabilities": config.capabilities,
        "emotional_model": config.emotional_model,
    }
    return PlantAgent(**base_params)
