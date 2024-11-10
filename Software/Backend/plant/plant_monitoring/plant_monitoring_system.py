"""Used to create a PlantMonitoringSystem class that monitors plant conditions"""
import json
import logging
import threading
import time
from datetime import datetime, timedelta
from queue import Empty, Queue
from typing import Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI

from agent.agent_types import AgentConfig, AgentType, create_agent, get_agent_capabilities
from database.chroma_manager import ChromaManager
from database.database import Database
from agent.emotional_model import EmotionalResponse, PadValues
from plant_monitoring.flagger import (
    Flags,
    check_environmental_status,
    check_immediate_conditions,
    check_trends,
)
from helpers import add_message_to_db, get_time, manage_memory, process_flags


class PlantMonitoringSystem:
    """PlantMonitoringSystem monitors plant conditions,
    interacts with users, and manages an AI agent for plant care.
    """

    def __init__(
        self,
        plant_id: int,
        plant_type: str,
        agent_type: str,
        llm: ChatOpenAI,
        db: Database,
        emotional_model: EmotionalResponse | None = None,
        chroma_manager: ChromaManager | None = None,
        tools: list[Callable] | None = None,
    ):
        self.logger = logging.getLogger(f"PlantMonitoringSystem-{plant_id}")
        self.running = False

        # Plant information
        self.plant_id = plant_id
        self.plant_type = plant_type

        # Services
        self.db = db
        self.llm = llm

        # Get agent capabilities
        self.agent_type = AgentType(agent_type)
        self.capabilities = get_agent_capabilities(self.agent_type)

        # Initialize chat history management
        self.max_history = 15 if not self.capabilities.memory_enabled else 8
        self.chat_history: list[BaseMessage] = []
        self.summarized_history: BaseMessage | None = (
            None
            if not self.capabilities.memory_enabled
            else AIMessage(content="You just awoke from a slumber")
        )

        # Validate and initialize optional components based on capabilities
        if self.capabilities.pad_values and not emotional_model:
            raise ValueError(
                "Emotional model required for agents with PAD capabilities"
            )
        if self.capabilities.memory_enabled and not chroma_manager:
            raise ValueError(
                "Chroma manager required for agents with memory capability"
            )

        # Initialize optional components
        self.emotional_model = emotional_model
        self.chroma_manager = chroma_manager

        # Initialize agent using configuration pattern
        agent_config = AgentConfig(
            plant_id=self.plant_id,
            plant_type=self.plant_type,
            llm=self.llm,
            capabilities=self.capabilities,
            emotional_model=self.emotional_model,
            selected_tools=tools,
            chroma_manager=self.chroma_manager,
        )

        self.agent = create_agent(agent_config)

        # Shared data structures
        self.shared_queue: Queue[Flags] = Queue()
        self.recent_flags: list[tuple[list[str], datetime]] = []

        # Initialize timing variables
        self.last_run_mins_five = datetime.now() - timedelta(minutes=5)
        self.nothing_for_thirty = datetime.now()
        self.every_ten = datetime.now()
        self.last_watered = datetime.now() - timedelta(hours=1)

    def run(self):
        """Starts the main loop and threads for message processing and flag checking."""
        self.running = True

        if self.agent_type == "complex":
            process_thread = threading.Thread(target=self.process_messages, daemon=True)
            flag_thread = threading.Thread(target=self.check_flags, daemon=True)

            # Start the threads
            process_thread.start()
            flag_thread.start()

        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt received. Exiting.")
        except RuntimeError as e:
            self.logger.error("Runtime error in main loop: %s", str(e))
        except ValueError as e:
            self.logger.error("Value error in main loop: %s", str(e))
        finally:
            self.running = False
            if self.agent_type == "complex":
                if process_thread.is_alive():
                    process_thread.join()
                if flag_thread.is_alive():
                    flag_thread.join()
                if self.chroma_manager and self.emotional_model:
                    # Save final state to Chroma
                    final_state = {
                        "chat_history": self.chat_history,
                        "summarized_history": self.summarized_history,
                    }

                    pad_values = self.emotional_model.get_highest_severity_pad()
                    self.chroma_manager.add_interaction(
                        time=get_time().strftime("%Y-%m-%d %H:%M:%S"),
                        emotionality=pad_values,
                        summary=f"Final state:{json.dumps(final_state)}"
                    )
                    self.logger.info("Final state saved to Chroma")

    def process_messages(self, return_message: bool = False) -> str | None:
        """Processes messages from the shared queue based on agent type.

        Args:
            return_message: Whether to return the processed message.

        Returns:
            Optional[str]: Processed message if return_message is True, None otherwise.

        Raises:
            ValueError: If agent configuration is invalid
        """
        self.logger.info("Starting message processing")

        while self.running:
            try:
                one_dict = self.shared_queue.get(timeout=1)
                self.logger.debug("Popped message from shared_queue: %s", one_dict)

                match self.agent_type:
                    case AgentType.COMPLEX | AgentType.PAD_COMPLEX:
                        message = self.process_complex_agent(one_dict)
                    case AgentType.SENSOR_RAW:
                        message = self.process_raw_agent(one_dict)
                    case _:
                        message = self.process_basic_agent(one_dict)

                if return_message:
                    return message

            except Empty:
                continue
            except (ValueError, RuntimeError) as e:
                self.logger.error("Error processing message: %s", e)
                if return_message:
                    return f"Error: {str(e)}"

        self.logger.info("Exiting message processing")
        return None

    def process_raw_agent(self, raw_data: Flags) -> str:
        """Process messages for raw sensor agents."""
        if not raw_data:
            raise ValueError("No data to process")

        # Pass raw sensor data directly
        content = str(raw_data)
        new_message = AIMessage(content=content)
        self._manage_chat_history(new_message)

        # Get agent response
        agent_output = self.agent.run(chat_history=self.chat_history)
        if not agent_output or "final_message" not in agent_output:
            raise ValueError("Invalid agent output")

        return str(agent_output["final_message"])

    def process_basic_agent(self, flags: Flags) -> str:
        """Process messages for basic agents."""
        if not flags or "flag" not in flags:
            raise ValueError("Invalid flag format")

        # Process into simple English
        content = process_flags(flags, self.llm)
        if not content or not isinstance(content, tuple):
            raise ValueError("Invalid flag processing result")

        message_content, _ = content
        new_message = AIMessage(content=message_content)
        self._manage_chat_history(new_message)

        # Get agent response
        agent_output = self.agent.run(chat_history=self.chat_history)
        if not agent_output or "final_message" not in agent_output:
            raise ValueError("Invalid agent output")

        return str(agent_output["final_message"])

    def _manage_chat_history(self, new_message: BaseMessage) -> None:
        """Manages chat history based on agent capabilities with type safety."""
        if new_message is None:
            raise ValueError("Cannot add None message to history")

        self.chat_history.append(new_message)

        if self.capabilities.memory_enabled:
            if not self.chroma_manager:
                raise ValueError("Chroma manager required for memory management")
            if not self.emotional_model:
                raise ValueError("Emotional model required for memory management")

            try:
                if self.summarized_history is None:
                    raise ValueError("No summarized history history")
                self.chat_history, new_summary = manage_memory(
                    chat_history=self.chat_history,
                    chroma_manager=self.chroma_manager,
                    summarized_history=self.summarized_history,
                    emodel=self.emotional_model,
                    llm=self.llm,
                )

                # Type-safe assignment of summary
                if new_summary is not None:
                    self.summarized_history = new_summary

            except (ValueError, RuntimeError) as e:
                self.logger.error("Memory management error: %s", str(e))
                # Fallback to simple history management
                if len(self.chat_history) > self.max_history:
                    self.chat_history = self.chat_history[-self.max_history :]
        else:
            # Simple history truncation for basic agents
            if len(self.chat_history) > self.max_history:
                self.chat_history = self.chat_history[-self.max_history :]

    def _get_pad_values(self) -> PadValues:
        """Safely get PAD values with type checking."""
        if not self.capabilities.pad_values:
            self.logger.warning("Model does not support PAD values")
            raise ValueError("PAD values not supported")
        if not self.emotional_model:
            self.logger.warning(
                "PAD values requested but emotional model not available"
            )
            raise ValueError(
                "Emotional model not available even though PAD values are supported"
            )
        try:
            return self.emotional_model.get_highest_severity_pad()
        except Exception as e:
            self.logger.error("Error getting PAD values: %s", str(e))
            raise ValueError(f"PAD values retrieval failed {e}") from e

    def process_complex_agent(self, one_dict: Flags) -> str:
        """Processes a message using the agent."""
        if not one_dict or "flag" not in one_dict:
            raise ValueError("Invalid flag format")

        # Process flags based on input type
        if self.capabilities.input_type == "processed":
            result = process_flags(one_dict, llm=self.llm)
            if result is None:
                return "No flags to process"
            content, sender = result
        else:
            # For raw input agents, pass sensor data directly
            content = str(one_dict)
            sender = "system"

        new_message = (
            HumanMessage(content=content)
            if sender == "human"
            else AIMessage(content=content)
        )
        self._manage_chat_history(new_message)

        # Add message to database with PAD values if enabled
        pad_values = (
            self.emotional_model.get_highest_severity_pad()
            if self.capabilities.pad_values and self.emotional_model
            else None
        )
        if pad_values is None:
            self.logger.warning("PAD values not available")
            pad_values = PadValues(pleasure=0, arousal=0, dominance=0)
        add_message_to_db(
            db=self.db,
            plant_id=self.plant_id,
            content=content,
            sender=sender if sender != "environment" else "system",
            pad_values=pad_values,
        )

        # Get agent response
        try:
            agent_output = self.agent.run(chat_history=self.chat_history)
            string_message = str(agent_output["final_message"])
        except Exception as e:
            self.logger.error("Agent processing error: %s", str(e))
            raise ValueError("Agent processing failed") from e

        # Process agent response
        ai_message = AIMessage(content=string_message)
        self._manage_chat_history(ai_message)

        # Save AI response to database
        add_message_to_db(
            db=self.db,
            plant_id=self.plant_id,
            content=string_message,
            sender="ai",
            pad_values=pad_values,
            summary=False,
        )

        # Save summary if changed and memory enabled
        if (
            self.capabilities.memory_enabled
            and self.summarized_history
            and isinstance(self.summarized_history.content, str)
        ):
            add_message_to_db(
                db=self.db,
                plant_id=self.plant_id,
                content=self.summarized_history.content,
                sender="ai",
                pad_values=pad_values,
                summary=True,
            )

        return string_message

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags."""
        self.logger.info("Starting flag checking")

        while self.running:
            current_time = datetime.now()

            # Process immediate conditions (checked every 10 seconds)
            if (current_time - self.every_ten).seconds > 10:
                self._process_immediate_flags(current_time)

            # Check environmental status (every 5 minutes)
            if (current_time - self.last_run_mins_five).seconds >= 300:
                self._process_environmental_flags(current_time)

            # Check trends (every hour)
            if (current_time - self.every_ten).seconds > 3600:
                self._process_trend_flags(current_time)

            # Check for inactivity (every 30 minutes)
            self._check_inactivity(current_time)

            # Clean up old flags (older than 1 hour)
            self._cleanup_flags(current_time)

            time.sleep(1)

        self.logger.info("Exiting flag checking")

    def _process_immediate_flags(self, current_time: datetime) -> None:
        """Processes immediate condition flags.

        Args:
            current_time: The current datetime.
        """
        immediate_flags = check_immediate_conditions(self.db, self.plant_id)
        if immediate_flags:
            self._add_flags(immediate_flags, current_time)
            self.every_ten = current_time
        else:
            self.logger.debug("No immediate flags to process")

    def _process_environmental_flags(self, current_time: datetime) -> None:
        """Processes environmental status flags.

        Args:
            current_time: The current datetime.
        """
        env_flags = check_environmental_status(
            self.db, self.plant_id, self.last_watered, self.recent_flags
        )
        if env_flags:
            self._add_flags(env_flags, current_time)
            for flag in env_flags:
                if "flag" in flag and flag["flag"] and "wat" in flag["flag"]:
                    self.last_watered = current_time
            self.last_run_mins_five = current_time
        else:
            self.logger.debug("No environmental flags to process")

    def _process_trend_flags(self, current_time: datetime) -> None:
        """Processes trend analysis flags.

        Args:
            current_time: The current datetime.
        """
        trend_flags = check_trends(self.db, self.plant_id)
        if trend_flags:
            self._add_flags(trend_flags, current_time)
            self.every_ten = current_time
        else:
            self.logger.debug("No trend flags to process")

    def _check_inactivity(self, current_time: datetime) -> None:
        """Checks for inactivity and adds boredom flag if needed.

        Args:
            current_time: The current datetime.
        """
        if (current_time - self.nothing_for_thirty).seconds >= 1800:
            self.logger.info("Nothing to do for 30 minutes")
            self._add_flags({"flag": ["huh"]}, current_time)

    def _cleanup_flags(self, current_time: datetime) -> None:
        """Removes flags older than 1 hour.

        Args:
            current_time: The current datetime.
        """
        self.recent_flags = [
            (flag, flag_time)
            for flag, flag_time in self.recent_flags
            if (current_time - flag_time).seconds <= 3600
        ]

    def _add_flags(self, flags: list[Flags] | Flags, current_time: datetime) -> None:
        """Adds multiple flags as a single message to the shared queue.

        Args:
            flags: list of flags to process.
            current_time: The current datetime.
        """
        # Check if flags is a single flag
        if not isinstance(flags, list):
            if "flag" in flags:
                self.recent_flags.append((flags["flag"], current_time))
                self.nothing_for_thirty = current_time
                return
            else:
                self.logger.warning("Flag does not contain 'flag' key")

        # Check if flags is a list of flags
        combined_flags: list[str] = []
        for flag in flags:
            if not isinstance(flag, dict) or "flag" not in flag:
                self.logger.warning("Invalid flag format: %s", flag)
                continue
            flag_value = flag["flag"]
            if isinstance(flag_value, list):
                combined_flags.extend(flag_value)
            else:
                self.logger.warning("Invalid flag value type: %s", type(flag_value))

        if combined_flags and len(combined_flags) > 0:
            self.shared_queue.put({"flag": combined_flags})
            self.recent_flags.append((combined_flags, current_time))
            self.nothing_for_thirty = current_time
        else:
            self.logger.warning("No flags to add to queue")
