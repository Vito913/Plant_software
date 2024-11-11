"""Used to create a PlantMonitoringSystem class that monitors plant conditions"""
import json
import logging
import threading
import time
from datetime import datetime, timedelta
from queue import Empty, Queue
from typing import Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from agent.agent import create_agent
from agent.types import AgentConfig, AgentType
from database.database import Database
from helpers import (add_message_to_db_with_pad, add_simple_message_to_db,
                     get_current_readings, get_time, manage_chat_history,
                     process_flags)
from plant_monitoring.flagger import (check_environmental_status,
                                      check_immediate_conditions, check_trends)
from plant_monitoring.types import Flags


class PlantMonitoringSystem:
    """PlantMonitoringSystem monitors plant conditions,
    interacts with users, and manages an AI agent for plant care.
    """

    def __init__(
        self,
        plant_id: int,
        plant_type: str,
        db: Database,
        agent_config: AgentConfig,
        tools: list[Callable],
    ):
        self.logger = logging.getLogger(f"PlantMonitoringSystem-{plant_id}")
        self.running = False

        # Plant information
        self.plant_id = plant_id
        self.plant_type = plant_type
        self.max_history = 15
        # Services
        self.db = db

        # Store agent configuration
        self.agent_config = agent_config

        # Initialize agent
        self.agent = create_agent(agent_config)

        # Bind tools to the agent's LLM if tools are available
        self.tools = tools or []

        # Shared data structures
        self.shared_queue: Queue[Flags] = Queue()
        self.recent_flags: list[tuple[list[str], datetime]] = []
        self.chat_history: list[BaseMessage] = []
        if agent_config.capabilities.agent_type in {
            AgentType.COMPLEX, AgentType.PAD_COMPLEX
        }:
            self.summarized_history = AIMessage(content="You just awoke from your slumber.")
        else:
            self.summarized_history = None
        # Initialize timing variables
        self.last_run_mins_five = datetime.now() - timedelta(minutes=5)
        self.nothing_for_thirty = datetime.now()
        self.every_ten = datetime.now()
        self.last_watered = datetime.now() - timedelta(hours=1)


    # Use self.agent_config.capabilities where needed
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

            except Empty:
                continue
            try:
                match self.agent_config.capabilities.agent_type:
                    case AgentType.COMPLEX | AgentType.PAD_COMPLEX:
                        message = self.process_complex_agent(one_dict)
                    case AgentType.SENSOR_RAW:
                        message = self.process_raw_agent()
                    case _:
                        message = self.process_basic_agent(one_dict)
                if return_message:
                    return message
            except (ValueError, RuntimeError) as e:
                self.logger.error("Error processing message: %s", e)
                if return_message:
                    return f"Error: {e}"
                else:
                    raise e
        self.logger.info("Exiting message processing")
        return None

    def process_raw_agent(self) -> str | None:
        raw_data = get_current_readings(self.db, 1)
        if raw_data is None:
            self.logger.warning("No sensor data available")
            string_sensor_data = "No sensor data available"
        else:
            string_sensor_data = str(raw_data)
        new_message = AIMessage(content=string_sensor_data)
        self.chat_history.append(new_message)
        self.chat_history, _ = manage_chat_history(self.agent_config, self.chat_history)

        # Get agent response
        agent_output = self.agent.run(chat_history=self.chat_history)
        
        if not agent_output or "final_message" not in agent_output:
            raise ValueError("Invalid agent output")
        else:
            add_simple_message_to_db(self.db, self.plant_id, agent_output["final_message"], "ai")
        return agent_output["final_message"]

    def process_basic_agent(self, flags: Flags |None) -> str:
        """Process messages for basic agents."""
        if self.agent_config.capabilities.input_type != "processed":
            content = get_current_readings(self.db, 1)
        elif not flags or "flag" not in flags:
            raise ValueError("Invalid flag format")
        else:
            content = process_flags(flags, self.agent_config.llm)

        if not content or not isinstance(content, tuple):
            raise ValueError("Invalid flag processing result")

        message_content, sender = content
        if sender == "system":
            new_message = AIMessage(content=message_content)
        else:
            new_message = HumanMessage(content=message_content)

        self.chat_history.append(new_message)
        self.chat_history, _ = manage_chat_history(self.agent_config, self.chat_history)
        agent_output = self.agent.run(chat_history=self.chat_history)
        if not agent_output or "final_message" not in agent_output:
            raise ValueError("Invalid agent output")
        if self.agent_config.capabilities.pad_values and self.agent_config.emotional_model:
            pad_values = self.agent_config.emotional_model.get_highest_severity_pad()
            if pad_values is None:
                self.logger.warning("PAD values not available")
                add_simple_message_to_db(
                    db=self.db,
                    plant_id=self.plant_id,
                    content=message_content,
                    sender=sender if sender != "environment" else "system",
                )
            else:
                add_message_to_db_with_pad(
                    db=self.db,
                    plant_id=self.plant_id,
                    content=message_content,
                    sender=sender,
                    pad_values=pad_values,
                )        
        return agent_output["final_message"]


    def process_complex_agent(self, one_dict: Flags) -> str:
        """Processes a message using the agent."""
        if not one_dict or "flag" not in one_dict:
            raise ValueError("Invalid flag format")

        # Process flags based on input type
        if self.agent_config.capabilities.input_type == "processed":
            result = process_flags(one_dict, llm=self.agent_config.llm)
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
        self.chat_history.append(new_message)
        self.chat_history, summarized_history = manage_chat_history(self.agent_config, self.chat_history, self.summarized_history)
        if self.summarized_history != summarized_history:
            self.summarized_history = summarized_history
        # Add message to database with PAD values if enabled
        pad_values = (
            self.agent_config.emotional_model.get_pad()
            if self.agent_config.capabilities.pad_values and self.agent_config.emotional_model
            else None
        )
        if pad_values is None:
            self.logger.warning("PAD values not available")
            add_simple_message_to_db(
                db=self.db,
                plant_id=self.plant_id,
                content=content,
                sender=sender if sender != "environment" else "system",
            )
        else:
            add_message_to_db_with_pad(
                db=self.db,
                plant_id=self.plant_id,
                content=content,
                sender=sender,
                pad_values=pad_values,
            )
        # Get agent response
        try:
            agent_output = self.agent.run(chat_history=self.chat_history)
            string_message = agent_output["final_message"]
        except Exception as e:
            self.logger.error("Agent processing error: %s", e)
            raise ValueError("Agent processing failed") from e

        # Process agent response
        ai_message = AIMessage(content=string_message)
        self.chat_history.append(ai_message)
        self.chat_history, summarized_history = manage_chat_history(self.agent_config, self.chat_history, self.summarized_history)
        if self.summarized_history != summarized_history:
            self.summarized_history = summarized_history
        pad_values = (
            self.agent_config.emotional_model.get_highest_severity_pad()
            if self.agent_config.capabilities.pad_values and self.agent_config.emotional_model
            else None
        )
        if pad_values is None:
            self.logger.warning("PAD values not available")
            add_simple_message_to_db(
                db=self.db,
                plant_id=self.plant_id,
                content=string_message,
                sender="ai",
            )
        else:
            # Save AI response to database
            add_message_to_db_with_pad(
                db=self.db,
                plant_id=self.plant_id,
                content=string_message,
                sender="ai",
                pad_values=pad_values,
                summary=False,
            )
        # Save summary if changed and memory enabled
        if (
            self.agent_config.capabilities.memory_enabled
            and self.summarized_history
            and isinstance(self.summarized_history.content, str)
            and self.agent_config.emotional_model
        ):
            pad_values =self.agent_config.emotional_model.get_highest_severity_pad()
            add_message_to_db_with_pad(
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
            # Check immediate conditions (every 10 seconds)
            if (current_time - self.every_ten).seconds > 10:
                immediate_flags = check_immediate_conditions(self.db, self.plant_id)
                if immediate_flags:
                    self._add_flags(immediate_flags, current_time)
                    self.every_ten = current_time
                else:
                    self.logger.debug("No immediate flags to process")
            # Check environmental status (every 5 minutes)
            if (current_time - self.last_run_mins_five).seconds >= 300:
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
            # Check trends (every hour)
            if (current_time - self.every_ten).seconds > 3600:
                trend_flags = check_trends(self.db, self.plant_id)
                if trend_flags:
                    self._add_flags(trend_flags, current_time)
                    self.every_ten = current_time
                else:
                    self.logger.debug("No trend flags to process")
            # Check for inactivity (every 30 minutes)
            if (current_time - self.nothing_for_thirty).seconds >= 1800:
                self.logger.info("Nothing to do for 30 minutes")
                self._add_flags({"flag": ["huh"]}, current_time)

            # Clean up old flags (older than 1 hour)
            self.recent_flags = [
                (flag, flag_time)
                for flag, flag_time in self.recent_flags
                if (current_time - flag_time).seconds <= 3600
            ]
            time.sleep(1)

        self.logger.info("Exiting flag checking")

    # Adjust any references to agent_type and capabilities
    def run(self):
        """Starts the main loop and threads for message processing and flag checking."""
        self.running = True

        process_thread = None
        flag_thread = None
        if self.agent_config.capabilities.agent_type == AgentType.COMPLEX:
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
            self.logger.error("Runtime error in main loop: %s", e)
        except ValueError as e:
            self.logger.error("Value error in main loop: %s", e)
            try:
                if process_thread is not None and process_thread.is_alive():
                    process_thread.join()
            except Exception as e:
                self.logger.error("Error joining process thread: %s", e)
            if self.agent_config.capabilities.agent_type in {
                AgentType.COMPLEX, AgentType.PAD_COMPLEX
            }:
                if self.agent_config.capabilities.memory_enabled:
                    if self.agent_config.chroma_manager and self.agent_config.emotional_model:
                        # Save final state to Chroma
                        final_state = {
                            "chat_history": self.chat_history,
                            "summarized_history": self.summarized_history,
                        }

                        pad_values = self.agent_config.emotional_model.get_highest_severity_pad()
                        self.agent_config.chroma_manager.add_interaction(
                            time=get_time().strftime("%Y-%m-%d %H:%M:%S"),
                            emotionality=pad_values,
                            summary=f"Final state:{json.dumps(final_state)}"
                        )
                        self.logger.info("Final state saved to Chroma")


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
                self.shared_queue.put(flags)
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