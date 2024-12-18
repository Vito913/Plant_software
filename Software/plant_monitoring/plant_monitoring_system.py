"""Used to create a PlantMonitoringSystem class that monitors plant conditions"""

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from queue import Empty, Queue


from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agent import PlantAgent
from used_types import AgentType, PadValues, Flags
from database import Database, ChromaManager, add_simple_message_to_db, get_current_readings, add_message_to_db_with_pad


from helpers import get_formatted_time
from .plant_monitoring_helpers import manage_chat_history, process_flags

from .flagger import (
    check_environmental_status,
    check_immediate_conditions,
    check_trends,
)


class PlantMonitoringSystem:
    """PlantMonitoringSystem monitors plant conditions,
    interacts with users, and manages an AI agent for plant care.
    """

    def __init__(
        self,
        db: Database,
        chroma_manager: ChromaManager | None,
        agent: PlantAgent,
        agent_type: AgentType,

        max_history: int = 15,
        max_keep: int = 4,
    ):

        self.logger = logging.getLogger(f"PlantMonitoringSystem-{self.agent_id}")
        
        self.running = False
        
        self.plant_id = 1 
        self.agent_id = agent.agent_id
        self.agent = agent
        self.agent_type = agent_type
        
        
        
        # Database
        self.db = db
        self.max_history = max_history
        self.max_keep = max_keep
        
        # Chroma Manager
        self.chroma_manager = chroma_manager
        
        # Store agent configuration

        self.capabilities = agent.capabilities
        self.llm = agent.llm
        self.emotional_model = agent.emotional_model
    
        # setup data structures
        self.shared_queue: Queue[Flags] = Queue()
        self.recent_flags: list[tuple[Flags, datetime]] = []
        self.chat_history: list[BaseMessage] = []
        # Initialize summarized history if complex agent
        self.summarized_history: BaseMessage | None
        if self.agent_type in {AgentType.COMPLEX, AgentType.PAD_COMPLEX}:
            self.summarized_history = AIMessage(
                content="You just awoke from your slumber."
            )
        else:
            self.summarized_history = None

        # Initialize timing variables for flagger
        self.check_immediate = datetime.now()
        self.environmental_status = datetime.now() - timedelta(minutes=5)
        self.nothing_for_thirty = datetime.now()
        self.last_trend_check = datetime.now()
        self.last_watered = datetime.now() - timedelta(hours=1)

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
                match self.agent_type:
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

    def process_raw_agent(self) -> str:
        raw_data = get_current_readings(self.db, plant_id=self.plant_id)
        if raw_data is None:
            self.logger.warning("No sensor data available")
            string_sensor_data = "No sensor data available"
        else:
            string_sensor_data = str(raw_data)
        new_message = SystemMessage(content=string_sensor_data)
        self.chat_history.append(new_message)
        self.chat_history, _ = manage_chat_history(
            chat_history=self.chat_history,
            memory_enabled=self.capabilities.memory_enabled,
            max_history=self.max_history,
            keep_history=self.max_keep,
        )

        # Get agent response
        agent_output: dict[str, str] = self.agent.run(chat_history=self.chat_history)

        if not agent_output or "final_message" not in agent_output:
            raise ValueError("Invalid agent output")
        else:
            add_simple_message_to_db(
                db=self.db,
                agent_id=self.agent_id,
                content=agent_output["final_message"],
                plant_id=self.plant_id,
                sender="ai",
            )
        return str(object=agent_output["final_message"])

    def process_basic_agent(self, flags: Flags | None) -> str:
        """Process messages for basic agents."""
        content:tuple[str, str] | dict[str,float] | None
        new_message: BaseMessage
        if self.capabilities.input_type != "processed":
            content = get_current_readings(self.db, 1)
        elif not flags or "flag" not in flags:
            raise ValueError("Invalid flag format")
        else:
            content = process_flags(flags=flags, llm=self.llm)

        if not content or not isinstance(content, tuple):
            raise ValueError("Invalid flag processing result")

        message_content, sender = content
        if sender == "human":
            new_message = HumanMessage(content=message_content)
        else:
            new_message = AIMessage(content=message_content)
            if sender == "environment":
                sender = "system"
        self.chat_history.append(new_message)
        self.chat_history, _ = manage_chat_history(
            chat_history=self.chat_history,
            memory_enabled=self.capabilities.memory_enabled,
            llm=self.llm,
            max_history=self.max_history,
            keep_history=self.max_keep,
        )
        agent_output = self.agent.run(chat_history=self.chat_history)
        if not agent_output or "final_message" not in agent_output:
            raise ValueError("Invalid agent output")
        if self.capabilities.pad_values and self.emotional_model:
            pad_values: PadValues = self.emotional_model.get_highest_severity_pad_event()
            add_message_to_db_with_pad(
                db=self.db,
                plant_id=self.plant_id,
                agent_id=self.agent_id,
                content=message_content,
                sender=sender,
                pad_values=pad_values,
            )
        else:
            add_simple_message_to_db(
            db=self.db,
            plant_id=self.plant_id,
            agent_id=self.agent_id,
            content=message_content,
            sender=sender,
            )
        return str(agent_output["final_message"])

    def process_complex_agent(self, one_dict: Flags) -> str:
        """Processes a message using the agent."""
        if not one_dict or "flag" not in one_dict:
            raise ValueError("Invalid flag format")

        # Process flags based on input type
        if self.capabilities.input_type == "processed":
            result: tuple[str, str] = process_flags(one_dict, llm=self.llm)
            content, sender = result
        elif self.capabilities.input_type == "raw":
            # For raw input agents, pass sensor data directly
            content = str(one_dict)
            sender = "system"
        else:
            raise ValueError("Invalid input type")
        
        new_message = (
            HumanMessage(content=content)
            if sender == "human"
            else AIMessage(content=content)
        )
        if sender == "environment":
            sender = "system"
        self.chat_history.append(new_message)
        self.chat_history, summarized_history = manage_chat_history(
            chat_history=self.chat_history,
            memory_enabled=self.capabilities.memory_enabled,
            llm=self.llm,
            summarized_history=self.summarized_history,
            chroma_manager=self.chroma_manager,
            emodel=self.emotional_model,
            max_history=self.max_history,
            keep_history=self.max_keep,
        )
        if self.summarized_history != summarized_history:
            self.summarized_history = summarized_history
        # Add message to database with PAD values if enabled
        pad_values = (
            self.emotional_model.get_pad()
            if self.capabilities.pad_values and self.emotional_model
            else None
        )
        if pad_values is None:
            self.logger.warning("PAD values not available")
            add_simple_message_to_db(
                db=self.db,
                plant_id=self.plant_id,
                agent_id=self.agent_id,
                content=content,
                sender=sender,
            )
        else:
            add_message_to_db_with_pad(
                db=self.db,
                plant_id=self.plant_id,
                agent_id=self.agent_id,
                content=content,
                sender=sender,
                pad_values=pad_values,
            )
        # Get agent response
        try:
            agent_output = self.agent.run(chat_history=self.chat_history)
            string_message: str = agent_output["final_message"]
        except Exception as e:
            self.logger.error("Agent processing error: %s", e)
            raise ValueError("Agent processing failed") from e

        # Process agent response
        ai_message = AIMessage(content=string_message)
        self.chat_history.append(ai_message)
        self.chat_history, summarized_history = manage_chat_history(
            chat_history=self.chat_history,
            memory_enabled=self.capabilities.memory_enabled,
            llm=self.llm,
            summarized_history=self.summarized_history,
            chroma_manager=self.chroma_manager,
            emodel=self.emotional_model,
            max_history=self.max_history,
            keep_history=self.max_keep,
        )
        if self.summarized_history != summarized_history:
            self.summarized_history = summarized_history
        pad_values= (
            self.emotional_model.get_highest_severity_pad_event()
            if self.capabilities.pad_values and self.emotional_model
            else None
        )
        if pad_values is None:
            self.logger.warning("PAD values not available")
            add_simple_message_to_db(
                db=self.db,
                plant_id=self.plant_id,
                agent_id=self.agent_id,
                content=string_message,
                sender="ai",
            )
        else:
            # Save AI response to database
            add_message_to_db_with_pad(
                db=self.db,
                plant_id=self.plant_id,
                agent_id=self.agent_id,
                content=string_message,
                sender="ai",
                pad_values=pad_values,
            )
        # Save summary if changed and memory enabled
        if (
            self.capabilities.memory_enabled
            and self.summarized_history
            and isinstance(self.summarized_history.content, str)
            and self.emotional_model
        ):
            pad_values = self.emotional_model.get_highest_severity_pad_event()
            add_message_to_db_with_pad(
                db=self.db,
                agent_id=self.agent_id,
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
            
            self._check_sensor_raw(current_time)
            self._check_immediate_conditions(current_time)
            self._check_environmental_status(current_time)
            self._check_trends(current_time)
            self._check_inactivity(current_time)
            self._cleanup_old_flags(current_time)

            time.sleep(1)

        self.logger.info("Exiting flag checking")

    # Adjust any references to agent_type and capabilities
    def run(self, started_event: threading.Event | None = None) -> None:
        """Starts the main loop and threads for message processing and flag checking."""
        self.running = True
        if started_event:
            started_event.set()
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
        except ValueError as e:
            self.logger.error("Value error in main loop: %s", e)
        finally:
            if process_thread is not None and process_thread.is_alive():
                process_thread.join()
            if self.agent_type in {
                AgentType.COMPLEX,
                AgentType.PAD_COMPLEX,
            }:
                if self.capabilities.memory_enabled:
                    if self.chroma_manager and self.emotional_model:
                        # Save final state to Chroma
                        final_state = {
                            "chat_history": self.chat_history,
                            "summarized_history": self.summarized_history,
                        }

                        pad_values = self.emotional_model.get_highest_severity_pad_event()
                        self.chroma_manager.add_interaction(
                            time=get_formatted_time(),
                            emotionality=pad_values,
                            summary=f"Final state:{json.dumps(final_state)}",
                        )
                        self.logger.info("Final state saved to Chroma")


    def _check_sensor_raw(self, current_time: datetime) -> None:
        """Check sensor raw data every 5 minutes."""
        if (self.agent_type == AgentType.SENSOR_RAW and 
            current_time - self.environmental_status > timedelta(minutes=5)):
            self.environmental_status = current_time
            self._add_flags({"flag": ["run"]}, current_time)
            self.nothing_for_thirty = current_time
    def _check_immediate_conditions(self, current_time: datetime) -> None:
        """Check immediate conditions every 10 seconds."""
        if (current_time - self.check_immediate).seconds > 10:
            immediate_flags = check_immediate_conditions(self.db, self.plant_id)
            if immediate_flags:
                self._add_flags(immediate_flags, current_time)
                self.check_immediate = current_time
                self.nothing_for_thirty = current_time

    def _check_environmental_status(self, current_time: datetime) -> None:
        """Check environmental status every 5 minutes."""
        if (current_time - self.environmental_status).seconds >= 300:
            env_flags = check_environmental_status(
                self.db, self.plant_id, self.last_watered, self.recent_flags
            )
            if env_flags:
                self._add_flags(env_flags, current_time)
                if "flag" in env_flags and "wat" in env_flags["flag"]:
                    self.last_watered = current_time
                self.environmental_status = current_time

    def _check_trends(self, current_time: datetime) -> None:
        """Check trends every hour."""
        if (current_time - self.last_trend_check).seconds > 3600:
            trend_flags = check_trends(self.db, self.plant_id)
            if trend_flags:
                self._add_flags(trend_flags, current_time)
                self.nothing_for_thirty = current_time
                self.last_trend_check = current_time

    def _check_inactivity(self, current_time: datetime) -> None:
        """Check for inactivity every 30 minutes."""
        if (current_time - self.nothing_for_thirty).seconds >= 1800:
            self.logger.info("Nothing to do for 30 minutes")
            self._add_flags(Flags({"flag": ["huh"], "message": ""}), current_time)

    def _cleanup_old_flags(self, current_time: datetime) -> None:
        """Clean up flags older than 1 hour."""
        self.recent_flags = [
            (flag, flag_time)
            for flag, flag_time in self.recent_flags
            if (current_time - flag_time).seconds <= 3600
        ]

    def _add_flags(self, flags: Flags, current_time: datetime) -> None:
        """Adds multiple flags as a single message to the shared queue.

        Args:
            flags: list of flags to process.
            current_time: The current datetime.
        """
        # Check if flags is a single flag
        if "flag" in flags:
            self.recent_flags.append((Flags({"flag": flags["flag"]}), current_time))
            self.nothing_for_thirty = current_time
            self.shared_queue.put(flags)
        else:
            self.logger.warning("Flag does not contain 'flag' key")
