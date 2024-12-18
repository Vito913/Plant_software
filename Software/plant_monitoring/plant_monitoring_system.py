"""Used to create a PlantMonitoringSystem class that monitors plant conditions"""

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from queue import Empty, Queue


from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agent import PlantAgent
from used_types import AgentType, FlagList
from database import (
    Database,
    ChromaManager,
    add_simple_message_to_db,
    get_current_readings,
    add_message_to_db_with_pad,
)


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

        self.agent_id = agent.agent_id
        self.running = False
        self.plant_id = 1
        self.agent = agent
        self.agent_type = agent_type
        self.logger = logging.getLogger(f"PlantMonitoringSystem-{self.agent_id}")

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
        self.shared_queue: Queue[FlagList] = Queue()
        self.recent_flags: list[tuple[FlagList, datetime]] = []
        self.chat_history: list[BaseMessage] = []
        # Initialize summarized history for complex agent

        self.summarized_history = AIMessage(content="You just awoke from your slumber.")

        # Initialize timing variables for flagger
        self.check_immediate = datetime.now()
        self.environmental_status = datetime.now() - timedelta(minutes=5)
        self.nothing_for_thirty = datetime.now()
        self.last_trend_check = datetime.now()
        self.last_watered = datetime.now() - timedelta(hours=1)

    def process_messages(self, return_message: bool = False) -> str | None:
        """Processes messages from the shared queue based on agent capabilities.
        Args:
            return_message: Whether to return the processed message.

        Returns:
            Optional[str]: Processed message if return_message is True, None otherwise.
        """
        self.logger.info("Starting message processing")

        while self.running:
            try:
                flags = self.shared_queue.get(timeout=1)
                self.logger.debug("Popped message from shared_queue: %s", flags)
            except Empty:
                continue

            try:
                message = self.process_agent(flags=flags)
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

    def process_agent(self, flags: FlagList | None = None) -> str:
        """Processes a message using the agent, adapting to the agent's capabilities."""

        # Generate new message based on input type
        if self.capabilities.input_type == "raw":
            raw_data = get_current_readings(self.db, plant_id=self.plant_id)
            if not raw_data:
                self.logger.warning("No sensor data available")
                string_sensor_data = "No sensor data available"
            else:
                string_sensor_data = str(raw_data)
            new_message = SystemMessage(content=string_sensor_data)
        elif self.capabilities.input_type == "processed":
            if not flags:
                raise ValueError("No flags provided for processed input type")
            message_content, sender = process_flags(flags=flags, llm=self.llm)
            if sender == "human":
                new_message = HumanMessage(content=message_content)
            else:
                new_message = SystemMessage(content=message_content)
        else:
            raise ValueError(f"Unknown input type: {self.capabilities.input_type}")

        self.chat_history.append(new_message)
        if self.capabilities.pad_values and self.emotional_model:
            pad_values = self.emotional_model.get_pad()
        else:
            pad_values = None

        # Save initial message to database
        sender_type = "system" if isinstance(new_message, SystemMessage) else "human"
        if pad_values:
            add_message_to_db_with_pad(
                db=self.db,
                plant_id=self.plant_id,
                agent_id=self.agent_id,
                content=str(new_message.content),
                sender=sender_type,
                pad_values=pad_values,
            )
        else:
            add_simple_message_to_db(
                db=self.db,
                agent_id=self.agent_id,
                content=str(new_message.content),
                plant_id=self.plant_id,
                sender=sender_type,
            )

        # Prepare chat history
        if self.capabilities.memory_enabled:
            if not self.summarized_history:
                raise ValueError("Summarized history is empty")
            full_chat_history = [self.summarized_history] + self.chat_history
        else:
            full_chat_history = self.chat_history

        # Get agent response
        agent_output = self.agent.run(chat_history=full_chat_history)
        if not agent_output:
            raise ValueError("Agent output is empty or invalid")

        # Add agent response to chat history
        self.chat_history.append(agent_output["final_message"])

        # Update emotional model and get PAD values if applicable
        if self.capabilities.pad_values and self.emotional_model:
            new_pad_values = self.emotional_model.get_pad()
        else:
            new_pad_values = None
        # Save agent response to database
        if new_pad_values:
            add_message_to_db_with_pad(
                db=self.db,
                plant_id=self.plant_id,
                agent_id=self.agent_id,
                content=agent_output["final_message"].content,
                sender="ai",
                pad_values=new_pad_values,
            )
        else:
            add_simple_message_to_db(
                db=self.db,
                agent_id=self.agent_id,
                content=agent_output["final_message"].content,
                plant_id=self.plant_id,
                sender="ai",
            )

        # Manage chat history
        self.chat_history, self.summarized_history = manage_chat_history(
            chat_history=self.chat_history,
            memory_enabled=self.capabilities.memory_enabled,
            llm=self.llm if self.capabilities.memory_enabled else None,
            summarized_history=(
                self.summarized_history if self.capabilities.memory_enabled else None
            ),
            chroma_manager=(
                self.chroma_manager if self.capabilities.memory_enabled else None
            ),
            emodel=self.emotional_model if self.capabilities.pad_values else None,
            max_history=self.max_history,
            keep_history=self.max_keep,
        )

        # Save summary if applicable
        if (
            self.capabilities.pad_values
            and self.emotional_model
            and self.summarized_history
        ):
            pad_values = self.emotional_model.get_highest_severity_pad_event()
            summarized_content = str(self.summarized_history.content)
            add_message_to_db_with_pad(
                db=self.db,
                agent_id=self.agent_id,
                plant_id=self.plant_id,
                content=summarized_content,
                sender="ai",
                pad_values=pad_values,
                summary=True,
            )

        return agent_output["final_message"].content

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags."""
        self.logger.info("Starting flag checking")

        while self.running:
            current_time = datetime.now()
            if self.agent_type == AgentType.SENSOR_RAW:
                self._check_sensor_raw(current_time)
            else:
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
        except ValueError as e:
            self.logger.error("Value error in main loop: %s", e)
        finally:
            if process_thread is not None and process_thread.is_alive():
                process_thread.join()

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
        if current_time - self.environmental_status > timedelta(minutes=5):
            self.environmental_status = current_time
            self._add_flags(FlagList(["run"]), current_time)

    def _check_immediate_conditions(self, current_time: datetime) -> None:
        """Check immediate conditions every 10 seconds."""
        if (current_time - self.check_immediate).seconds > 10:
            if immediate_flags := check_immediate_conditions(self.db, self.plant_id):
                self._add_flags(immediate_flags, current_time)
                self.check_immediate = current_time

    def _check_environmental_status(self, current_time: datetime) -> None:
        """Check environmental status every 5 minutes."""
        if (current_time - self.environmental_status).seconds >= 300:
            if env_flags := check_environmental_status(
                self.db, self.plant_id, self.last_watered, self.recent_flags
            ):
                self._add_flags(env_flags, current_time)
                self.environmental_status = current_time
                if "wat" in env_flags.get_list():
                    self.last_watered = current_time

    def _check_trends(self, current_time: datetime) -> None:
        """Check trends every hour."""
        if (current_time - self.last_trend_check).seconds > 3600:
            if trend_flags := check_trends(self.db, self.plant_id):
                self._add_flags(trend_flags, current_time)
                self.last_trend_check = current_time

    def _check_inactivity(self, current_time: datetime) -> None:
        """Check for inactivity every 30 minutes."""
        if (current_time - self.nothing_for_thirty).seconds >= 1800:
            self.logger.info("Nothing to do for 30 minutes")
            self._add_flags(FlagList(["huh"]), current_time)

    def _cleanup_old_flags(self, current_time: datetime) -> None:
        """Clean up flags older than 1 hour."""
        self.recent_flags = [
            (flag, flag_time)
            for flag, flag_time in self.recent_flags
            if (current_time - flag_time).seconds <= 3600
        ]

    def _add_flags(self, flags: FlagList, current_time: datetime) -> None:
        """Adds multiple flags as a single message to the shared queue.
        Args:
            flags: list of flags to process.
            current_time: The current datetime.
        """
        if not flags:
            self.logger.warning("No flags to add")
        self.recent_flags.append((FlagList(["flag"]), current_time))
        self.nothing_for_thirty = current_time
        self.shared_queue.put(flags)
