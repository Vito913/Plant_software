"""Used to create a PlantMonitoringSystem class that monitors plant conditions"""

import logging
import threading
import time
from datetime import datetime, timedelta
from queue import Empty, Queue


from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

from agent import PlantAgent
from helpers.logging_config import get_component_logger
from helpers.time_helpers import set_current_time
from used_types import AgentType, FlagList
from database import (
    Database,
    ChromaManager,
    add_message_to_db,
)


from .plant_monitoring_helpers import (
    manage_chat_history,
    process_flags,
    save_flags_to_file,
    load_flags_from_file,
)

from helpers import get_time, timing_decorator
from .flagger import Flagger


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
        plant_id: int,
        max_history: int = 15,
        max_keep: int = 4,
    ):
        self.agent_id = agent.agent_id
        self.running = False
        self.plant_id = plant_id
        self.agent = agent
        self.agent_type = agent_type
        self.logger = get_component_logger("monitoring","monitor", level=logging.INFO)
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

        self.chat_history: list[BaseMessage] = []

        self.summarized_history = SystemMessage(
            content="You just awoke from your slumber."
        )

        # Initialize timing variables for flagger
        self.check_immediate = datetime.now()
        self.environmental_status = datetime.now() - timedelta(minutes=5)
        self.nothing_for_thirty = datetime.now()
        self.last_trend_check = datetime.now()
        # Setup Flagger
        self.flagger = Flagger(db, self.plant_id)

    def process_messages(
        self, return_message: bool = False, update_time: bool = False
    ) -> str | None:
        """Processes messages from the shared queue based on agent capabilities.
        Args:
            return_message: Whether to return the processed message.
        """
        if not update_time:
            self.logger.info("Starting message processing")
        else:
            self.logger.info("Starting message with time updates processing")

        while self.running:
            if update_time:
                all_flags = load_flags_from_file()
                for flag in all_flags:
                    if self.emotional_model:
                        set_current_time(flag[1])
                    message = self.process_agent(flags=flag[0])
            try:
                flags = self.shared_queue.get(timeout=1)
                self.logger.debug("Popped message from shared_queue: %s", flags)

            except Empty:
                continue

            try:
                save_flags_to_file(flags)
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
    @timing_decorator
    def process_agent(self, flags: FlagList) -> str:
        """Processes a message using the agent, adapting to the agent's capabilities."""

        new_message = process_flags(flags=flags, llm=self.llm)
        self.chat_history.append(new_message)
        if self.capabilities.emodel and self.emotional_model:
            pad_values = self.emotional_model.get_pad()
        else:
            pad_values = None

        # Save initial message to database
        sender_type = "human" if isinstance(new_message, HumanMessage) else "system"

        add_message_to_db(
            self.db, self.agent_id, self.plant_id, str(new_message.content), sender_type
        )
        # Prepare chat history
        if self.capabilities.memory_enabled:
            full_chat_history = [self.summarized_history] + self.chat_history
        else:
            full_chat_history = self.chat_history

        # Run agent
        agent_output = self.agent.run(chat_history=full_chat_history)
        if not agent_output:
            self.logger.warning("Agent output is empty or invalid") 

        # Add agent response to chat history
        self.chat_history.append(agent_output["final_message"])

        # Update emotional model and get PAD values if applicable
        if self.capabilities.emodel and self.emotional_model:
            new_pad_values = self.emotional_model.get_pad()
        else:
            new_pad_values = None
        if self.capabilities.appraisal_type in ["pre", "both"]:
            pre_pad_values = agent_output["pad_before"]
        else:
            pre_pad_values = None

        # Save agent response to database
        add_message_to_db(
            self.db,
            self.agent_id,
            self.plant_id,
            str(agent_output["final_message"].content),
            "ai",
            pre_pad_values=pre_pad_values,
            pad_values=new_pad_values,
        )

        previous_summary = self.summarized_history
        # Manage chat history
        self.chat_history, self.summarized_history = manage_chat_history(
            chat_history=self.chat_history,
            agent_capabilities=self.capabilities,
            llm=self.llm,
            summarized_history=self.summarized_history,
            chroma_manager=(
                self.chroma_manager if self.capabilities.memory_enabled else None
            ),
            emodel=self.emotional_model if self.capabilities.emodel else None,
            max_history=self.max_history,
            keep_history=self.max_keep,
        )

        # Save summary if applicable
        if self.summarized_history != previous_summary:
            if not self.emotional_model:
                pad_values = None
            else:
                pad_values = self.emotional_model.get_highest_severity_pad_event()
            if not self.summarized_history:
                raise ValueError("Summarized history is none")
            summarized_content = str(self.summarized_history.content)
            add_message_to_db(
                db=self.db,
                agent_id=self.agent_id,
                content=summarized_content,
                plant_id=self.plant_id,
                sender="system",
                pad_values=pad_values,
                summary=True,
            )

        return agent_output["final_message"].content

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags."""
        self.logger.info("Starting flag checking")

        while self.running:
            current_time = get_time()
            # Check immediate conditions every 10 seconds
            self._check_immediate_conditions(current_time)
            # Check environmental status every 5 minutes
            self._check_environmental_status(current_time)
            # Check trends every hour
            self._check_trends(current_time)
            # Check if nothing has happened for 30 minutes
            self._check_inactivity(current_time)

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

    def _check_immediate_conditions(self, current_time: datetime) -> None:
        """Check immediate conditions every 10 seconds."""
        if (current_time - self.check_immediate).seconds > 10:
            if immediate_flags := self.flagger.check_immediate_conditions():
                if immediate_flags.has_flags():
                    self._add_flags(immediate_flags, current_time)
                    self.check_immediate = current_time

    def _check_environmental_status(self, current_time: datetime) -> None:
        """Check environmental status every 5 minutes."""
        if (current_time - self.environmental_status).seconds >= 300:
            if env_flags := self.flagger.check_environmental_status():
                if env_flags.has_flags():
                    self._add_flags(env_flags, current_time)
                    self.environmental_status = current_time

    def _check_trends(self, current_time: datetime) -> None:
        """Check trends every hour."""
        if (current_time - self.last_trend_check).seconds > 3600:
            if trend_flags := self.flagger.check_trends():
                if trend_flags.has_flags():
                    self._add_flags(trend_flags, current_time)
                    self.last_trend_check = current_time

    def _check_inactivity(self, current_time: datetime) -> None:
        """Check for inactivity every 30 minutes."""
        if (current_time - self.nothing_for_thirty).seconds >= 1800:
            self.logger.info("Nothing to do for 30 minutes")
            self._add_flags(FlagList(["huh"]), current_time)

    def _add_flags(self, flags: FlagList, current_time: datetime) -> None:
        """Adds multiple flags as a single message to the shared queue.
        Args:
            flags: list of flags to process.
            current_time: The current datetime.
        """
        if not flags:
            raise ValueError("No flags provided")
        self.nothing_for_thirty = current_time
        self.shared_queue.put(flags)
