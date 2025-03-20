"""Used to create a PlantMonitoringSystem class that monitors plant conditions."""

import logging
import threading
import time
from datetime import datetime
from queue import Empty, Queue

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from src.agent import PlantAgent
from src.database import Database, add_message_to_db
from src.helpers import (
    manage_chat_history,
    process_flags,
    save_data_to_file,
    save_flags_to_file,
)
from src.used_types import FlagList, PadValues
from src.utils.logging_config import get_component_logger

from .flagger import Flagger


class PlantMonitoringSystem:
    """PlantMonitoringSystem monitors plant conditions, interacts with users, and manages an AI agent for plant care."""

    def __init__(
        self,
        db: Database,
        agent: PlantAgent,
        verbose: bool,
        max_history: int = 15,
        max_keep: int = 5,
    ) -> None:
        """Initialize the PlantMonitoringSystem.

        Args:
            db: Database instance for storing messages and flags.
            agent: PlantAgent instance for interacting with the plant.
            max_history: Maximum number of messages to keep in chat history.
            max_keep: Maximum number of messages to keep in memory.
            verbose: Whether to enable verbose logging.
        """
        # Setup logger
        self.logger = get_component_logger(
            "monitor",
            "system",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.logger.info("Initializing Plant Monitoring System")

        # Agent information
        self.agent = agent
        self.plant_id = agent.profile.plant_id
        # Database
        self.db = db

        # Chroma and Memory Manager
        self.chroma_manager = agent.profile.chroma
        self.max_history = max_history
        self.max_keep = max_keep

        # setup data structures
        self.shared_queue: Queue[FlagList] = Queue()
        self.chat_history: list[BaseMessage] = []
        self.summarized_history = SystemMessage(content="You just awoke from your slumber.")

        # Setup Flagger
        self.flagger = Flagger(db=db, plant_id=self.plant_id, verbose=verbose)
        # set running to False
        self.running = False

        self.logger.info("Plant Monitoring System initialized")

    def process_messages(self, return_message: bool, save_to_file: bool) -> str | None:
        """Processes messages from the shared queue based on agent capabilities.

        Args:
            return_message: Whether to return the processed message.
            save_to_file: Whether to save the processed data to a file

        Returns:
            The processed message if return_message is True, otherwise an empty string.
        """
        self.logger.info("Starting message processing thread")

        while self.running:
            try:
                # Get flags from queue or continue if empty
                flags = self.shared_queue.get(timeout=1)
                self.logger.debug("Retrieved flags from queue")

                if save_to_file:
                    # Save flags to file if requested
                    save_flags_to_file(flags=flags)
                    self.logger.debug("Saved flags to file")

                # Process the flags and get response
                self.logger.debug("Processing flags")
                message = self.process_agent(flags=flags, save_to_file=save_to_file)

                self.logger.debug("Completed flag processing cycle")

                if return_message:
                    return message

            except Empty:
                continue
            except (ValueError, RuntimeError) as e:
                self.logger.exception(
                    "Error processing flags",
                )
                if return_message:
                    return f"Error: {e}"
                raise

        self.logger.info("Message processing thread stopped")
        return None

    def process_agent(self, flags: FlagList, save_to_file: bool) -> str:
        """Processes a message using the agent, adapting to the agent's capabilities.

        Args:
            flags: The flag list containing sensor or event flags to process
            save_to_file: Whether to save the processed data to a file

        Returns:
            The agent's response as a string
        """
        # Initialize used variables with proper typing
        collection: dict[str, object] = {}
        initial_pad_values: PadValues | None = None
        new_pad_values: PadValues | None = None
        pre_pad_values: PadValues | None = None
        highest_pad_event: PadValues | None = None

        self.logger.info("Processing agent interaction")

        if self.agent.emotional_model and self.agent.profile.emodel:
            initial_pad_values = self.agent.emotional_model.get_pad()
            collection["pad_initial_message"] = initial_pad_values
            new_message = process_flags(flags=flags, llm=self.agent.llm, emo_response=self.agent.emotional_model)
        else:
            new_message = process_flags(flags=flags, llm=self.agent.llm)
        self.chat_history.append(new_message)
        full_chat_history = self.chat_history
        collection["flags"] = flags.flags
        collection["initial_message"] = new_message.content

        self.logger.debug("Created message from flags")

        if self.agent.profile.memory_enabled:
            full_chat_history = [self.summarized_history, *full_chat_history]

        add_message_to_db(
            db=self.db,
            agent_id=self.agent.agent_id,
            plant_id=self.plant_id,
            content=str(object=new_message.content),
            sender="human" if isinstance(new_message, HumanMessage) else "system",
            pad_values=initial_pad_values,
            summary=False,
        )

        # Run agent
        agent_start_time = time.time()
        self.logger.info("Running agent with chat history")

        agent_output = self.agent.run(chat_history=full_chat_history)
        agent_elapsed = time.time() - agent_start_time
        self.logger.info("Agent run completed")
        collection["agent_run_time"] = round(agent_elapsed * 1000, 3)

        if not agent_output or "final_message" not in agent_output:
            self.logger.warning("Agent output is empty or invalid")
            return "No response from agent"

        # Add agent response to chat history
        self.chat_history.append(agent_output["final_message"])

        # Update emotional model and get PAD values if applicable
        if self.agent.emotional_model:
            if self.agent.profile.emodel:
                new_pad_values = self.agent.emotional_model.get_pad()
                collection["pad_agent_response"] = new_pad_values

            if self.agent.profile.appraisal_type in {"pre", "both"}:
                pre_pad_values = agent_output.get("pad_before")
                collection["pad_before"] = pre_pad_values

        # Save agent response to database
        add_message_to_db(
            db=self.db,
            agent_id=self.agent.agent_id,
            plant_id=self.plant_id,
            content=str(agent_output["final_message"].content),
            sender="ai",
            pre_pad_values=pre_pad_values,
            pad_values=new_pad_values,
            summary=False,
        )
        collection["agent_response"] = agent_output["final_message"].content

        if self.agent.profile.emodel and self.agent.emotional_model:
            highest_pad_event = self.agent.emotional_model.get_highest_severity_event_pad()
            collection["highest_pad_event"] = highest_pad_event

        self.logger.debug("Managing chat history")

        new_history, new_summary = manage_chat_history(
            chat_history=self.chat_history,
            llm=self.agent.llm,
            summarized_history=self.summarized_history,
            chroma_manager=self.chroma_manager,
            max_history=self.max_history,
            keep_history=self.max_keep,
            highest_pad_event=highest_pad_event,
        )

        summary_changed = self.summarized_history != new_summary

        self.logger.debug("Chat history management complete")

        self.chat_history = new_history
        self.summarized_history = new_summary

        # Save summary if applicable
        if summary_changed:
            summarized_content = str(self.summarized_history.content)
            self.logger.info("History summary updated")

            add_message_to_db(
                db=self.db,
                agent_id=self.agent.agent_id,
                content=summarized_content,
                plant_id=self.plant_id,
                sender="system",
                pad_values=initial_pad_values,
                summary=True,
            )
            collection["summary"] = summarized_content

        if save_to_file:
            collection["interaction_time"] = datetime.now().isoformat()
            save_data_to_file(collection)

        self.logger.info("Agent processing complete")

        return str(agent_output["final_message"].content)

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags using Flagger.check_all()."""
        self.logger.info("Starting flag checking thread")

        while self.running:
            flags = self.flagger.check_all()
            if flags.has_flags():
                self.logger.info("Flags detected during check")
                self.shared_queue.put(flags)
            time.sleep(1)

        self.logger.info("Exiting flag checking thread")

    def run(self, started_event: threading.Event | None = None) -> None:
        """Starts the main loop and threads for message processing and flag checking."""
        self.logger.info("Starting plant monitoring system")

        self.running = True
        if started_event:
            started_event.set()
            self.logger.debug("Started event set")

        process_thread = threading.Thread(
            target=self.process_messages,
            args=(False, True),
            daemon=True,
            name=f"ProcessThread-{self.agent.agent_id}",
        )
        flag_thread = threading.Thread(
            target=self.check_flags,
            daemon=True,
            name=f"FlagThread-{self.agent.agent_id}",
        )

        self.logger.info("Starting monitoring threads")

        process_thread.start()
        flag_thread.start()

        self.logger.info("Monitoring threads started successfully")

        try:
            while self.running:
                time.sleep(1)
        except ValueError:
            self.logger.exception("Value error in main monitoring loop")
        finally:
            if process_thread is not None and process_thread.is_alive():
                self.logger.info("Joining process thread")
                process_thread.join()
                self.logger.debug("Process thread joined")
