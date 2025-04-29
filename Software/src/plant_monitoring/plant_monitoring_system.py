"""Used to create a PlantMonitoringSystem class that monitors plant conditions."""

import logging
from queue import Empty, Queue
import threading
import time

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
from src.utils.time_utils import get_formatted_time

from .flagger import Flagger


class PlantMonitoringSystem:
    """PlantMonitoringSystem monitors plant conditions, interacts with users, and manages an AI agent for plant care."""

    def __init__(
        self,
        db: Database,
        agent: PlantAgent,
        verbose: bool,
        max_history: int = 16,
        max_keep: int = 8,
        *,
        simulation_mode: bool = False,
        output_dir: str | None = None,
    ) -> None:
        """Initialize the PlantMonitoringSystem.

        Args:
            db: Database instance for storing messages and flags.
            agent: PlantAgent instance for interacting with the plant.
            verbose: Whether to enable verbose logging.
            max_history: Maximum number of messages to keep in chat history.
            max_keep: Maximum number of messages to keep in memory.
            no_flagger: Whether to disable the Flagger component.
            simulation_mode: Whether the system is running in simulation mode with flag-based data.
            output_dir: Directory to save output files.
        """
        # Setup logger
        self.logger = get_component_logger(
            component="monitor",
            name="system",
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
        self.can_remember = agent.profile.memory_enabled

        # setup data structures
        self.shared_queue: Queue[FlagList] = Queue()
        self.chat_history: list[BaseMessage] = []
        self.summarized_history = SystemMessage(content="You just awoke from your slumber.")
        self.simulation_mode = simulation_mode
        self.output_dir = output_dir

        if self.simulation_mode:
            self.logger.info("Flagger disabled")
            self.flagger = None
        else:
            self.flagger = Flagger(db=db, plant_id=self.plant_id, verbose=verbose)

        self.running = False
        self.logger.info("Plant Monitoring System initialized")

    @staticmethod
    def format_trace(messages: list[BaseMessage]) -> list[dict]:
        """Format the reasoning trace for inspection: order, sender, content."""
        formatted = []
        for idx, msg in enumerate(messages):
            # Determine sender type
            msg_type = type(msg).__name__
            if msg_type == "HumanMessage":
                sender = "human"
            elif msg_type == "AIMessage":
                sender = "agent"
            elif msg_type == "SystemMessage":
                sender = "system"
            elif msg_type == "ToolMessage":
                sender = "tool"
            else:
                sender = msg_type.lower()
            formatted.append({
                "order": idx + 1,
                "sender": sender,
                "content": getattr(msg, "content", str(msg)),
            })
        return formatted

    def process_messages(self, return_message: bool, save_to_file: bool, run_id: str) -> str | None:
        """Processes messages from the shared queue based on agent capabilities.

        Args:
            return_message: Whether to return the processed message.
            save_to_file: Whether to save the processed data to a file
            run_id: Unique identifier for the run

        Returns:
            The processed message if return_message is True, otherwise an empty string.
        """
        self.logger.info("Starting message processing thread with run_id: %s", run_id)

        while self.running:
            try:
                flags = self.shared_queue.get(timeout=1)
                self.logger.debug("Retrieved flags from queue")

                if save_to_file and not self.simulation_mode:
                    save_flags_to_file(flags=flags, run_id=run_id)
                    self.logger.debug("Saved flags to file")

                self.logger.debug("Processing flags")
                message = self.process_agent(flags=flags, save_to_file=save_to_file, run_id=run_id)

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

    def process_agent(self, flags: FlagList, save_to_file: bool, run_id: str) -> str:
        """Processes a message using the agent, adapting to the agent's capabilities.

        Args:
            flags: The flag list containing sensor or event flags to process
            save_to_file: Whether to save the processed data to a file
            run_id: Unique identifier for the run

        Returns:
            The agent's response as a string
        """
        # Only include keys that are actually present in the agent output and relevant to the workflow
        collection: dict[str, object] = {
            "flags": flags.flags,
        }
        initial_pad_values: PadValues | None = None
        post_pad_values: PadValues | None = None
        pre_pad_values: PadValues | None = None
        highest_pad_event: PadValues | None = None

        self.logger.info("Processing agent interaction")

        if self.agent.emotional_model and self.agent.profile.emodel:
            initial_pad_values = self.agent.emotional_model.get_pad().copy()
            new_message = process_flags(
                flags=flags,
                llm=self.agent.profile.llm,
                emo_response=self.agent.emotional_model,
                logger=self.logger,
            )
            collection["initial_pad"] = initial_pad_values
        else:
            new_message = process_flags(flags=flags, llm=self.agent.profile.llm, logger=self.logger)

        self.chat_history.append(new_message)
        full_chat_history = self.chat_history

        collection["initial_message"] = new_message.content

        self.logger.debug("Created message from flags")

        if self.can_remember:
            full_chat_history = [self.summarized_history, *full_chat_history]

        add_message_to_db(
            db=self.db,
            agent_id=self.agent.profile.agent_id,
            plant_id=self.plant_id,
            content=str(new_message.content),
            sender="human" if isinstance(new_message, HumanMessage) else "system",
            pad_values=initial_pad_values,
            summary=False,
        )

        agent_start_time = time.time()
        self.logger.info("Running agent with chat history")
        agent_output = self.agent.run(
            chat_history=full_chat_history,
            recent_interaction=self.summarized_history if self.can_remember else None,
            run_simulation=self.simulation_mode,
        )
        agent_elapsed = time.time() - agent_start_time

        self.logger.info("Agent run completed")
        collection["agent_run_time"] = round(agent_elapsed, 2)
        collection["interaction_time"] = get_formatted_time()

        # Add robust tool output fields if present
        if "tool_calls" in agent_output:
            collection["tool_calls"] = agent_output["tool_calls"]

        if "tool_responses" in agent_output:
            collection["tool_responses"] = agent_output["tool_responses"]

        # Add reasoning trace to collection (if you want to keep the trace for debugging)
        if "all_messages" in agent_output:
            collection["trace"] = self.format_trace(agent_output["all_messages"])

        if not agent_output or "final_message" not in agent_output:
            self.logger.warning("Agent output is empty or invalid")
            return "No response from agent"

        self.chat_history.append(agent_output["final_message"])
        collection["agent_response"] = agent_output["final_message"].content
        collection["call_count"] = agent_output.get("call_count")

        # Update emotional model and get PAD values if applicable
        if self.agent.emotional_model:
            if self.agent.profile.emodel and "pad_after" in agent_output:
                collection["pad_agent_response"] = agent_output.get("pad_after")

            if self.agent.profile.appraisal_type in {"pre", "both"} and "pad_before" in agent_output:
                collection["pad_before"] = agent_output.get("pad_before")

        # Save agent response to database
        add_message_to_db(
            db=self.db,
            agent_id=self.agent.profile.agent_id,
            plant_id=self.plant_id,
            content=str(agent_output["final_message"].content),
            sender="ai",
            pre_pad_values=pre_pad_values,
            pad_values=post_pad_values,
            summary=False,
        )

        if self.agent.profile.emodel and self.agent.emotional_model:
            highest_pad_event = self.agent.emotional_model.get_highest_severity_event_pad().copy()
            collection["highest_pad_event"] = highest_pad_event

        self.logger.info("Managing chat history")
        new_history, new_summary = manage_chat_history(monitoring_system=self)
        self.logger.debug("Chat history management complete")

        self.chat_history = new_history

        # Save summary if applicable
        if self.summarized_history != new_summary:
            self.logger.info("History summary updated")
            self.summarized_history = new_summary
            summarized_content = str(self.summarized_history.content)

            add_message_to_db(
                db=self.db,
                agent_id=self.agent.profile.agent_id,
                content=summarized_content,
                plant_id=self.plant_id,
                sender="system",
                pad_values=initial_pad_values,
                summary=True,
            )
            collection["summary"] = summarized_content

        if save_to_file:
            save_data_to_file(data=collection, run_id=run_id)

        self.logger.info("Agent processing complete")

        return str(agent_output["final_message"].content)

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags using Flagger.check_all()."""
        self.logger.info("Starting flag checking thread")

        try:
            while self.running:
                # Check for flags
                flags = self.flagger.check_all() if self.flagger else FlagList(flags=[])

                # Process flags if available
                if flags.has_flags():
                    self.logger.info("Flags detected: %s", ", ".join(flags.flags[:3]))
                    self.shared_queue.put(flags)

                time.sleep(0.1)

        except Exception:
            self.logger.exception("Error in flag checking thread")
        finally:
            self.logger.info("Exiting flag checking thread.")

    def run(self, started_event: threading.Event | None = None) -> None:
        """Starts the main loop and threads for message processing and flag checking."""
        self.logger.info("Starting plant monitoring system")
        process_thread = None
        self.running = True

        if started_event:
            started_event.set()
            self.logger.debug("Started event set")

        # Skip flag checking thread if we're in simulation mode or threads are disabled
        if not self.simulation_mode:
            self.logger.info("Starting flag checking thread")
            flag_thread = threading.Thread(
                target=self.check_flags,
                daemon=True,
                name=f"FlagThread-{self.agent.profile.agent_id}",
            )
            flag_thread.start()

            self.logger.info("Starting monitoring threads")
            process_thread = threading.Thread(
                target=self.process_messages,
                args=(False, True, self.agent.profile.agent_type),
                daemon=True,
                name=f"ProcessThread-{self.agent.profile.agent_id}",
            )
            process_thread.start()
            self.logger.info("Monitoring threads started successfully")

        else:
            self.logger.info("Monitoring threads skipped due to configuration")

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
