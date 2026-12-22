"""Used to create a PlantMonitoringSystem class that monitors plant conditions."""

import logging
from queue import Empty, Queue
import threading
import time

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from src.agent import PlantAgent
from src.database import Database, add_message_to_db
from src.helpers import (
    feeling_of_exchange,
    get_conditions,
    manage_chat_history,
    process_flags,
    save_data_to_file,
    save_flags_to_file,
)
from src.used_types import FlagList, PadValues, ProcessedInteraction
from src.utils.logging_config import get_component_logger
from src.utils.time_utils import get_formatted_time

from .flagger import Flagger

MAX_RECALLED = 3  # memories that can come back by themselves during one event
FLAG_ERROR_PAUSE = 30  # seconds to wait after a failed sensor check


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
    ) -> None:
        """Initialize the PlantMonitoringSystem.

        Args:
            db: Database instance for storing messages and flags.
            agent: PlantAgent instance for interacting with the plant.
            verbose: Whether to enable verbose logging.
            max_history: Maximum number of messages to keep in chat history.
            max_keep: Maximum number of messages to keep in memory.
            simulation_mode: Whether readings come from the flags of a run instead of the real sensors.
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
        self.current_conditions: dict[str, float] = {}
        # Chat arrives on another thread than sensor events; mood and history change one message at a time
        self._processing_lock = threading.Lock()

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
            except Exception:
                if return_message:
                    raise
                # One failed event, such as a model that is unreachable, must not end the plant's life
                self.logger.exception("Event skipped")

        self.logger.info("Message processing thread stopped")
        return None

    def answer(self, flags: FlagList, *, save_to_file: bool, run_id: str) -> str | None:
        """Process one message at once, without the queue that the sensor events go through.

        Args:
            flags: The message, usually from a person
            save_to_file: Whether to save the processed data to a file
            run_id: Unique identifier for the run

        Returns:
            The reply, or None when the system is not running
        """
        with self._processing_lock:
            # The system may have stopped while an earlier message was being processed
            if not self.running:
                return None
            return self._process_agent(flags=flags, save_to_file=save_to_file, run_id=run_id)

    def _recall(self, event: str, mood: PadValues | None) -> list[ProcessedInteraction]:
        """Return the memories that an event brings back by itself.

        Args:
            event: Description of the event
            mood: Mood before the event, which makes memories with a similar mood surface sooner

        Returns:
            The memories, best first; empty for agents without memory
        """
        if not self.chroma_manager or not self.can_remember:
            return []
        recalled = self.chroma_manager.recall(
            query_text=event,
            emotionality=mood or PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
            n=MAX_RECALLED,
            conditions=self.current_conditions,
        )
        # The latest summary is already in front of the agent
        latest = str(self.summarized_history.content)
        return [memory for memory in recalled if (memory["summary"] or "") not in latest]

    def process_agent(self, flags: FlagList, save_to_file: bool, run_id: str) -> str:
        """Processes a message using the agent, adapting to the agent's capabilities.

        Args:
            flags: The flag list containing sensor or event flags to process
            save_to_file: Whether to save the processed data to a file
            run_id: Unique identifier for the run

        Returns:
            The agent's response as a string
        """
        with self._processing_lock:
            return self._process_agent(flags=flags, save_to_file=save_to_file, run_id=run_id)

    def _process_agent(self, flags: FlagList, save_to_file: bool, run_id: str) -> str:
        """Do the work of process_agent, while no other message is being processed."""
        # Only include keys that are actually present in the agent output and relevant to the workflow
        collection: dict[str, object] = {
            "flags": flags.flags,
        }
        initial_pad_values: PadValues | None = None
        post_pad_values: PadValues | None = None
        pre_pad_values: PadValues | None = None
        highest_pad_event: PadValues | None = None

        self.logger.info("Processing agent interaction")

        self.current_conditions = get_conditions(flags, simulation=self.simulation_mode, db=self.db, plant_id=self.plant_id)
        new_message = process_flags(
            flags=flags,
            llm=self.agent.profile.llm,
            logger=self.logger,
            conditions=self.current_conditions,
        )
        # Kept with the message, so a later summary can tell under which readings it happened
        new_message.additional_kwargs["conditions"] = self.current_conditions
        if self.agent.emotional_model and self.agent.profile.emodel:
            initial_pad_values = self.agent.emotional_model.get_pad().copy()
            collection["initial_pad"] = initial_pad_values
        earlier_events = list(self.agent.emotional_model.get_events()) if self.agent.emotional_model else []

        # Added to the history together with the reply, so a failed event leaves nothing behind
        full_chat_history = [*self.chat_history, new_message]

        collection["initial_message"] = new_message.content
        collection["conditions"] = self.current_conditions

        recalled = self._recall(event=str(new_message.content), mood=initial_pad_values)
        if self.can_remember:
            collection["recalled"] = recalled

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
            conditions=self.current_conditions,
            recalled=recalled,
        )
        agent_elapsed = time.time() - agent_start_time

        self.logger.info("Agent run completed")
        collection["agent_run_time"] = round(agent_elapsed, 2)
        collection["interaction_time"] = get_formatted_time()

        # Add robust tool output fields if present
        collection |= {key: agent_output[key] for key in ("tool_calls", "tool_responses") if key in agent_output}

        # Add reasoning trace to collection (if you want to keep the trace for debugging)
        if "all_messages" in agent_output:
            collection["trace"] = self.format_trace(agent_output["all_messages"])

        if not agent_output or "final_message" not in agent_output:
            self.logger.warning("Agent output is empty or invalid")
            return "No response from agent"

        self.chat_history += [new_message, agent_output["final_message"]]
        collection["agent_response"] = agent_output["final_message"].content
        collection["call_count"] = agent_output.get("call_count")

        # Update emotional model and get PAD values if applicable
        if self.agent.emotional_model:
            # Kept with the message, so a later summary tells how it felt then, not how the plant feels by that time
            new_message.additional_kwargs["feeling"] = feeling_of_exchange(self.agent.emotional_model, earlier_events)

            if self.agent.profile.emodel and "pad_after" in agent_output:
                collection["pad_agent_response"] = agent_output.get("pad_after")

            if self.agent.profile.appraisal_type in {"pre", "both"} and "pad_before" in agent_output:
                collection["pad_before"] = agent_output.get("pad_before")

            if "appraised_by" in agent_output:
                collection["appraised_by"] = agent_output["appraised_by"]

            pre_pad_values = agent_output.get("pad_before") or initial_pad_values
            post_pad_values = self.agent.emotional_model.get_pad().copy()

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

        if new_summary := self._trim_history(initial_pad_values):
            collection["summary"] = new_summary

        if save_to_file:
            save_data_to_file(data=collection, run_id=run_id)

        self.logger.info("Agent processing complete")

        return str(agent_output["final_message"].content)

    def _trim_history(self, mood: PadValues | None) -> str | None:
        """Move old messages into memory when the history is full.

        Args:
            mood: Mood to store with the summary

        Returns:
            The new summary, or None when none was made
        """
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
                pad_values=mood,
                summary=True,
            )
            return summarized_content
        return None

    def check_flags(self, stop: threading.Event | None = None) -> None:
        """Monitors plant conditions by checking various sensor flags using Flagger.check_all().

        Args:
            stop: Set when the run that this worker belongs to ends; also cuts a pause short
        """
        self.logger.info("Starting flag checking thread")
        stop = stop or threading.Event()

        while self.running and not stop.is_set():
            pause = 0.1
            try:
                flags = self.flagger.check_all() if self.flagger else FlagList(flags=[])
                if flags.has_flags():
                    self.logger.info("Flags detected: %s", ", ".join(flags.flags[:3]))
                    self.shared_queue.put(flags)
            except Exception:
                # The database may be back at the next check
                self.logger.exception("Error while checking flags")
                pause = FLAG_ERROR_PAUSE
            stop.wait(pause)

        self.logger.info("Exiting flag checking thread.")

    def run(self, started_event: threading.Event | None = None) -> None:
        """Starts the main loop and threads for message processing and flag checking."""
        self.logger.info("Starting plant monitoring system")
        process_thread = None
        flag_thread = None
        stop = threading.Event()
        self.running = True

        if started_event:
            started_event.set()
            self.logger.debug("Started event set")

        # Skip flag checking thread if we're in simulation mode or threads are disabled
        if not self.simulation_mode:
            self.logger.info("Starting flag checking thread")
            flag_thread = threading.Thread(
                target=self.check_flags,
                args=(stop,),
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
            stop.set()
            if flag_thread is not None:
                self.logger.info("Joining flag thread")
                flag_thread.join()
            if process_thread is not None and process_thread.is_alive():
                self.logger.info("Joining process thread")
                process_thread.join()
                self.logger.debug("Process thread joined")
