"""Used to create a PlantMonitoringSystem class that monitors plant conditions"""

import json
import threading
import time
from datetime import datetime, timedelta
from queue import Empty, Queue

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agent import PlantAgent
from database import (
    ChromaManager,
    Database,
    add_message_to_db,
)
from used_types.emotion_types import EmotionalResponseProtocol
from helpers import get_formatted_time, get_time
from used_types import AgentCapabilities, AgentType, FlagList
from helpers.log_config import get_component_logger

from .flagger import Flagger
from .plant_monitoring_helpers import (
    manage_chat_history,
    process_flags,
)

# Type alias for recent flags list
RecentFlags = list[tuple[FlagList, datetime]]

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
    ) -> None:
        self.start_time = get_time()
        self.agent_id: int = agent.agent_id
        self.running: bool = False
        self.plant_id: int = 1
        self.agent: PlantAgent = agent
        self.agent_type: AgentType = agent_type
        self.logger = get_component_logger("monitoring", f"plant_system_{self.agent_id}")
        
        # Log initialization details
        self.logger.info("Initializing PlantMonitoringSystem", extra={
            "agent_id": self.agent_id,
            "plant_id": self.plant_id,
            "agent_type": agent_type.value,
            "max_history": max_history,
            "max_keep": max_keep,
            "has_chroma": bool(chroma_manager),
            "start_time": self.start_time.isoformat()
        })

        # Database
        self.db: Database = db
        self.max_history: int = max_history
        self.max_keep: int = max_keep

        # System metrics
        self.total_flags_processed: int = 0
        self.total_messages_processed: int = 0
        self.last_metrics_log: datetime = self.start_time

        # Chroma Manager
        self.chroma_manager: ChromaManager | None = chroma_manager

        # Store agent configuration
        self.capabilities: AgentCapabilities = agent.capabilities
        self.llm = agent.llm
        self.emotional_model: EmotionalResponseProtocol | None = agent.emotional_model

        # Setup data structures
        self.shared_queue: Queue[FlagList] = Queue()
        self.recent_flags: RecentFlags = []
        self.chat_history: list[BaseMessage] = []
        self.summarized_history: SystemMessage = SystemMessage(
            content="You just awoke from your slumber."
        )

        # Initialize timing variables for flagger
        self.check_immediate: datetime = get_time()
        self.environmental_status: datetime = get_time() - timedelta(minutes=5)
        self.nothing_for_thirty: datetime = get_time()
        self.last_trend_check: datetime = get_time()

        # Setup Flagger
        self.flagger = Flagger(db, self.plant_id)
        self.paused: bool = False
        
        self.logger.info("PlantMonitoringSystem initialized successfully", extra={
            "capabilities": self.capabilities.__dict__,
            "has_emotional_model": bool(self.emotional_model),
            "initialization_time": (get_time() - self.start_time).total_seconds()
        })

    def process_messages(
        self, return_message: bool = False, save_used: bool = False, log_file: str | None = None
    ) -> str | None:
        """Processes messages from the shared queue based on agent capabilities."""
        if save_used:
            self.logger.debug("Save updates enabled")

        self.logger.info("Starting message processing thread")
        processed_count = 0
        processing_start_time = get_time()

        while self.running:
            if self.paused:
                time.sleep(1)
                continue

            try:
                flags = self.shared_queue.get(timeout=1)
                process_start = get_time()
                
                self.logger.debug("Processing flags", extra={
                    "flags": flags.get_list(),
                    "queue_size": self.shared_queue.qsize(),
                    "total_processed": self.total_flags_processed
                })
                
                # Log performance metrics every 5 minutes
                current_time = get_time()
                if (current_time - self.last_metrics_log).total_seconds() >= 300:
                    uptime = (current_time - self.start_time).total_seconds()
                    self.logger.info("System metrics", extra={
                        "uptime_hours": uptime / 3600,
                        "flags_per_hour": (self.total_flags_processed * 3600) / uptime if uptime > 0 else 0,
                        "messages_per_hour": (self.total_messages_processed * 3600) / uptime if uptime > 0 else 0,
                        "queue_size": self.shared_queue.qsize(),
                        "recent_flags_count": len(self.recent_flags),
                        "chat_history_size": len(self.chat_history)
                    })
                    self.last_metrics_log = current_time
                
                # Log flags and time if log_file is provided
                if log_file:
                    current_time = get_formatted_time()
                    log_entry = {
                        "time": current_time,
                        "flags": flags.get_list(),
                    }
                    
                    try:
                        response = self.process_agent(flags)
                        log_entry["message"] = response
                        processed_count += 1
                        self.total_messages_processed += 1
                        
                        process_time = (get_time() - process_start).total_seconds()
                        log_entry["process_time"] = process_time
                        
                        self.logger.debug("Message processed", extra={
                            "process_time": process_time,
                            "response_length": len(response) if response else 0
                        })
                        
                    except (ValueError, RuntimeError) as e:
                        log_entry["message"] = f"Error: {e}"
                        self.logger.error("Error processing message", extra={
                            "error": str(e),
                            "flags": flags.get_list(),
                            "process_time": (get_time() - process_start).total_seconds()
                        }, exc_info=True)
                        if not return_message:
                            raise e
                    
                    # Append to log file
                    with open(log_file, "a", encoding="utf-8") as f:
                        json.dump(log_entry, f)
                        f.write("\n")
                else:
                    try:
                        response = self.process_agent(flags)
                        process_time = (get_time() - process_start).total_seconds()
                        
                        self.logger.debug("Message processed successfully", extra={
                            "process_time": process_time,
                            "response_length": len(response) if response else 0
                        })
                        
                        processed_count += 1
                        self.total_messages_processed += 1
                        
                        if return_message:
                            return response
                    except (ValueError, RuntimeError) as e:
                        self.logger.error("Message processing failed", extra={
                            "error": str(e),
                            "flags": flags.get_list(),
                            "process_time": (get_time() - process_start).total_seconds()
                        }, exc_info=True)
                        if return_message:
                            return f"Error: {e}"
                        else:
                            raise e

            except Empty:
                continue

        total_runtime = (get_time() - processing_start_time).total_seconds()
        self.logger.info("Message processing thread exiting", extra={
            "total_processed": processed_count,
            "total_runtime": total_runtime,
            "avg_process_time": total_runtime / processed_count if processed_count > 0 else 0
        })

    def process_agent(self, flags: FlagList) -> str:
        """Processes a message using the agent, adapting to the agent's capabilities."""
        self.logger.debug("Processing agent message", extra={"flags": flags.get_list()})

        message_content, sender = process_flags(flags=flags, llm=self.llm)
        if sender == "human":
            new_message = HumanMessage(content=message_content)
        else:
            new_message = SystemMessage(content=message_content)

        self.chat_history.append(new_message)
        if self.capabilities.emodel and self.emotional_model:
            pad_values = self.emotional_model.get_pad()
        else:
            pad_values = None

        # Save initial message to database
        sender_type = "system" if isinstance(new_message, SystemMessage) else "human"
        add_message_to_db(
            self.db, self.agent_id, self.plant_id, str(new_message.content), sender_type
        )

        # Prepare chat history
        if self.capabilities.memory_enabled:
            full_chat_history = [self.summarized_history] + self.chat_history
        else:
            full_chat_history = self.chat_history

        # Get agent response
        start_time = get_time()
        agent_output = self.agent.run(chat_history=full_chat_history)
        if not agent_output:
            self.logger.warning("Agent output is empty or invalid")
            
        end_time = get_time()
        response_time = (end_time - start_time).total_seconds()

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
            interaction_time=response_time,
        )

        # Log agent interaction details
        self.logger.info("Agent interaction complete", extra={
            "response_time": response_time,
            "message_length": len(agent_output["final_message"].content),
            "has_pad_values": bool(new_pad_values),
            "has_pre_pad": bool(pre_pad_values),
            "used_tools": agent_output.get("used_tools", [])
        })

        previous_summary = self.summarized_history
        # Manage chat history
        self.chat_history, self.summarized_history = manage_chat_history(
            chat_history=self.chat_history,
            agent_capabilities=self.capabilities,
            llm=self.llm,
            summarized_history=self.summarized_history,
            chroma_manager=self.chroma_manager,
            emodel=self.emotional_model,
            max_history=self.max_history,
            keep_history=self.max_keep,
        )

        # Save summary if applicable
        if self.summarized_history != previous_summary:
            if self.emotional_model:
                pad_values = self.emotional_model.get_highest_severity_pad_event()
            else:
                pad_values = None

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
            
            self.logger.info("Chat history summarized", extra={
                "summary_length": len(summarized_content),
                "has_pad_values": bool(pad_values)
            })

        return agent_output["final_message"].content

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags."""
        self.logger.info("Starting flag checking thread")
        flags_processed = 0

        while self.running:
            if self.paused:
                time.sleep(1)
                continue

            current_time = datetime.now()

            try:
                if self.agent_type == AgentType.SENSOR_RAW:
                    self._check_sensor_raw(current_time)
                else:
                    self._check_immediate_conditions(current_time)
                    self._check_environmental_status(current_time)
                    self._check_trends(current_time)
                    self._check_inactivity(current_time)
                self._cleanup_old_flags(current_time)
                flags_processed += 1

            except Exception as e:
                self.logger.error("Error in flag checking loop", extra={
                    "error": str(e),
                    "agent_type": self.agent_type.value
                }, exc_info=True)

            time.sleep(1)

        self.logger.info("Flag checking thread exiting", extra={
            "total_flags_processed": flags_processed
        })

    def run(self, started_event: threading.Event | None = None) -> None:
        """Starts the main loop and threads for message processing and flag checking."""
        self.running = True
        self.logger.info("Starting PlantMonitoringSystem main loop")

        if started_event:
            started_event.set()

        process_thread = threading.Thread(
            target=self.process_messages,
            name=f"ProcessThread-{self.agent_id}",
            daemon=True
        )
        flag_thread = threading.Thread(
            target=self.check_flags,
            name=f"FlagThread-{self.agent_id}",
            daemon=True
        )

        # Start the threads
        process_thread.start()
        flag_thread.start()

        try:
            while self.running:
                time.sleep(1)
        except ValueError as e:
            self.logger.error("Value error in main loop", extra={"error": str(e)})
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
            self.logger.debug("Checking raw sensor data")
            self.environmental_status = current_time
            self._add_flags(FlagList(["run"]), current_time)

    def _check_immediate_conditions(self, current_time: datetime) -> None:
        """Check immediate conditions every 10 seconds."""
        if (current_time - self.check_immediate).seconds > 10:
            if immediate_flags := self.flagger.check_immediate_conditions():
                if immediate_flags.has_flags():
                    self._add_flags(immediate_flags, current_time)
                    self.check_immediate = current_time
                    if "wat" in immediate_flags.get_list():
                        self.flagger.last_watered = current_time
                        self.logger.info("Plant watered")

    def _check_environmental_status(self, current_time: datetime) -> None:
        """Check environmental status every 5 minutes."""
        if (current_time - self.environmental_status).seconds >= 300:
            self.logger.debug("Checking environmental status")
            if env_flags := self.flagger.check_environmental_status():
                if env_flags.has_flags():
                    self._add_flags(env_flags, current_time)
                    self.environmental_status = current_time
                    if "wat" in env_flags.get_list():
                        self.flagger.last_watered = current_time
                        self.logger.info("Plant watered")

    def _check_trends(self, current_time: datetime) -> None:
        """Check trends every hour."""
        if (current_time - self.last_trend_check).seconds > 3600:
            self.logger.debug("Checking environmental trends")
            if trend_flags := self.flagger.check_trends():
                if trend_flags.has_flags():
                    self._add_flags(trend_flags, current_time)
                    self.last_trend_check = current_time

    def _check_inactivity(self, current_time: datetime) -> None:
        """Check for inactivity every 30 minutes."""
        if (current_time - self.nothing_for_thirty).seconds >= 1800:
            self.logger.info("Nothing to do for 30 minutes")
            self._add_flags(FlagList(["huh"]), current_time)

    def _cleanup_old_flags(self, current_time: datetime) -> None:
        """Clean up flags older than 1 hour."""
        original_count = len(self.recent_flags)
        self.recent_flags = [
            (flag, flag_time)
            for flag, flag_time in self.recent_flags
            if (current_time - flag_time).seconds <= 3600
        ]
        if len(self.recent_flags) < original_count:
            self.logger.debug("Cleaned up old flags", extra={
                "removed_count": original_count - len(self.recent_flags)
            })

    def _add_flags(self, flags: FlagList, current_time: datetime) -> None:
        """Add flags to the shared queue and recent flags list."""
        queue_size_before = self.shared_queue.qsize()
        self.shared_queue.put(flags)
        self.recent_flags.append((flags, current_time))
        self.nothing_for_thirty = current_time
        self.total_flags_processed += 1
        
        self.logger.debug("Added new flags", extra={
            "flags": flags.get_list(),
            "queue_size_before": queue_size_before,
            "queue_size_after": self.shared_queue.qsize(),
            "total_flags": self.total_flags_processed,
            "recent_flags_count": len(self.recent_flags)
        })

    def pause(self) -> None:
        """Pause the PlantMonitoringSystem, halting message processing and flag checking."""
        self.paused = True
        self.logger.info("System paused", extra={
            "uptime": (get_time() - self.start_time).total_seconds(),
            "total_flags_processed": self.total_flags_processed,
            "total_messages_processed": self.total_messages_processed
        })

    def resume(self) -> None:
        """Resume the PlantMonitoringSystem."""
        self.paused = False
        self.logger.info("System resumed", extra={
            "pause_duration": (get_time() - self.start_time).total_seconds(),
            "queue_size": self.shared_queue.qsize()
        })
