"""Used to create a PlantMonitoringSystem class that monitors plant conditions"""

import logging
import threading
import time
from queue import Empty, Queue

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from src.agent import PlantAgent
from src.database import ChromaManager, Database, add_message_to_db
from src.helpers import (
    get_time,
    manage_chat_history,
    process_flags,
    save_data_to_file,
    save_flags_to_file,
)

from src.used_types import FlagList, PadValues
from src.utils.logging_config import get_component_logger
from src.utils import timing_decorator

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
        plant_id: int,
        max_history: int = 15,
        max_keep: int = 4,
    ):
        # Agent information
        self.agent = agent
        self.plant_id = plant_id
        # Database
        self.db = db

        # Setup logger
        self.logger = get_component_logger("monitoring", "monitor", level=logging.INFO)
        self.logger.info(
            "Initializing Plant Monitoring System",
            extra={
                "agent_id": agent.agent_id,
                "plant_id": plant_id,
                "agent_type": agent.profile.agent_type.value,
                "memory_enabled": agent.profile.memory_enabled,
                "emotional_model": bool(agent.profile.emodel),
                "max_history": max_history,
                "max_keep": max_keep,
                "component": "monitoring",
            },
        )

        # Chroma and Memory Manager
        self.chroma_manager = chroma_manager
        self.max_history = max_history
        self.max_keep = max_keep

        # setup data structures
        self.shared_queue: Queue[FlagList] = Queue()
        self.chat_history: list[BaseMessage] = []
        self.summarized_history = SystemMessage(content="You just awoke from your slumber.")

        # Setup Flagger
        self.flagger = Flagger(db, self.plant_id)
        # set running to False
        self.running = False

        self.logger.info(
            "Plant Monitoring System initialized",
            extra={
                "agent_id": agent.agent_id,
                "plant_id": plant_id,
                "chroma_enabled": chroma_manager is not None,
                "component": "monitoring",
            },
        )

    def process_messages(self, return_message: bool = False, save_to_file: bool = True) -> str | None:
        """Processes messages from the shared queue based on agent capabilities.
        Args:
            return_message: Whether to return the processed message.
        Returns:
            The processed message if return_message is True, otherwise an empty string.
        """
        self.logger.info(
            "Starting message processing thread",
            extra={
                "agent_id": self.agent.agent_id,
                "plant_id": self.plant_id,
                "save_to_file": save_to_file,
                "return_message": return_message,
                "component": "monitoring",
            },
        )

        while self.running:
            try:
                # Get flags from queue or continue if empty
                start_time = time.time()
                flags = self.shared_queue.get(timeout=1)
                self.logger.debug(
                    "Retrieved flags from queue",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "plant_id": self.plant_id,
                        "flags": flags.flags,
                        "queue_size": self.shared_queue.qsize(),
                        "component": "monitoring",
                    },
                )

                if save_to_file:
                    # Save flags to file if requested
                    save_flags_to_file(flags=flags)
                    self.logger.debug(
                        "Saved flags to file",
                        extra={
                            "agent_id": self.agent.agent_id,
                            "flags": flags.flags,
                            "component": "monitoring",
                        },
                    )

                # Process the flags and get response
                self.logger.debug(
                    "Processing flags",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "plant_id": self.plant_id,
                        "flags": flags.flags,
                        "component": "monitoring",
                    },
                )
                message = self.process_agent(flags=flags, save_to_file=save_to_file)

                elapsed = time.time() - start_time
                self.logger.debug(
                    "Completed flag processing cycle",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "elapsed_ms": round(elapsed * 1000, 2),
                        "response_length": len(message) if message else 0,
                        "component": "monitoring",
                    },
                )

                if return_message:
                    return message

            except Empty:
                continue
            except (ValueError, RuntimeError) as e:
                self.logger.error(
                    "Error processing flags",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "component": "monitoring",
                    },
                )
                if return_message:
                    return f"Error: {e}"
                raise

        self.logger.info(
            "Message processing thread stopped",
            extra={
                "agent_id": self.agent.agent_id,
                "plant_id": self.plant_id,
                "component": "monitoring",
            },
        )
        return None

    @timing_decorator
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
        pad_values: PadValues | None = None
        new_pad_values: PadValues | None = None
        pre_pad_values: PadValues | None = None
        chroma_manager: ChromaManager | None = None
        highest_pad_event: PadValues | None = None

        start_time = time.time()
        self.logger.info(
            "Processing agent interaction",
            extra={
                "agent_id": self.agent.agent_id,
                "plant_id": self.plant_id,
                "flags": flags.flags,
                "has_emotional_model": self.agent.emotional_model is not None,
                "memory_enabled": self.agent.profile.memory_enabled,
                "component": "monitoring",
            },
        )

        # Get message from flags
        new_message = process_flags(flags=flags, llm=self.agent.llm)
        self.chat_history.append(new_message)
        full_chat_history = list(self.chat_history)

        message_type = "HumanMessage" if isinstance(new_message, HumanMessage) else "SystemMessage"
        self.logger.debug(
            "Created message from flags",
            extra={
                "agent_id": self.agent.agent_id,
                "message_type": message_type,
                "message_length": len(new_message.content),
                "history_length": len(self.chat_history),
                "component": "monitoring",
            },
        )

        if self.agent.emotional_model is not None and self.agent.profile.emodel:
            pad_values = self.agent.emotional_model.get_pad()
            self.logger.debug(
                "Retrieved PAD values from emotional model",
                extra={
                    "agent_id": self.agent.agent_id,
                    "pad_values": pad_values,
                    "component": "monitoring",
                },
            )

        if self.agent.profile.memory_enabled:
            chroma_manager = self.chroma_manager
            full_chat_history = [self.summarized_history] + full_chat_history
            self.logger.debug(
                "Added summarized history to chat history",
                extra={
                    "agent_id": self.agent.agent_id,
                    "summary_length": len(self.summarized_history.content),
                    "full_history_length": len(full_chat_history),
                    "component": "monitoring",
                },
            )

        # Save initial message to database
        sender_type = "human" if isinstance(new_message, HumanMessage) else "system"

        add_message_to_db(
            db=self.db,
            agent_id=self.agent.agent_id,
            plant_id=self.plant_id,
            content=str(new_message.content),
            sender=sender_type,
            pad_values=pad_values,
        )

        self.logger.debug(
            "Saved initial message to database",
            extra={
                "agent_id": self.agent.agent_id,
                "sender_type": sender_type,
                "has_pad_values": pad_values is not None,
                "component": "monitoring",
            },
        )

        if save_to_file:
            collection["initial_message"] = str(new_message.content)
            collection["pad_initial_message"] = pad_values

        # Run agent
        agent_start_time = time.time()
        self.logger.info(
            "Running agent with chat history",
            extra={
                "agent_id": self.agent.agent_id,
                "history_length": len(full_chat_history),
                "component": "monitoring",
            },
        )

        agent_output = self.agent.run(chat_history=full_chat_history)
        agent_elapsed = time.time() - agent_start_time

        self.logger.info(
            "Agent run completed",
            extra={
                "agent_id": self.agent.agent_id,
                "elapsed_ms": round(agent_elapsed * 1000, 2),
                "has_output": agent_output is not None,
                "component": "monitoring",
            },
        )

        if not agent_output:
            self.logger.warning(
                "Agent output is empty or invalid",
                extra={
                    "agent_id": self.agent.agent_id,
                    "component": "monitoring",
                },
            )
            return "No response from agent"  # Provide fallback return value

        # Add agent response to chat history
        if "final_message" not in agent_output:
            self.logger.error(
                "Agent output missing final_message key",
                extra={
                    "agent_id": self.agent.agent_id,
                    "available_keys": list(agent_output.keys()),
                    "component": "monitoring",
                },
            )
            return "Error: Agent response format invalid"

        self.chat_history.append(agent_output["final_message"])
        self.logger.debug(
            "Added agent response to chat history",
            extra={
                "agent_id": self.agent.agent_id,
                "response_length": len(agent_output["final_message"].content),
                "history_length": len(self.chat_history),
                "component": "monitoring",
            },
        )

        # Update emotional model and get PAD values if applicable
        if self.agent.emotional_model is not None:
            if self.agent.profile.emodel:
                new_pad_values = self.agent.emotional_model.get_pad()
                self.logger.debug(
                    "Retrieved updated PAD values after agent response",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "pad_values": new_pad_values,
                        "component": "monitoring",
                    },
                )

            if self.agent.profile.appraisal_type in ["pre", "both"]:
                pre_pad_values = agent_output.get("pad_before")
                self.logger.debug(
                    "Retrieved pre-appraisal PAD values",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "pre_pad_values": pre_pad_values,
                        "component": "monitoring",
                    },
                )

        # Save agent response to database
        add_message_to_db(
            db=self.db,
            agent_id=self.agent.agent_id,
            plant_id=self.plant_id,
            content=str(agent_output["final_message"].content),
            sender="ai",
            pre_pad_values=pre_pad_values,
            pad_values=new_pad_values,
        )

        self.logger.debug(
            "Saved agent response to database",
            extra={
                "agent_id": self.agent.agent_id,
                "content_length": len(agent_output["final_message"].content),
                "has_pre_pad": pre_pad_values is not None,
                "has_pad": new_pad_values is not None,
                "component": "monitoring",
            },
        )

        if save_to_file:
            collection["agent_response"] = str(agent_output["final_message"].content)
            collection["pad_agent_response"] = new_pad_values
            collection["pad_before"] = pre_pad_values

        if self.agent.profile.emodel and self.agent.emotional_model is not None:
            highest_pad_event = self.agent.emotional_model.get_highest_severity_event_pad()
            if save_to_file:
                collection["highest_pad_event"] = highest_pad_event

        # Manage chat history
        history_start_time = time.time()
        self.logger.debug(
            "Managing chat history",
            extra={
                "agent_id": self.agent.agent_id,
                "current_length": len(self.chat_history),
                "max_history": self.max_history,
                "max_keep": self.max_keep,
                "component": "monitoring",
            },
        )

        new_history, new_summary = manage_chat_history(
            chat_history=self.chat_history,
            llm=self.agent.llm,
            summarized_history=self.summarized_history,
            chroma_manager=chroma_manager,
            max_history=self.max_history,
            keep_history=self.max_keep,
            highest_pad_event=highest_pad_event,
        )

        history_elapsed = time.time() - history_start_time
        summary_changed = self.summarized_history != new_summary

        self.logger.debug(
            "Chat history management complete",
            extra={
                "agent_id": self.agent.agent_id,
                "new_history_length": len(new_history),
                "summary_changed": summary_changed,
                "elapsed_ms": round(history_elapsed * 1000, 2),
                "component": "monitoring",
            },
        )

        self.chat_history = new_history
        self.summarized_history = new_summary

        # Save summary if applicable
        if summary_changed:
            summarized_content = str(self.summarized_history.content)
            self.logger.info(
                "History summary updated",
                extra={
                    "agent_id": self.agent.agent_id,
                    "summary_length": len(summarized_content),
                    "component": "monitoring",
                },
            )

            add_message_to_db(
                db=self.db,
                agent_id=self.agent.agent_id,
                content=summarized_content,
                plant_id=self.plant_id,
                sender="system",
                pad_values=pad_values,
                summary=True,
            )
            if save_to_file:
                collection["summary"] = summarized_content

        if save_to_file:
            save_data_to_file(collection)
            self.logger.debug(
                "Saved interaction data to file",
                extra={
                    "agent_id": self.agent.agent_id,
                    "collection_keys": list(collection.keys()),
                    "component": "monitoring",
                },
            )

        total_elapsed = time.time() - start_time
        self.logger.info(
            "Agent processing complete",
            extra={
                "agent_id": self.agent.agent_id,
                "total_elapsed_ms": round(total_elapsed * 1000, 2),
                "response_length": len(agent_output["final_message"].content),
                "component": "monitoring",
            },
        )

        return str(agent_output["final_message"].content)

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags using Flagger.check_all()."""
        self.logger.info(
            "Starting flag checking thread",
            extra={
                "agent_id": self.agent.agent_id,
                "plant_id": self.plant_id,
                "component": "monitoring",
            },
        )

        # Ensure nothing_for_thirty attribute exists
        if not hasattr(self, "nothing_for_thirty"):
            self.nothing_for_thirty = get_time()

        while self.running:
            start_time = time.time()
            flags = self.flagger.check_all()
            check_elapsed = time.time() - start_time

            if flags.has_flags():
                self.logger.info(
                    "Flags detected during check",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "plant_id": self.plant_id,
                        "flags": flags.flags,
                        "flag_count": len(flags.flags),
                        "check_elapsed_ms": round(check_elapsed * 1000, 2),
                        "component": "monitoring",
                    },
                )
                self.nothing_for_thirty = get_time()
                self.shared_queue.put(flags)
            else:
                self.logger.debug(
                    "No flags detected during check",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "plant_id": self.plant_id,
                        "check_elapsed_ms": round(check_elapsed * 1000, 2),
                        "component": "monitoring",
                    },
                )
            time.sleep(1)

        self.logger.info(
            "Exiting flag checking thread",
            extra={
                "agent_id": self.agent.agent_id,
                "plant_id": self.plant_id,
                "component": "monitoring",
            },
        )

    def run(self, started_event: threading.Event | None = None) -> None:
        """Starts the main loop and threads for message processing and flag checking."""
        self.logger.info(
            "Starting plant monitoring system",
            extra={
                "agent_id": self.agent.agent_id,
                "plant_id": self.plant_id,
                "component": "monitoring",
            },
        )

        self.running = True
        if started_event:
            started_event.set()
            self.logger.debug(
                "Started event set",
                extra={
                    "agent_id": self.agent.agent_id,
                    "component": "monitoring",
                },
            )

        process_thread = threading.Thread(target=self.process_messages, daemon=True, name=f"ProcessThread-{self.agent.agent_id}")
        flag_thread = threading.Thread(target=self.check_flags, daemon=True, name=f"FlagThread-{self.agent.agent_id}")

        self.logger.debug(
            "Starting monitoring threads",
            extra={
                "agent_id": self.agent.agent_id,
                "process_thread": process_thread.name,
                "flag_thread": flag_thread.name,
                "component": "monitoring",
            },
        )

        process_thread.start()
        flag_thread.start()

        self.logger.info(
            "Monitoring threads started successfully",
            extra={
                "agent_id": self.agent.agent_id,
                "process_thread_id": process_thread.ident,
                "flag_thread_id": flag_thread.ident,
                "component": "monitoring",
            },
        )

        try:
            while self.running:
                time.sleep(1)
        except ValueError as e:
            self.logger.error(
                "Value error in main monitoring loop",
                extra={
                    "agent_id": self.agent.agent_id,
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "component": "monitoring",
                },
            )
        finally:
            if process_thread is not None and process_thread.is_alive():
                self.logger.info(
                    "Joining process thread",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "thread_id": process_thread.ident,
                        "thread_name": process_thread.name,
                        "component": "monitoring",
                    },
                )
                process_thread.join()
                self.logger.debug(
                    "Process thread joined",
                    extra={
                        "agent_id": self.agent.agent_id,
                        "component": "monitoring",
                    },
                )
