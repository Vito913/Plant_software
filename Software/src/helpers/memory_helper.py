"""This module provides helper functions for managing chat memory and interacting with a database."""

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.used_types import EmotionalResponseProtocol, FlagList
from src.utils.logging_config import get_component_logger

if TYPE_CHECKING:
    from src.plant_monitoring.plant_monitoring_system import PlantMonitoringSystem

type UpdatedChatHistory = tuple[list[BaseMessage], SystemMessage]

logger = get_component_logger(component="agent", name="memory", level=logging.INFO)

# Global override for output directory
OUTPUT_DIR_OVERRIDE: str | None = None


def determine_output_dir() -> Path:
    """Determine the appropriate output directory based on environment or override."""
    if OUTPUT_DIR_OVERRIDE:
        output_dir = Path(OUTPUT_DIR_OVERRIDE)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("Using override output dir: %s", output_dir)
        return output_dir

    # Check if we're running in a Docker environment
    if os.environ.get("PYTHONPATH", "").startswith("/app"):
        # Create output directory if it doesn't exist
        output_dir = Path("/app/output")
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("Running in Docker environment, using %s for output", output_dir)
        return output_dir

    # Default path for non-Docker environments
    output_dir = Path("./output")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def summarize_chat_history(
    chat_history: list[BaseMessage],
    llm: ChatOpenAI,
    emodel: EmotionalResponseProtocol | None,
) -> str:
    """Summarize the chat history to a shorter form for memory."""
    chat_str = "\n".join([f"{msg.__class__.__name__}: {msg.content}" for msg in chat_history])
    # Count message types to understand context
    human_messages = sum(1 for msg in chat_history if hasattr(msg, "__class__") and msg.__class__.__name__ == "HumanMessage")
    ai_messages = sum(1 for msg in chat_history if hasattr(msg, "__class__") and msg.__class__.__name__ == "AIMessage")

    # Base prompt for summarization
    prompt = """
    Create a brief, natural first-person memory of my recent experiences.
    Use the first person to describe key events, emotions, and actions that occurred during the interactions,
    as if you're recounting your own participation.

    Memory context:
    """

    # Add context about what type of interaction this was
    if human_messages > 0 and ai_messages > 0:
        prompt += """
        These messages include both environmental information the agent sensed AND conversation with a human.
        When recalling this experience, distinguish between what the agent sensed about his environment
        versus what a person said to him or asked him to do.
        """
    elif human_messages > 0:
        prompt += """
        These messages primarily contain interaction with a human.
        When recalling this experience, focus on what the person said or asked,
        and how the agent responded to them.
        """
    else:
        prompt += """
        These messages primarily contain environmental information the agent sensed.
        When recalling this experience, focus on what the agent detected about his surroundings
        and how he processed or responded to this information.
        """

    # Add emotional model context if available
    if emodel:
        prompt += f"""
        When summarizing, take into account how the agent felt during the interactions, not being explicit
        on the emotionality but let these values influence your summary.
        The emotionality values are:
        {emodel.get_focused_emotional_state()}
        """
    # Common instructions for the summary format
    prompt += f"""
    Focus on:
    1. Write in natural first-person as if a human is remembering what just happened
    2. Include only what would actually stand out in short-term memory
    3. Actions taken or decisions made by the agent during the interactions.
    4. Make sure to describe it as if you, the model, are narrating your involvement in the interaction.
    5. Use simple, direct language that feels genuine
    6. Generate anywhere from a sentence to four sentences in the summary, feel out the length based on what sticks out.
    Interactions with people or environment:
    {chat_str}

    Your memory (in natural first-person):
    """

    summary = llm.invoke([prompt])
    return str(summary.content)


def manage_chat_history(
    monitoring_system: "PlantMonitoringSystem",
) -> UpdatedChatHistory:
    """Manages chat history based on agent capabilities with type safety."""
    chat_history = monitoring_system.chat_history
    summarized_history = monitoring_system.summarized_history
    max_history = monitoring_system.max_history
    keep_history = monitoring_system.max_keep
    chroma_manager = monitoring_system.chroma_manager
    llm = monitoring_system.agent.profile.llm
    emodel = monitoring_system.agent.profile.emotional_model
    highest_pad_event = None
    if emodel:
        highest_pad_event = emodel.get_highest_severity_event_pad().copy()

    if len(chat_history) >= max_history:
        monitoring_system.logger.debug("Chat history length exceeded max_history. Trimming...")
        new_summary = summarize_chat_history(chat_history=chat_history, llm=llm, emodel=emodel)
        chat_history = chat_history[-keep_history:]
        if chroma_manager and highest_pad_event:
            summarized_history = SystemMessage(content=new_summary)
            chroma_manager.add_interaction(
                emotionality=highest_pad_event,
                summary=new_summary,
            )

    return chat_history, summarized_history


def save_flags_to_file(
    flags: FlagList,
    filename: Path = Path("./output/flags.json"),
    run_id: str | None = None,
) -> None:
    """Save flags to a JSON file with timestamp.

    Args:
        flags: The flags to be saved
        filename: Base path for the flags file
        run_id: Optional run identifier to save to a unique file
    """
    # Use the determined output directory
    output_dir = determine_output_dir()

    # Replace default path if it's the standard one
    if str(filename) == "./output/flags.json":
        filename = output_dir / "flags.json"

    if run_id:
        # Create a unique filename with the run_id
        stem = filename.stem
        suffix = filename.suffix
        filename = filename.with_name(f"{stem}_{run_id}{suffix}")

    new_data = {
        "flags": flags.flags,
        "flag_time": datetime.now(tz=timezone(offset=timedelta(hours=1), name="CET")).isoformat(),
    }

    try:
        # Read the file first if it exists, otherwise create a new list
        with Path.open(filename, encoding="utf-8") as f:
            existing_data = json.load(f)

        # Ensure we have a list
        if not isinstance(existing_data, list):
            existing_data = [existing_data]

        # Then write back the updated data
        existing_data.append(new_data)

        # Ensure directory exists
        filename.parent.mkdir(parents=True, exist_ok=True)

        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2)

        logger.debug("Saved flags to %s", filename)

    except (FileNotFoundError, json.JSONDecodeError):
        # If the file is missing or corrupted, save the new data
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump([new_data], f, indent=2)
        logger.debug("Saved flags to %s", filename)

    except Exception:
        logger.exception("Error saving flags to %s", filename)
        # If there was an error, try to save to a backup file
        backup_file = filename.with_name(f"{filename.stem}_backup{filename.suffix}")
        try:
            with Path.open(backup_file, "w", encoding="utf-8") as f:
                json.dump([new_data], f, indent=2)
            logger.info("Saved flags to backup file: %s", backup_file)
        except Exception:
            logger.exception("Failed to save flags to backup file")


def save_data_to_file(
    data: dict[str, Any],
    filename: Path = Path("./output/data.json"),
    run_id: str | None = None,
) -> None:
    """Saves data from the run of Agent to a JSON file.

    Args:
        data: The data to be saved
        filename: Base path for the data file
        run_id: Optional run identifier to save to a unique file
    """
    # Use the determined output directory
    output_dir = determine_output_dir()

    # Replace default path if it's the standard one
    if str(filename) == "./output/data.json":
        filename = output_dir / "data.json"

    if run_id:
        # Create a unique filename with the run_id
        stem = filename.stem
        suffix = filename.suffix
        filename = filename.with_name(f"{stem}_{run_id}{suffix}")

    try:
        # Read the file first if it exists, otherwise create a new list
        with Path.open(filename, encoding="utf-8") as f:
            existing_data = json.load(f)

        # Ensure we have a list
        if not isinstance(existing_data, list):
            existing_data = [existing_data]

        # Then write back the updated data
        existing_data.append(data)

        # Ensure directory exists
        filename.parent.mkdir(parents=True, exist_ok=True)

        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2)

        logger.debug("Saved data to %s", filename)
    except (FileNotFoundError, json.JSONDecodeError):
        # If the file is missing or corrupted, save the new data
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump([data], f, indent=2)
        logger.debug("Saved data to %s", filename)

    except Exception:
        logger.exception("Error saving data to %s", filename)
        # If there was an error, try to save to a backup file
        backup_file = filename.with_name(f"{filename.stem}_backup{filename.suffix}")
        try:
            with Path.open(backup_file, "w", encoding="utf-8") as f:
                json.dump([data], f, indent=2)
            logger.info("Saved data to backup file: %s", backup_file)
        except Exception:
            logger.exception("Failed to save data to backup file")
