"""This module provides helper functions for managing chat memory and interacting with a database.

Functions:
    summarize_chat(chat_history: list[BaseMessage], llm: ChatOpenAI) -> BaseMessage:
    summarize_chat_history(chat_history: list[BaseMessage], llm: ChatOpenAI) -> str:
        Summarize the chat history to a shorter form for memory,
        focusing on key events, emotions, and actions.
    manage_memory(
        max_keep: int = 4
        Manage the agent's memory by combining recent interactions and summarized history.
    save_flags_to_file(flags: FlagList, filename: str = "./json/flags.json") -> None:
        Save flags to a JSON file with a timestamp.
    save_data_to_file(data: dict[str, Any], filename: str = "./json/data.json") -> None:
        Save data from the run of Agent to a JSON file.
"""

import json
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.database import ChromaManager
from src.used_types import FlagList, PadValues
from src.utils.logging_config import get_component_logger

from .time_helpers import get_formatted_time

type UpdatedChatHistory = tuple[list[BaseMessage], SystemMessage]

logger = get_component_logger("agent", "memory", level=logging.INFO)


def summarize_chat_history(chat_history: list[BaseMessage], llm: ChatOpenAI) -> str:
    """Summarize the chat history to a shorter form for memory."""
    chat_str = "\n".join([f"{msg.__class__.__name__}: {msg.content}" for msg in chat_history])
    prompt = f"""
    Reflect on the following chat history and summarize it in a few concise sentences.
    Use the first person to describe key events, emotions, and actions that occurred during the conversation,
    as if you're recounting your own participation.
    The response needs to be used as memory for the agent.

    Focus on:
    1. Major events or turning points in the conversation.
    2. Notable emotions that were expressed in the exchange.
    3. Actions taken or decisions made by me (the model) during the conversation.
    4. Make sure to describe it as if you, the model, are narrating your involvement in the conversation.
    5. Maximum 4 sentences in the summary.
    Chat History:
    {chat_str}

    Summary (in first-person):
    """

    summary = llm.invoke([prompt])
    if isinstance(summary.content, str):
        return summary.content

    msg = f"Expected string but got {type(summary.content)}"
    raise ValueError(msg)


def manage_chat_history(
    chat_history: list[BaseMessage],
    llm: ChatOpenAI,
    summarized_history: SystemMessage,
    max_history: int = 15,
    keep_history: int = 5,
    chroma_manager: ChromaManager | None = None,
    highest_pad_event: PadValues | None = None,
) -> UpdatedChatHistory:
    """Manages chat history based on agent capabilities with type safety."""
    if len(chat_history) >= max_history:
        logger.debug("Chat history length exceeded max_history. Trimming...")

        if chroma_manager and highest_pad_event:
            new_summary = summarize_chat_history(chat_history=chat_history, llm=llm)
            chroma_manager.add_interaction(
                time=get_formatted_time(),
                emotionality=highest_pad_event,
                summary=new_summary,
            )

            summarized_history = SystemMessage(content=new_summary)
    chat_history = chat_history[-keep_history:]
    return chat_history, summarized_history


def save_flags_to_file(flags: FlagList, filename: Path = Path("./json/flags.json")) -> None:
    """Save flags to a JSON file with timestamp.

    Args:
        flags (FlagList): The flags to be saved.
        filename (str, optional): The path where the flags should be saved. Defaults to "json/flags.json".
    """
    new_data = {
        "flags": flags.flags,
        "flag_time": datetime.now(tz=timezone(offset=timedelta(hours=1), name="CET")).isoformat(),
    }

    try:
        # Read the file first
        with Path.open(filename, encoding="utf-8") as f:
            existing_data = json.load(f)
            if not isinstance(existing_data, list):
                existing_data = [existing_data]

        # Then write back the updated data
        existing_data.append(new_data)
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2)

    except FileNotFoundError:
        logger.exception("Flags file not found at path: %s", filename)
        # Create the file with initial empty list
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump([new_data], f, indent=2)
        logger.info("Created new flags file at: %s", filename)

    except json.JSONDecodeError:
        logger.exception("Invalid JSON format in %s", filename)
        # Backup the corrupted file and create a new one
        backup_file = f"{filename}.bak"
        shutil.copy2(filename, backup_file)
        logger.info("Backed up corrupted file to %s", backup_file)
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump([new_data], f, indent=2)
        logger.info("Created new flags file with current data at: %s", filename)


def save_data_to_file(data: dict[str, Any], filename: Path = Path("./json/data.json")) -> None:
    """Saves data from the run of Agent to a JSON file."""
    try:
        # Read the file first
        with Path.open(filename, encoding="utf-8") as f:
            existing_data = json.load(f)

        # Then write back the updated data
        existing_data.append(data)
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2)

    except FileNotFoundError:
        logger.exception("Data file not found at path: %s", filename)
        # Create the file with initial empty list
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump([data], f, indent=2)
        logger.info("Created new data file at: %s", filename)
    except json.JSONDecodeError:
        logger.exception("Invalid JSON format in %s", filename)
        # Backup the corrupted file and create a new one
        backup_file = f"{filename}.bak"
        shutil.copy2(filename, backup_file)
        logger.info("Backed up corrupted file to %s", backup_file)
        with Path.open(filename, "w", encoding="utf-8") as f:
            json.dump([data], f, indent=2)
        logger.info("Created new data file with current data at: %s", filename)
