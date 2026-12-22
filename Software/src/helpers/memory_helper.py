"""This module provides helper functions for managing chat memory and interacting with a database."""

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Final

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.used_types import EmotionalEvent, EmotionalResponseProtocol, ExchangeFeeling, FlagList, PadValues
from src.used_types.tool_types import ChatSummary
from src.utils.logging_config import get_component_logger

from .emotion_helpers import pad_to_text

if TYPE_CHECKING:
    from src.plant_monitoring.plant_monitoring_system import PlantMonitoringSystem

type UpdatedChatHistory = tuple[list[BaseMessage], SystemMessage]

MAX_FALLBACK_LENGTH: Final[int] = 1000
LABELLED_SUMMARY: Final = re.compile(
    r"\W*summary\W*?:\W*(?P<summary>.+?)\n\W*felt\W*?:\W*(?P<felt>.+)",
    re.IGNORECASE | re.DOTALL,
)

logger = get_component_logger(component="agent", name="memory", level=logging.INFO)


def _content_text(message: BaseMessage) -> str:
    """Return the text of a message, whose content may also be a list of blocks."""
    if isinstance(message.content, str):
        return message.content
    return "".join(block if isinstance(block, str) else str(block.get("text", "")) for block in message.content)


def _format_transcript(chat_history: list[BaseMessage]) -> str:
    """Write the messages out with who or what each one came from."""
    lines: list[str] = []
    speaker = ""
    for message in chat_history:
        if isinstance(message, HumanMessage):
            speaker = "Person"
        elif isinstance(message, AIMessage) and speaker not in {"", "Plant"}:
            speaker = "Plant"
        else:  # a model also words the combined sensor events, so an event can be an AIMessage too
            speaker = "Surroundings"
        lines.append(f"{speaker}: {_content_text(message)}")
    return "\n".join(lines)


def _severity(pad: PadValues) -> float:
    """Return how far a feeling is from neutral."""
    return abs(pad["pleasure"]) + abs(pad["arousal"]) + abs(pad["dominance"])


def feeling_of_exchange(emodel: EmotionalResponseProtocol, earlier: list[EmotionalEvent]) -> ExchangeFeeling:
    """Return how the exchange that just ended felt.

    Args:
        emodel: Emotional model after the exchange
        earlier: Copy of its events from before the exchange
    """
    mood = emodel.get_pad().copy()
    felt = [event.pad_values for event in emodel.get_events() if not any(event is old for old in earlier)]
    return ExchangeFeeling(
        mood=mood,
        strongest=max(felt, key=_severity, default=mood).copy(),
        weighs=emodel.get_most_severe_episode_description(),
    )


def _feeling_during(chat_history: list[BaseMessage], emodel: EmotionalResponseProtocol) -> ExchangeFeeling:
    """Join the feelings kept with the messages; the present state when none were kept."""
    feelings: list[ExchangeFeeling] = [
        message.additional_kwargs["feeling"] for message in chat_history if "feeling" in message.additional_kwargs
    ]
    if not feelings:
        return ExchangeFeeling(
            mood=emodel.get_pad().copy(),
            strongest=emodel.get_highest_severity_event_pad().copy(),
            weighs=emodel.get_most_severe_episode_description(),
        )
    return ExchangeFeeling(
        mood=feelings[-1]["mood"],
        strongest=max((feeling["strongest"] for feeling in feelings), key=_severity),
        weighs=next((feeling["weighs"] for feeling in reversed(feelings) if feeling["weighs"]), None),
    )


def _describe_mood(feeling: ExchangeFeeling) -> str:
    """Describe the mood at the end of the experiences and what weighed most on it."""
    lines = [
        f"Mood right now: {pad_to_text(feeling['mood'])}",
        f"Strongest feeling lately: {pad_to_text(feeling['strongest'])}",
    ]
    if feeling["weighs"]:
        lines.append(f"What weighs most: {feeling['weighs']}")
    return "\n".join(lines)


def _parse_summary(reply: str) -> tuple[str, str]:
    """Take the two parts out of a model reply, as JSON, as labelled lines, or as plain text."""
    start = reply.find("{")
    if start >= 0:
        try:
            parsed, _ = json.JSONDecoder().raw_decode(reply[start:])
        except json.JSONDecodeError:
            logger.warning("Summary reply was not valid JSON")
        else:
            parts = [parsed.get(key) for key in ("summary", "felt")]
            summary, felt = (part.strip() if isinstance(part, str) else "" for part in parts)
            return summary, felt
    if labelled := LABELLED_SUMMARY.search(reply):
        return labelled["summary"].strip(), labelled["felt"].strip()
    # Text that starts as JSON but cannot be read is not a summary
    return ("" if start >= 0 else reply.strip()), ""


def summarize_chat_history(
    chat_history: list[BaseMessage],
    llm: ChatOpenAI,
    emodel: EmotionalResponseProtocol | None,
) -> ChatSummary:
    """Turn messages into a memory: what happened, stated neutrally, and how it felt.

    Args:
        chat_history: The messages to summarise
        llm: Model that writes the summary, called once
        emodel: Emotional model, whose state counts when the messages carry no feelings; without it `felt` is None

    Returns:
        ChatSummary: Always usable, also when the model reply is not
    """
    transcript = _format_transcript(chat_history)
    prompt = """You turn a plant's recent experiences into a memory.

"summary": one to four sentences, first person, past tense. Only what happened: what I sensed, what a person
said or asked, what I said or did. Keep what I sensed apart from what a person said. Plain and neutral: no
feelings, no judgement, no comfort, and nothing that is not in the experiences.
"""
    answer_format = '{"summary": "..."}'
    feeling = _feeling_during(chat_history, emodel) if emodel else None
    if feeling:
        mood = _describe_mood(feeling)
        prompt += f"""
"felt": one to three sentences, first person. How it felt to me, in my own words, and why, given this state:
{mood}
Let that state decide the tone and the strength. If it is unpleasant, say so plainly: no silver lining, no
reassurance, no gratitude that was not there. If it is pleasant or flat, say that. Do not use numbers.
"""
        answer_format = '{"summary": "...", "felt": "..."}'
    prompt += f"""
Experiences:
{transcript}

Answer with JSON only: {answer_format}"""

    summary, felt = _parse_summary(_content_text(llm.invoke([HumanMessage(content=prompt)])))
    if not summary:
        logger.warning("No usable summary in the model reply, keeping the start of the transcript")
        summary = transcript[:MAX_FALLBACK_LENGTH]
    if not feeling:
        return ChatSummary(summary=summary, felt=None)
    return ChatSummary(summary=summary, felt=felt or f"I felt {pad_to_text(feeling['mood']).lower()}.")


def _mean_conditions(messages: list[BaseMessage]) -> dict[str, float] | None:
    """Average the readings that were kept with the messages, or None when there are none."""
    values: dict[str, list[float]] = {}
    for message in messages:
        for name, value in message.additional_kwargs.get("conditions", {}).items():
            values.setdefault(name, []).append(value)
    return {name: sum(readings) / len(readings) for name, readings in values.items()} or None


def manage_chat_history(
    monitoring_system: "PlantMonitoringSystem",
) -> UpdatedChatHistory:
    """Move the oldest exchanges out of a full chat history and into long-term memory.

    Only the exchanges that leave the history are summarised, so each one is summarised once.

    Args:
        monitoring_system: Holds the history, its limits, the agent and its memory

    Returns:
        UpdatedChatHistory: The history that is kept and the latest summary
    """
    chat_history = monitoring_system.chat_history
    summarized_history = monitoring_system.summarized_history
    chroma_manager = monitoring_system.chroma_manager
    if len(chat_history) < monitoring_system.max_history:
        return chat_history, summarized_history

    leaving = max(0, len(chat_history) - monitoring_system.max_keep)
    leaving = min(len(chat_history), leaving + leaving % 2)  # an event and its reply leave together
    if not leaving:
        return chat_history, summarized_history
    monitoring_system.logger.debug("Chat history is full, moving out %d messages", leaving)
    kept = chat_history[leaving:]
    if not chroma_manager:  # nothing would read the summary
        return kept, summarized_history

    profile = monitoring_system.agent.profile
    emodel = profile.emotional_model
    memory = summarize_chat_history(chat_history=chat_history[:leaving], llm=profile.llm, emodel=emodel)
    neutral = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
    chroma_manager.add_interaction(
        emotionality=_feeling_during(chat_history[:leaving], emodel)["strongest"] if emodel else neutral,
        summary=memory["summary"],
        felt=memory["felt"],
        conditions=_mean_conditions(chat_history[:leaving]),
    )
    content = f"{memory['summary']}\n\nHow it felt: {memory['felt']}" if memory["felt"] else memory["summary"]
    return kept, SystemMessage(content=content)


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


def determine_output_dir() -> Path:
    """Determine the appropriate output directory based on environment.

    Returns:
        Path: The path to use for output files
    """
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


def save_data_to_file(
    data: dict[str, Any],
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
