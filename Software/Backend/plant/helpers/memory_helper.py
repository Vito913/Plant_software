"""This module provides helper functions for managing chat memory and interacting with a database.
Functions:
    summarize_chat(chat_history: list[BaseMessage], llm: ChatOpenAI) -> BaseMessage:
    summarize_chat_history(chat_history: list[BaseMessage], llm: ChatOpenAI) -> str:
        Summarize the chat history to a shorter form for memory, 
        focusing on key events, emotions, and actions.
    manage_memory(
        max_keep: int = 4
        Manage the agent's memory by combining recent interactions and summarized history.
    add_message_to_db(
        summary: bool = False"""

import logging
from typing import TYPE_CHECKING

from langchain.prompts import PromptTemplate
from langchain.schema.messages import SystemMessage
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from database.chroma_manager import ChromaManager

from .time_helpers import get_time
from agent.types import AgentCapabilities, AgentConfig

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from agent.emotional_model import EmotionalResponse


def summarize_chat(chat_history: list[BaseMessage], llm: ChatOpenAI) -> BaseMessage:
    """
    Summarize the chat history to shorter form for memory
    """
    chat_history_str = "\n".join(
        f"{type(message).__name__}: {message.content}" for message in chat_history
    )

    tool_prompt = PromptTemplate.from_template(
        f"Given the chat history, summarize the conversation in a few sentences. this is the chat history: {chat_history_str}"
    )
    tool_string = tool_prompt.format(chat_history_str=chat_history_str)
    tool_message = SystemMessage(content=tool_string)
    return llm.invoke([tool_message])


def summarize_chat_history(chat_history: list[BaseMessage], llm: ChatOpenAI) -> str:
    """
    Summarize the chat history to a shorter form for memory.
    """
    chat_str = "\n".join(
        [f"{msg.__class__.__name__}: {msg.content}" for msg in chat_history]
    )
    prompt = f"""
    Reflect on the following chat history and summarize it in a few concise sentences. Use the first person to describe key events, emotions, and actions that occurred during the conversation, as if you're recounting your own participation. Focus on:
    1. Major events or turning points in the conversation.
    2. Notable emotions that were expressed in the exchange.
    3. Actions taken or decisions made by me (the model) during the conversation.
    Make sure to describe it as if you, the model, are narrating your involvement in the conversation.
    4. Maximum 4 sentences
    Chat History:
    {chat_str}

    Summary (in first-person): 
    """

    summary = llm.invoke([prompt])
    if isinstance(summary.content, str):
        return summary.content
    else:
        logger.error("Expected string but got %s", type(summary.content))
        raise ValueError(f"Expected string but got {type(summary.content)}")


def manage_memory(
    chat_history: list[BaseMessage],
    chroma_manager: ChromaManager,
    summarized_history: BaseMessage,
    emodel: "EmotionalResponse",
    llm: ChatOpenAI,
    max_recent: int = 8,
    max_keep: int = 4,
) -> tuple[list[BaseMessage], BaseMessage]:
    """Manage the agent's memory by combining recent interactions and summarized history."""

    logger.info("Managing memory - Current chat history length: %s", len(chat_history))

    # Force summarization if chat history exceeds max_recent
    if len(chat_history) >= max_recent:
        logger.info(
            "Chat history length (%s) exceeded max_recent (%s). Summarizing...",
            len(chat_history),
            max_recent,
        )
        new_summary = summarize_chat_history(chat_history, llm)
        summarized_history = SystemMessage(
            content=f"What happened recently: {new_summary}"
        )

        chroma_manager.add_interaction(
            time=get_time().strftime("%Y-%m-%d, %H:%M:%S"),
            emotionality=emodel.get_highest_severity_pad(),
            summary=new_summary,
        )
        # Keep only the most recent messages
        chat_history = chat_history[-max_keep:]  # can be changed for more context
        logger.info("Memory summarized and chat history trimmed")

    return chat_history, summarized_history


def manage_chat_history(

    chat_history: list[BaseMessage],
    capabilities: AgentCapabilities,
    llm: ChatOpenAI,
    summarized_history: BaseMessage | None = None,
    max_history: int = 15,
    chroma_manager: ChromaManager | None = None,
    emodel: "EmotionalResponse | None" = None,

    
) -> tuple[list[BaseMessage], BaseMessage | None]:
    """Manages chat history based on agent capabilities with type safety."""

    if capabilities.memory_enabled and summarized_history:
        if not chroma_manager:
            raise ValueError("Chroma manager required for memory management")
        if not emodel:
            raise ValueError("Emotional model required for memory management")

        try:
            chat_history, new_summary = manage_memory(
                chat_history=chat_history,
                chroma_manager=chroma_manager,
                summarized_history=summarized_history,
                emodel=emodel,
                llm=llm,
                max_recent=max_history,
            )
            if new_summary is not summarized_history:
                summarized_history = new_summary

        except (ValueError, RuntimeError) as e:
            logger.error("Memory management error: %s", e)
            # Fallback to simple history management
            if len(chat_history) > max_history:
                chat_history = chat_history[-max_history:]
    else:
        # Simple history truncation for basic agents
        if len(chat_history) > max_history:
            chat_history = chat_history[-max_history:]
    return chat_history, summarized_history
