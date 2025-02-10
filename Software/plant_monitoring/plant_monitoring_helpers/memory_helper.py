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
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI

from database import ChromaManager

from helpers import get_formatted_time
from used_types import AgentCapabilities

if TYPE_CHECKING:
    from emotionality import EmotionalResponse


logger = logging.getLogger(__name__)



UpdatedChatHistory = tuple[list[BaseMessage], SystemMessage]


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
    4. Maximum 4 sentences in the summary. Talk in the first person.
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



def manage_chat_history(

    chat_history: list[BaseMessage],
    agent_capabilities: AgentCapabilities,
    llm: ChatOpenAI,
    summarized_history: SystemMessage,
    max_history: int = 15,
    keep_history: int = 5,
    chroma_manager: ChromaManager | None = None,
    emodel: "EmotionalResponse | None" = None,
    
) -> UpdatedChatHistory:
    """Manages chat history based on agent capabilities with type safety."""

    if len(chat_history) >= max_history:
        logger.debug("Chat history length exceeded max_history. Trimming...")
        if agent_capabilities.memory_enabled:
            if not chroma_manager:
                raise ValueError("Chroma manager required for memory management")
            if not emodel:
                raise ValueError("Emotional model required for memory management")
            new_summary: str = summarize_chat_history(chat_history=chat_history, llm=llm)
            chroma_manager.add_interaction(
                time=get_formatted_time(),
                emotionality=emodel.get_highest_severity_pad_event(),
                summary=new_summary,
            )
            chat_history = chat_history[-keep_history:]
            summarized_history = SystemMessage(content=new_summary)
        else:
            # Simple history truncation for basic agents
            chat_history = chat_history[-keep_history:]
    return chat_history, summarized_history



