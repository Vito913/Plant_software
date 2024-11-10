"""Used to initialize tools for the agent."""

from langchain_openai import ChatOpenAI

from agent.agent_tools import ToolManager
from database.chroma_manager import ChromaManager
from database.database import Database
from agent.emotional_model import EmotionalResponse
from typing import Callable

def initialize_tools(
    chroma: ChromaManager | None,
    emotion_model: EmotionalResponse | None,
    llm_instance: ChatOpenAI | None,
    database: Database | None,
):
    """used to initialize tools for injection into tools later"""
    tool_manager = ToolManager()
    tool_manager.initialize(chroma, emotion_model, llm_instance, database)



# Create global instance
tool_manager = ToolManager()


# Convenience functions that use the global instance
def get_tools() -> list[Callable]:
    """return all tools"""
    return tool_manager.get_all_tools()


def basic_tools() -> list[Callable]:
    """return basic tools"""
    return tool_manager.get_basic_tools()
