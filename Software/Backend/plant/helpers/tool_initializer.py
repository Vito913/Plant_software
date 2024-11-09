"""Used to initialize tools for the agent."""

from langchain_openai import ChatOpenAI

from agent.agent_tools import ToolManager
from database.chroma_manager import ChromaManager
from database.database import Database
from agent.emotional_model import EmotionalResponse


def initialize_tools(
    chroma: ChromaManager | None,
    emotion_model: EmotionalResponse | None,
    llm_instance: ChatOpenAI | None,
    database: Database | None,
):
    """used to initialize tools for injection into tools later"""
    tool_manager = ToolManager()
    tool_manager.initialize(chroma, emotion_model, llm_instance, database)
