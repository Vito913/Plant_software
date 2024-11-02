from chroma_manager import ChromaManager
from emotional_model import EmotionalResponse
from langchain_openai import ChatOpenAI
from database import Database
from agent_tools import ToolManager

def initialize_tools(
    chroma: ChromaManager | None,
    emotion_model: EmotionalResponse | None,
    llm_instance: ChatOpenAI | None,
    database: Database | None,
):
    tool_manager = ToolManager()
    tool_manager.initialize(chroma, emotion_model, llm_instance, database)