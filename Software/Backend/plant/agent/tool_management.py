"""Tool management exports"""

from .agent_tools import ToolManager

tool_manager = ToolManager()

def initialize_tools(
    chroma=None,
    emotion_model=None,
    llm_instance=None,
    database=None,
):
    """Initialize tools wrapper."""
    return tool_manager.initialize(
        chroma=chroma,
        emotion_model=emotion_model,
        llm_instance=llm_instance,
        database=database,
    )

def get_tools():
    """Get all tools."""
    return tool_manager.get_all_tools()

def basic_tools():
    """Get basic tools."""
    return tool_manager.get_basic_tools()

__all__ = [
    "tool_manager",
    "initialize_tools",
    "get_tools", 
    "basic_tools"
]
