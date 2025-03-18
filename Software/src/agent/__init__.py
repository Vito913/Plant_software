"""Plant agent implementation with emotional capabilities.

This module provides the core implementation of plant agents with different
capabilities including emotional modeling, reasoning, and tool usage.
"""

from .agent import PlantAgent
from .tool_manager import ToolManager

__all__ = [
    "PlantAgent",
    "ToolManager",
]
