"""Error handling module for the agent."""

from .custom_errors import (
    ChromaError,
    DatabaseError,
    InitializationError,
    MQTTError,
    AgentConfigError,
    AgentError,
    AgentRuntimeError,
    ToolError,
)

__all__: list[str] = [
    "AgentConfigError",
    "AgentError",
    "AgentRuntimeError",
    "ChromaError",
    "DatabaseError",
    "InitializationError",
    "MQTTError",
    "ToolError",
]
