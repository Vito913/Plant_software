"""Custom exceptions for agent-related errors."""

from typing import Any


class AgentError(Exception):
    """Base exception class for agent-related errors."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Agent Error: {message}")


class AgentConfigError(AgentError):
    """Exception raised for agent configuration errors."""

    def __init__(self, component: str, message: str) -> None:
        self.component = component
        super().__init__(f"Configuration error in {component}: {message}")


class AgentRuntimeError(AgentError):
    """Exception raised for agent runtime errors."""

    def __init__(
        self, operation: str, message: str, context: dict[str, Any] | None = None
    ) -> None:
        self.operation = operation
        self.context = context or {}
        error_msg = f"Runtime error during {operation}: {message}"
        if context:
            error_msg += f"\nContext: {context}"
        super().__init__(error_msg)
