"""Custom error classes for various components of the application."""

from typing import Any


class InitializationError(Exception):
    """Custom exception for initialization errors."""

    def __init__(self, component: str, message: str) -> None:
        self.component = component
        self.message = message
        super().__init__(f"InitializationError in {self.component}: {self.message}")


class DatabaseError(Exception):
    """Custom exception for database errors."""

    def __init__(self, message: str, error_code: str | None = None, query: str | None = None) -> None:
        self.message = message
        self.error_code = error_code
        self.query = query
        error_details = f"Error code: {self.error_code}" if self.error_code else ""
        query_details = f"Query: {self.query}" if self.query else ""
        super().__init__(f"DatabaseError: {self.message}\n{error_details}\n{query_details}")


class MQTTError(Exception):
    """Custom exception for MQTT errors."""

    def __init__(self, message: str, topic: str | None = None) -> None:
        self.message = message
        self.topic = topic
        topic_info = f"Topic: {self.topic}" if self.topic is not None else ""
        super().__init__(f"MQTTError: {self.message}\n{topic_info}")


class ChromaError(Exception):
    """Custom exception for Chroma errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        self.message = message
        self.details = details
        details_info = f"Details: {self.details}" if self.details else ""
        super().__init__(f"ChromaError: {self.message}\n{details_info}")
