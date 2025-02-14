from datetime import datetime
from typing import TypedDict


class ChatMessage(TypedDict):
    chat_id: int
    agent_id: int
    message_type: str
    content: str
    timestamp: datetime
    emotionality: float | None


class SensorInfo(TypedDict):
    sensor_id: int
    sensor_type: str
    value: float
    timestamp: datetime


class SensorResults(TypedDict):
    sensor_type: str
    value: float
