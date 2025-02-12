"""Emotional modeling and analysis package."""

from .emotional_model import EmotionalResponse
from used_types.emotion_types import EmotionalResponseProtocol

__all__: list[str] = ["EmotionalResponse", "EmotionalResponseProtocol"]
