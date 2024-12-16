from datetime import datetime
import logging
import json
from typing import Any, Callable

from langchain.agents import tool

from chroma_manager import ChromaManager

from emodel import EmotionalModel

class ToolManager:
    def __init__(self, chroma:ChromaManager, emotional_model:EmotionalModel) -> None:
        self.chroma_manager:ChromaManager = chroma
        self.emotional_model = emotional_model
        self.logger = logging.getLogger(__name__)
        self._tools:list[Callable] = []

    def _create_tools(self) -> list[Callable]:
        """Create tool instances bound to this manager instance"""

        @tool("remember_by_feels")
        def search_by_emotionality(n: int = 2) -> list[dict[str, str]]:
            """Search memory with current emotionality uses current emotional state for search
            Args:
                n (int): Number of interactions to search for"""
            if not self.emotional_model or not self.chroma_manager:
                raise ValueError("Required models not initialized")
            emotionality = self.emotional_model.get_pad()
            interactions = self.chroma_manager.search_by_emotionality(emotionality, n)
            return interactions

        @tool("remember_similar_text")
        def search_similar_text(text: str, n: int = 2) -> list[dict[str, str]]:
            """Recall similar thing to the input text doesn't take into account emotionality
            Args:
                text (str): Text to search for
                n (int): Number of interactions to search for"""
            interactions = self.chroma_manager.search_by_text(text, n)
            return interactions

        @tool("similar_interaction")
        def search_memory(text: str, n: int = 2) -> list[dict[str, str]]:
            """Search memory for similar interactions
            Args:
                text (str): Text to search for
                n (int): Number of interactions to search for"""
            interactions = self.chroma_manager.search_by_text_and_emotion(query_text=text,emotionality=self.emotional_model.get_pad(),n=n)
            return interactions

        @tool("what_happened_recently")
        def search_recently(n: int = 3) -> list[dict[str, str]]:
            """Search recent interactions
            Args: 
                n (int): Number of recent interactions to search for"""
            interactions = self.chroma_manager.get_recent_interactions(n)
            return interactions

        @tool("get_emotionality")
        def get_emotionality() -> dict[str, Any]:
            """Get introspective about current feeling"""
            emotional_state = self.emotional_model.get_focused_emotional_state()
            return emotional_state

        @tool("get_emotional_state")
        def get_emotional_state(self) -> str:
            """Get the current emotional state of the plant"""
            current_pad = self.emotional_model.current_pad
            return json.dumps(current_pad.return_dict())

        @tool("check_time_difference")
        def check_time_difference(time1: str, time2: str) -> str:
            """Calculate time difference between two ISO (YYYY-MM-DDTHH:MM:SS) format timestamps
            Args:
                time1 (str): First timestamp in ISO format
                time2 (str): Second timestamp in ISO format
            Returns:
                str: Time difference as a readable string"""
            try:
                t1 = datetime.fromisoformat(time1)
                t2 = datetime.fromisoformat(time2)
                diff = t2 - t1
                return f"Time difference: {diff}"
            except ValueError:
                return "Error: Please provide timestamps in ISO format (YYYY-MM-DDTHH:MM:SS)"
            
        @tool("current_time")
        def get_current_time() -> str:
            """Returns current time in ISO format"""
            return datetime.now().isoformat()
        
        return [
            search_by_emotionality,
            get_emotionality,
            get_current_time,
            search_recently,
            check_time_difference,
            search_similar_text,
            search_memory,
            get_emotional_state,
        ]
        
    def get_tools(self) -> list[Callable]:
        """Get all available tools"""
        if not self._tools:
            self._tools = self._create_tools()
        return self._tools        
