"""File that returns the tools that the agent can use"""
import datetime
import json
import logging
from typing import Any, Callable

from langchain.agents import tool
from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage
from langchain_openai import ChatOpenAI

from errors.custom_errors import InitializationError
from database.chroma_manager import ChromaManager
from database.database import Database
from agent.emotional_model import EmotionalResponse
from helpers import get_access_token, search_plants, get_plant_details

logger = logging.getLogger(__name__)


class ToolManager:
    """ Tool manager class to manage tool dependencies """
    def __init__(self):
        self.chroma_manager: ChromaManager | None = None
        self.emotional_model: EmotionalResponse | None = None
        self.llm: ChatOpenAI | None = None
        self.database: Database | None = None
        self._initialize_api_keys()
        self.is_initialized = False

    def _initialize_api_keys(self):
        """Initialize API keys from config files"""
        with open("./.secrets/plant_keys.json", "r", encoding="utf-8") as f:
            template = json.load(f)
            self.api_key = template["API_KEY"]
            self.api_secret = template["API_SECRET"]

    def initialize(
        self,
        chroma: ChromaManager | None,
        emotion_model: EmotionalResponse | None,
        llm_instance: ChatOpenAI | None,
        database: Database | None,
    ):
        """Initialize tool dependencies if not already initialized"""
        if self.is_initialized:
            # Only update emotional model and LLM if provided
            if emotion_model is not None:
                self.emotional_model = emotion_model
            if llm_instance is not None:
                self.llm = llm_instance
            return

        self.chroma_manager = chroma
        self.emotional_model = emotion_model
        self.llm = llm_instance
        self.database = database
        self.is_initialized = bool(database and llm_instance)  # Minimum requirements
        logger.info("Tool manager initialized with new dependencies")

    def check_initialization(self):
        """Check if minimum required dependencies are initialized"""
        if not self.is_initialized:
            raise InitializationError(
                "ToolManager",
                "Tool manager not properly initialized. Database and LLM are required.",
            )

    @tool("sensor_information_get")
    def get_sensor_data(self, plant_id: int = 1) -> dict:
        """Get latest sensor data for the plant"""
        if not self.database:
            raise InitializationError("Database", "Database not initialized")

        sensor_types = ["light", "humidity", "temperature", "soil_moisture"]
        sensor_data = {}

        for sensor_type in sensor_types:
            query = """
            SELECT value 
            FROM reading 
            WHERE sensor_id = (
                SELECT sensor_id 
                FROM sensor 
                WHERE sensor_type = %s AND plant_id = %s
            ) 
            ORDER BY reading_id DESC 
            LIMIT 1
            """
            params = (sensor_type, plant_id)
            result = self.database.execute_query(query, params)

            if result and result[0]["value"] is not None:
                value = result[0]["value"]
                sensor_data[sensor_type] = (
                    f"{value} {'%' if sensor_type != 'temperature' else '°C'}"
                )
            else:
                sensor_data[sensor_type] = None

        return sensor_data

    @tool("get_time_now")
    def get_time(self) -> str:
        """Return current time in HH:MM:SS format"""
        return datetime.datetime.now().strftime("%H:%M:%S")

    @tool("get_plant_information")
    def get_plant_information(self, plant_name: str) -> str | dict:
        """Get detailed plant information"""
        if not self.llm:
            raise InitializationError("ChatOpenAI", "LLM not initialized")

        try:
            token = get_access_token(self.api_key, self.api_secret)
            search_result = search_plants(str(token), plant_name)

            if (
                not isinstance(search_result, dict)
                or "results" not in search_result
                or not search_result["results"]
            ):
                return "No plants found for the given name."

            pid_list = [result["pid"].lower() for result in search_result["results"]]

            tool_template = PromptTemplate.from_template(
                "Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and return just the latin name and nothing else from the following list: {pid_list}"
            )
            plant_id_str = tool_template.format(
                plant_name=plant_name, pid_list=", ".join(pid_list)
            )

            selected_plant_id = self.llm.invoke([AIMessage(content=plant_id_str)])
            plant_latin = str(selected_plant_id.content).lower()

            if plant_latin in pid_list and token:
                plant_details = get_plant_details(token, plant_latin)
                return (
                    plant_details
                    if plant_details
                    else f"No details found for plant ID '{plant_latin}'."
                )

            return "No plant found with that name"

        except (KeyError, ValueError, TypeError) as e:
            logger.error("Error in get_plant_information: %s", str(e))
            return f"Error getting plant information: {str(e)}"

    # Memory-related tools
    @tool("check_what_happened_recently")
    def get_recent_interactions(self, n: int = 5) -> str:
        """Get information about recent interactions"""
        if not self.chroma_manager:
            raise InitializationError("Chroma", "ChromaManager not initialized")
        interactions = self.chroma_manager.get_recent_interactions(n)
        return self._format_interactions(interactions)

    @tool("remember_based_on_text")
    def search_memory(self, query: str, n: int = 5) -> str:
        """Search memory by text query"""
        if not self.chroma_manager:
            raise InitializationError("Chroma", "ChromaManager not initialized")
        interactions = self.chroma_manager.search_by_text(query, n)
        return self._format_interactions(interactions)

    @tool("remember_by_emotionality")
    def search_by_emotionality(self, n: int = 5) -> str:
        """Search memory by current emotionality"""
        if not self.emotional_model or not self.chroma_manager:
            raise InitializationError(
                "Dependencies", "Emotional model or ChromaManager not initialized"
            )
        emotionality_dict = self.emotional_model.get_pad()
        interactions = self.chroma_manager.search_by_emotionality(emotionality_dict, n)
        return self._format_interactions(interactions)

    @tool("remember_by_text")
    def search_by_text_only(self, query: str, n: int = 5) -> str:
        """Search memory by text only"""
        if not self.chroma_manager:
            raise InitializationError("Chroma", "ChromaManager not initialized")
        interactions = self.chroma_manager.search_by_text(query, n)
        return self._format_interactions(interactions)

    def _format_interactions(self, interactions: list[dict[str, Any]]) -> str:
        """Format interaction data for output"""
        formatted = []
        for interaction in interactions:
            formatted.append(
                f"Time: {interaction['time']}\n"
                f"Emotionality: Pleasure={interaction['emotionality']['pleasure']:.2f}, "
                f"Arousal={interaction['emotionality']['arousal']:.2f}, "
                f"Dominance={interaction['emotionality']['dominance']:.2f}\n"
                f"Summary: {interaction['summary']}\n"
            )
        return "\n\n".join(formatted)

    def get_all_tools(self) -> list[Callable]:
        """Get all available tools"""
        return [
            self.get_sensor_data,
            self.get_time,
            self.get_recent_interactions,
            self.search_memory,
            self.search_by_emotionality,
            self.search_by_text_only,
            self.get_plant_information,
        ]

    def get_basic_tools(self) -> list[Callable]:
        """Get basic tool set"""
        return [self.get_time, self.get_plant_information, self.get_sensor_data]


# Create global instance
tool_manager = ToolManager()


# Convenience functions that use the global instance
def get_tools() -> list[Callable]:
    """return all tools"""
    return tool_manager.get_all_tools()


def basic_tools() -> list[Callable]:
    """return basic tools"""
    return tool_manager.get_basic_tools()
