"""File that returns the tools that the agent can use"""

import json
import logging
from collections.abc import Sequence

from langchain.agents import tool
from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from src.database import (
    ChromaManager,
    Database,
    get_average_sensor_reading,
    get_individual_sensor_reading,
)
from src.errors import InitializationError
from src.helpers import (
    format_interactions,
    get_access_token,
    get_formatted_time,
    get_plant_details,
    search_plants,
)
from src.used_types import AgentProfile, EmotionalResponseProtocol, SensorData
from src.utils.logging_config import get_component_logger


class ToolManager:
    """Tool manager class to manage tool dependencies"""

    def __init__(self, profile: AgentProfile) -> None:
        """
        Initialize the tool manager with capabilities or an agent profile.

        Args:
            capabilities_or_profile: Either an AgentCapabilities dict or an AgentProfile object
        """
        self.profile: AgentProfile = profile
        self.llm: ChatOpenAI
        self.database: Database
        self.chroma_manager: ChromaManager | None = None
        self.emotional_model: EmotionalResponseProtocol | None = None
        self._tools: list[BaseTool] = []
        self._initialize_api_keys()
        self.logger = get_component_logger("agent", "tools", level=logging.INFO)

    def _initialize_api_keys(self) -> None:
        """Initialize API keys from config files"""
        with open("./.secrets/plant_keys.json", "r", encoding="utf-8") as f:
            template = json.load(f)
            self.api_key = template["API_KEY"]
            self.api_secret = template["API_SECRET"]

    def initialize(
        self,
        llm_instance: ChatOpenAI,
        database: Database,
        emotion_model: EmotionalResponseProtocol | None,
        chroma: ChromaManager | None,
    ) -> None:
        """Initialize tool dependencies if not already initialized

        Args:
            llm_instance (ChatOpenAI): LLM instance
            database (Database): Database Instance
            emotion_model (EmotionalResponseProtocol | None): Emotional response model
            chroma (ChromaManager | None): Chroma manager for memory management
        """

        # Only update emotional model and LLM if provided
        if emotion_model is not None:
            self.emotional_model = emotion_model
        if self.profile.memory_enabled:
            self.chroma_manager = chroma
        if self.profile.emodel:
            self.emotional_model = emotion_model
        self.llm = llm_instance
        self.database = database
        self.logger.info("Tool manager initialized with new dependencies")

    def _create_tools(self) -> list[BaseTool]:
        """Create tool instances bound to this manager instance"""
        tools_list: list[BaseTool] = []

        @tool("sensor_information_get")
        def get_sensor_data(plant_id: int) -> SensorData:
            """Get the latest sensor readings for a specific plant.

            Use this to retrieve current environmental conditions for a plant,
            including light level, humidity, temperature, and soil moisture.

            Args:
                plant_id (int): The ID number of the plant to check.

            Returns:
                A dictionary containing the sensor readings with units.
                Keys include: 'light' (lux), 'humidity' (%), 'temperature' (°C), 'soil_moisture' (%).
            """
            if not self.database:
                raise InitializationError("Database", "Database not initialized")

            sensor_types = ["light", "humidity", "temperature"]
            sensor_data = {}

            for sensor_type in sensor_types:
                value = get_individual_sensor_reading(self.database, sensor_type=sensor_type, plant_id=plant_id)
                if value is not None:
                    if sensor_type == "temperature":
                        unit = "°C"
                    elif sensor_type == "light":
                        unit = "lux"
                    else:
                        unit = "%"
                    sensor_data[sensor_type] = f"{value} {unit}"
                else:
                    sensor_data[sensor_type] = "No data available"
            soil_moisture_average = get_average_sensor_reading(db=self.database, sensor_type="soil_moisture", plant_id=plant_id)
            if soil_moisture_average is not None:
                sensor_data["soil_moisture"] = f"{soil_moisture_average}%"
            return sensor_data

        tools_list.append(get_sensor_data)

        @tool("get_time_now")
        def get_time_tool() -> str:
            """Get the current system time.

            Use this when you need to know the current time, for example when discussing
            time-based plant care or when mentioning how long it's been since an event.

            Returns:
                str: Current time in HH:MM:SS format.
            """
            return get_formatted_time()

        tools_list.append(get_time_tool)

        @tool("get_plant_information")
        def get_plant_information(plant_name: str) -> str | dict:
            """Get detailed care information about a plant species.

            Use this tool to retrieve plant care instructions, growing conditions,
            and other botanical information when given a plant name.

            Args:
                plant_name (str): The name of the plant to look up (common or Latin name).

            Returns:
                Information about the plant including care instructions, optimal growing
                conditions, and other relevant details. Returns an error message if
                the plant could not be found.
            """
            # Using closure variable 'self' from outer scope
            search_result = None
            token = None

            if not self.llm:
                raise InitializationError("ChatOpenAI", "LLM not initialized")
            try:
                token = get_access_token(self.api_key, self.api_secret)
                search_result = search_plants(token, plant_name)
            except (KeyError, ValueError) as e:
                self.logger.error("Error in get_plant_information: %s", e)
            if search_result:
                if not isinstance(search_result, dict) or "results" not in search_result or not search_result["results"]:
                    return "No plants found for the given name."

                pid_list = [result["pid"].lower() for result in search_result["results"]]

                tool_template = PromptTemplate.from_template(
                    "Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and return just the latin name and nothing else from the following list: {pid_list}"
                )
                plant_id_str = tool_template.format(plant_name=plant_name, pid_list=", ".join(pid_list))

                selected_plant_id = self.llm.invoke([AIMessage(content=plant_id_str)])
                plant_latin = str(selected_plant_id.content).lower()

                if plant_latin in pid_list and token:
                    plant_details = get_plant_details(token, plant_latin)
                    return plant_details if plant_details else f"No details found for plant ID '{plant_latin}'."

                return "No plant found with that name"
            return "No plants found for the given name."

        tools_list.append(get_plant_information)

        if self.profile.memory_enabled:

            @tool("check_what_happened_recently")
            def get_recent_interactions(n: int = 5) -> str:
                """Retrieve recent conversation history and events.

                Use this tool to recall recent interactions or events when you need
                to reference what was previously discussed or what happened.

                Args:
                    n (int, optional): Number of recent interactions to retrieve. Defaults to 5.

                Returns:
                    str: Formatted list of recent interactions in chronological order.
                """
                if not self.chroma_manager:
                    raise InitializationError("Chroma", "ChromaManager not initialized")
                interactions = self.chroma_manager.get_recent_interactions(n)
                return format_interactions(interactions)

            tools_list.append(get_recent_interactions)

            @tool("lookup_interaction")
            def remember(query: str, n: int = 5) -> str:
                """Search memory for specific information based on a text query.

                Use this when trying to recall specific conversations, topics, or events
                that may have happened in the past. This is more targeted than checking
                recent interactions.

                Args:
                    query (str): The text to search for in memory.
                    n (int, optional): Maximum number of matching interactions to return. Defaults to 5.

                Returns:
                    str: Formatted list of interactions matching the query.
                """
                if not self.chroma_manager:
                    raise InitializationError("Chroma", "ChromaManager not initialized")
                interactions = self.chroma_manager.search_by_text(query, n)
                return format_interactions(interactions)

            tools_list.append(remember)

            @tool("remember_by_emotionality")
            def search_by_emotionality(n: int = 5) -> str:
                """Find memories that match your current emotional state.

                Use this tool to recall past interactions that had a similar emotional
                context to your current state. This can help maintain emotional continuity
                in conversations.

                Args:
                    n (int, optional): Maximum number of emotionally similar interactions to return. Defaults to 5.

                Returns:
                    str: Formatted list of interactions with similar emotional context.
                """
                if not self.emotional_model or not self.chroma_manager:
                    raise InitializationError("Dependencies", "Required models not initialized")
                emotionality_dict = self.emotional_model.get_pad()
                interactions = self.chroma_manager.search_by_emotionality(emotionality_dict, n)
                return format_interactions(interactions)

            tools_list.append(search_by_emotionality)

        if self.profile.emodel:

            @tool("check_how_you_feel")
            def check_how_you_feel() -> str:
                """Assess your current emotional state.

                Use this tool to understand and express your current emotional state
                when responding to the user. This helps in creating emotionally
                appropriate and consistent responses.

                Returns:
                    str: Description of your current emotional state including key
                    dimensions like pleasantness, arousal, and dominance.
                """
                if not self.emotional_model:
                    raise InitializationError("EmotionalModel", "Emotional model not initialized")
                emotionality_info = self.emotional_model.get_focused_emotional_state()
                return str(emotionality_info)

            tools_list.append(check_how_you_feel)

        # Convert the list of functions into actual BaseTool objects
        from langchain.tools.base import Tool

        final_tools: list[BaseTool] = []
        for t in tools_list:
            if isinstance(t, BaseTool):
                final_tools.append(t)
            elif hasattr(t, "get_tool") and callable(t.get_tool):
                final_tools.append(t.get_tool())
            elif isinstance(t, Tool):
                final_tools.append(t)

        self._tools = final_tools
        return self._tools

    def get_tools(self) -> Sequence[BaseTool]:
        """Get tools appropriate for the agent's capabilities."""
        if not self._tools:
            self._tools = self._create_tools()
        return self._tools
