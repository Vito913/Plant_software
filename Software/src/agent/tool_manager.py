"""File that returns the tools that the agent can use."""

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from langchain.agents import tool
from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage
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
from src.utils import log_tool_usage
from src.utils.logging_config import get_component_logger


class ToolManager:
    """Tool manager class to manage tool dependencies."""

    def __init__(self, profile: AgentProfile) -> None:
        """Initialize the tool manager with capabilities or an agent profile.

        Args:
            profile: Agent profile containing configuration and capabilities
        """
        self.llm: ChatOpenAI
        self.database: Database
        self.profile: AgentProfile = profile
        self.chroma_manager: ChromaManager | None = None
        self.emotional_model: EmotionalResponseProtocol | None = None
        self.logger = get_component_logger("agent", "tools", level=logging.INFO)

        self._tools: list = []
        self.logger.info("Initializing tool manager")

        try:
            self._initialize_api_keys()
            self.logger.debug("API keys initialized successfully")
        except Exception:
            self.logger.exception("Failed to initialize API keys")

    def _initialize_api_keys(self) -> None:
        """Initialize API keys from config files."""
        try:
            with Path.open(Path("./.secrets/plant_keys.json"), encoding="utf-8") as f:
                template = json.load(f)
                self.api_key = template["API_KEY"]
                self.api_secret = template["API_SECRET"]
            self.logger.debug("Loaded API keys from plant_keys.json")
        except FileNotFoundError:
            self.logger.exception("Plant API keys file not found: ./.secrets/plant_keys.json")
            raise
        except KeyError:
            self.logger.exception("Missing key in plant_keys.json")
            raise

    def initialize(
        self,
        llm_instance: ChatOpenAI,
        database: Database,
        emotion_model: EmotionalResponseProtocol | None,
        chroma: ChromaManager | None,
    ) -> None:
        """Initialize tool dependencies if not already initialized.

        Args:
            llm_instance: LLM instance
            database: Database Instance
            emotion_model: Emotional response model
            chroma: Chroma manager for memory management
        """
        self.logger.info("Initializing tool dependencies")

        if emotion_model is not None:
            self.emotional_model = emotion_model
            self.logger.debug("Updated emotional model")

        if self.profile.memory_enabled:
            self.chroma_manager = chroma
            collection_name = getattr(chroma, "collection_name", "unknown") if chroma else "none"
            self.logger.debug("Memory enabled with chroma collection: %s", collection_name)

        self.llm = llm_instance
        self.database = database
        self.logger.info("Tool manager dependencies initialized successfully")

    def _create_tools(self) -> None:
        """Create tool instances bound to this manager instance."""
        self.logger.info("Creating tools based on agent profile")

        @log_tool_usage
        @tool(name_or_callable="get_sensor_data", parse_docstring=True)
        def get_sensor_data() -> SensorData:
            """Get the latest sensor readings.

            Use this to retrieve current environmental conditions for yourself.

            Returns:
                A dictionary containing the sensor readings with units.
                Keys include: 'light' (lux), 'humidity' (%), 'temperature' (°C), 'soil_moisture' (%).
            """
            if not self.database:
                self.logger.error("Database not initialized for sensor data tool")
                msg = "Database"
                raise InitializationError(msg, "Database not initialized")

            sensor_types = ["light", "humidity", "temperature"]
            sensor_data = {}

            for sensor_type in sensor_types:
                value = get_individual_sensor_reading(self.database, sensor_type=sensor_type, plant_id=self.profile.plant_id)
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

            soil_moisture_average = get_average_sensor_reading(
                db=self.database,
                sensor_type="soil_moisture",
                plant_id=self.profile.plant_id,
            )
            if soil_moisture_average is not None:
                sensor_data["soil_moisture"] = f"{soil_moisture_average}%"

            self.logger.debug("Sensor data retrieved")
            return sensor_data

        self._tools.append(get_sensor_data)
        self.logger.debug("Added get_sensor_data tool")

        @log_tool_usage
        @tool(name_or_callable="get_time_now", parse_docstring=True)
        def get_time_now() -> str:
            """Get the current system time.

            Use this as a watch on your wrist to know the current time.

            Returns:
                Current time in HH:MM:SS format.
            """
            time_str = get_formatted_time()
            self.logger.debug("Current time retrieved: %s", time_str)
            return time_str

        self._tools.append(get_time_now)
        self.logger.debug("Added get_time_now tool")

        @log_tool_usage
        @tool(name_or_callable="get_plant_information", parse_docstring=True)
        def get_plant_information(plant_name: str) -> str | dict[str, str]:
            """Get detailed care information about a plant species.

            Use this tool to retrieve plant care instructions, growing conditions,
            and other botanical information when given a plant name.

            Args:
                plant_name: The name of the plant to look up (common or Latin name).

            Returns:
                Information about the plant including care instructions, optimal growing
                conditions, and other relevant details. Returns an error message if
                the plant could not be found.
            """
            search_result = None
            token = None

            if not self.llm:
                self.logger.error("LLM not initialized for get_plant_information tool")
                msg = "ChatOpenAI"
                raise InitializationError(msg, "LLM not initialized")
            try:
                self.logger.debug("Getting access token for plant search: %s", plant_name)
                token = get_access_token(self.api_key, self.api_secret)

                self.logger.debug("Searching for plant: %s", plant_name)
                search_result = search_plants(token, plant_name)

            except (KeyError, ValueError):
                self.logger.exception("Error in get_plant_information")

            if search_result:
                if not isinstance(search_result, dict) or "results" not in search_result or not search_result["results"]:
                    self.logger.info("No plants found for name: %s", plant_name)
                    return "No plants found for the given name."

                pid_list = [result["pid"].lower() for result in search_result["results"]]
                self.logger.debug(
                    "Found %s plant matches",
                    len(pid_list),
                )

                tool_template = PromptTemplate.from_template(
                    """Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and
                    return just the latin name and nothing else from the following list: {pid_list}""",
                )
                plant_id_str = tool_template.format(plant_name=plant_name, pid_list=", ".join(pid_list))

                self.logger.debug("Asking LLM to select most relevant plant ID")
                selected_plant_id = self.llm.invoke([AIMessage(content=plant_id_str)])
                plant_latin = str(selected_plant_id.content).lower()
                self.logger.debug("LLM selected plant ID: %s", plant_latin)

                if plant_latin in pid_list and token:
                    self.logger.debug("Getting details for plant ID: %s", plant_latin)
                    plant_details = get_plant_details(token, plant_latin)

                    if plant_details:
                        self.logger.info("Retrieved plant details for %s", plant_latin)
                        return plant_details
                    self.logger.warning("No details found for plant ID: %s", plant_latin)
                    return f"No details found for plant ID '{plant_latin}'."

                self.logger.warning("Plant ID not found in results: %s", plant_latin)
                return "No plant found with that name"

            self.logger.warning("No search results for plant: %s", plant_name)
            return "No plants found for the given name."

        self._tools.append(get_plant_information)
        self.logger.debug("Added get_plant_information tool")

        if self.profile.memory_enabled:
            self.logger.info("Adding memory-related tools")

            @log_tool_usage
            @tool(name_or_callable="check_what_happened_recently", parse_docstring=True)
            def get_recent_interactions(n: int = 5) -> str:
                """Retrieve recent conversation history and events.

                Use this tool to recall recent interactions or events when you need
                to reference what was previously discussed or what happened.

                Args:
                    n: Number of recent interactions to retrieve. Defaults to 5.

                Returns:
                    Formatted list of recent interactions in chronological order.
                """
                if not self.chroma_manager:
                    self.logger.error("ChromaManager not initialized for get_recent_interactions tool")
                    msg = "Chroma"
                    raise InitializationError(msg, "ChromaManager not initialized")

                self.logger.debug("Retrieving %s recent interactions", n)
                interactions = self.chroma_manager.get_recent_interactions(n)
                self.logger.debug("Found %s recent interactions", len(interactions))

                return format_interactions(interactions)

            self._tools.append(get_recent_interactions)
            self.logger.debug("Added check_what_happened_recently tool")

            @log_tool_usage
            @tool(name_or_callable="lookup_interaction", parse_docstring=True)
            def remember(query: str, n: int = 5) -> str:
                """Search memory for specific information based on a text query.

                Use this when trying to recall specific conversations, topics, or events
                that may have happened in the past.

                Args:
                    query: The text to search for in memory.
                    n: Maximum number of matching interactions to return. Defaults to 5.

                Returns:
                    Formatted list of interactions matching the query.
                """
                if not self.chroma_manager:
                    self.logger.error("ChromaManager not initialized for remember tool")
                    msg = "Chroma"
                    raise InitializationError(msg, "ChromaManager not initialized")

                self.logger.debug("Searching interactions by text query")
                interactions = self.chroma_manager.search_by_text(query, n)
                self.logger.debug("Found %s matching interactions", len(interactions))

                return format_interactions(interactions)

            self._tools.append(remember)
            self.logger.debug("Added lookup_interaction tool")

            @log_tool_usage
            @tool(name_or_callable="remember_by_emotionality", parse_docstring=True)
            def search_by_emotionality(n: int = 5) -> str:
                """Find memories that match your current emotional state.

                Use this tool to recall past interactions that had a similar emotional
                context to your current state.

                Args:
                    n: Maximum number of emotionally similar interactions to return. Defaults to 5.

                Returns:
                    Formatted list of interactions with similar emotional context.
                """
                if not self.emotional_model or not self.chroma_manager:
                    self.logger.error("Required dependencies not initialized for search_by_emotionality tool")
                    msg = "Dependencies"
                    raise InitializationError(msg, "Required models not initialized")

                self.logger.debug("Getting current PAD values for emotional search")
                emotionality_dict = self.emotional_model.get_pad()

                self.logger.debug("Searching interactions by emotionality")

                interactions = self.chroma_manager.search_by_emotionality(emotionality_dict, n)
                self.logger.debug("Found %s emotionally similar interactions", len(interactions))

                return format_interactions(interactions)

            self._tools.append(search_by_emotionality)
            self.logger.debug("Added remember_by_emotionality tool")

        if self.profile.emodel:
            self.logger.info("Adding emotion-related tools")

            @log_tool_usage
            @tool(name_or_callable="check_how_you_feel", parse_docstring=True)
            def check_how_you_feel() -> str:
                """Assess your current emotional state.

                Use this tool to understand and express your current emotional state
                when responding to the user.

                Returns:
                    Description of your current emotional state including key
                    dimensions like pleasantness, arousal, and dominance.
                """
                if not self.emotional_model:
                    self.logger.error("Emotional model not initialized for check_how_you_feel tool")
                    msg = "EmotionalModel"
                    raise InitializationError(msg, "Emotional model not initialized")

                self.logger.debug("Getting focused emotional state")
                emotionality_info = self.emotional_model.get_focused_emotional_state()

                return str(emotionality_info)

            self._tools.append(check_how_you_feel)

        self.logger.info("Created %s tools for agent", len(self._tools))

    def get_tools(self) -> Sequence[Callable]:
        """Get tools appropriate for the agent's capabilities."""
        if not self._tools:
            self.logger.info("Initializing tools for first use")
            self._create_tools()
        else:
            self.logger.debug("Returning previously created tools")

        self.logger.debug("Returning %s tools", len(self._tools))
        return self._tools
