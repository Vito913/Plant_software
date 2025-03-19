"""File that returns the tools that the agent can use."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path

from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import ArgsSchema, BaseTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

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


class SensorDataTool(BaseTool):
    """Tool to retrieve sensor data for environmental conditions."""

    name: str = "get_sensor_data"
    description: str = "Use this to retrieve current environmental conditions for yourself."

    def __init__(self, database: Database, plant_id: int, logger: logging.Logger) -> None:
        self._database = database
        self._plant_id = plant_id
        self._logger = logger
        super().__init__()

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> SensorData:
        """Retrieve sensor data from the database."""
        if not self._database:
            self._logger.error("Database not initialized for sensor data tool")
            raise InitializationError(component="database", message="Database not initialized")

        sensor_types = ["light", "humidity", "temperature"]
        sensor_data = {}

        for sensor_type in sensor_types:
            value = get_individual_sensor_reading(self._database, sensor_type=sensor_type, plant_id=self._plant_id)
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
            db=self._database,
            sensor_type="soil_moisture",
            plant_id=self._plant_id,
        )
        if soil_moisture_average is not None:
            sensor_data["soil_moisture"] = f"{soil_moisture_average}%"

        self._logger.debug("Sensor data retrieved")
        return sensor_data

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> SensorData:
        """Run the tool asynchronously."""
        # Default implementation that delegates to sync version
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()


class TimeNowTool(BaseTool):
    """Tool to get the current system time."""

    name: str = "get_time_now"
    description: str = "Get the current system time. Use this as a watch on your wrist to know the current time."

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        super().__init__()

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Get the current formatted time."""
        time_str = get_formatted_time()
        self._logger.debug("Current time retrieved: %s", time_str)
        return time_str

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()


class PlantInfoInput(BaseModel):
    """Input schema for plant information lookup."""

    plant_name: str = Field(..., description="Name of the plant to look up (common or Latin name)")


class PlantInformationTool(BaseTool):
    """Tool to get detailed care information about a plant species."""

    name: str = "get_plant_information"
    description: str = "Get detailed care information about a plant species."
    args_schema: ArgsSchema | None = PlantInfoInput

    def __init__(self, api_key: str, api_secret: str, llm: ChatOpenAI, logger: logging.Logger) -> None:
        self._api_key = api_key
        self._api_secret = api_secret
        self._llm = llm
        self._logger = logger
        super().__init__()

    def _run(self, plant_name: str, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Look up plant information by name."""
        search_result = None
        token = None

        if not self._llm:
            self._logger.error("LLM not initialized for get_plant_information tool")
            raise InitializationError(component="ChatOpenAI", message="LLM not initialized")

        try:
            self._logger.debug("Getting access token for plant search: %s", plant_name)
            token = get_access_token(self._api_key, self._api_secret)

            self._logger.debug("Searching for plant: %s", plant_name)
            search_result = search_plants(token, plant_name)
        except (KeyError, ValueError):
            self._logger.exception("Error in get_plant_information")

        if search_result:
            if not isinstance(search_result, dict) or "results" not in search_result or not search_result["results"]:
                self._logger.info("No plants found for name: %s", plant_name)
                return "No plants found for the given name."

            pid_list = [result["pid"].lower() for result in search_result["results"]]
            self._logger.debug("Found %s plant matches", len(pid_list))

            tool_template = PromptTemplate.from_template(
                """Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and
                return just the latin name and nothing else from the following list: {pid_list}""",
            )
            plant_id_str = tool_template.format(plant_name=plant_name, pid_list=", ".join(pid_list))

            self._logger.debug("Asking LLM to select most relevant plant ID")
            selected_plant_id = self._llm.invoke([AIMessage(content=plant_id_str)])
            plant_latin = str(selected_plant_id.content).lower()
            self._logger.debug("LLM selected plant ID: %s", plant_latin)

            if plant_latin in pid_list and token:
                self._logger.debug("Getting details for plant ID: %s", plant_latin)
                plant_details = get_plant_details(token, plant_latin)

                if plant_details:
                    self._logger.info("Retrieved plant details for %s", plant_latin)
                    return str(object=plant_details)

                self._logger.warning("No details found for plant ID: %s", plant_latin)
                return f"No details found for plant ID '{plant_latin}'."

            self._logger.warning("Plant ID not found in results: %s", plant_latin)
            return "No plant found with that name"

        self._logger.warning("No search results for plant: %s", plant_name)
        return "No plants found for the given name."

    async def _arun(self, plant_name: str, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(plant_name, run_manager=run_manager.get_sync())
        return self._run(plant_name)


# Add missing tool classes for memory and emotional tools
class RecentInteractionsInput(BaseModel):
    """Input schema for recent interactions."""

    n: int = Field(5, description="Number of recent interactions to retrieve")


class RecentInteractionsTool(BaseTool):
    """Tool to retrieve recent interactions."""

    name: str = "get_recent_interactions"
    description: str = "Retrieve a number of memories of what happened recently."
    args_schema: ArgsSchema | None = RecentInteractionsInput

    def __init__(self, chroma_manager: ChromaManager, logger: logging.Logger) -> None:
        self._chroma_manager = chroma_manager
        self._logger = logger
        super().__init__()

    def _run(self, n: int = 5, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Retrieve recent interactions."""
        if not self._chroma_manager:
            self._logger.error("ChromaManager not initialized for get_recent_interactions tool")
            raise InitializationError(component="Chroma", message="ChromaManager not initialized")

        self._logger.debug("Retrieving %s recent interactions", n)
        interactions = self._chroma_manager.get_recent_interactions(n)

        return format_interactions(interactions)

    async def _arun(self, n: int = 5, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(n, run_manager=run_manager.get_sync())
        return self._run(n)


class RememberInput(BaseModel):
    """Input schema for remember tool."""

    query: str = Field(..., description="The text to search for in memory")
    n: int = Field(5, description="Maximum number of matching interactions to return")


class RememberTool(BaseTool):
    """Tool to search memory for specific information."""

    name: str = "remember"
    description: str = "Search memory for specific information based on a text query."
    args_schema: ArgsSchema | None = RememberInput

    def __init__(self, chroma_manager: ChromaManager, logger: logging.Logger) -> None:
        self._chroma_manager = chroma_manager
        self._logger = logger
        super().__init__()

    def _run(self, query: str, n: int = 5, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Search memory by text query."""
        if not self._chroma_manager:
            self._logger.error("ChromaManager not initialized for remember tool")
            raise InitializationError(component="Chroma", message="ChromaManager not initialized")

        self._logger.debug("Searching interactions by text query")
        interactions = self._chroma_manager.search_by_text(query, n)
        self._logger.debug("Found %s matching interactions", len(interactions))

        return format_interactions(interactions)

    async def _arun(self, query: str, n: int = 5, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(query, n, run_manager=run_manager.get_sync())
        return self._run(query, n)


class EmotionalSearchTool(BaseTool):
    """Tool to search memory by emotional similarity."""

    name: str = "search_by_emotionality"
    description: str = "Recall past interactions that had a similar emotional context to your current state."

    def __init__(self, emotional_model: EmotionalResponseProtocol, chroma_manager: ChromaManager, logger: logging.Logger) -> None:
        self._emotional_model = emotional_model
        self._chroma_manager = chroma_manager
        self._logger = logger
        super().__init__()

    def _run(self, n: int = 5, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Search interactions by emotional similarity."""
        if not self._emotional_model or not self._chroma_manager:
            self._logger.error("Required dependencies not initialized for search_by_emotionality tool")
            raise InitializationError(component="Dependencies", message="Required models not initialized")

        self._logger.debug("Getting current PAD values for emotional search")
        emotionality_dict = self._emotional_model.get_pad()

        self._logger.debug("Searching interactions by emotionality")
        interactions = self._chroma_manager.search_by_emotionality(emotionality_dict, n)
        self._logger.debug("Found %s emotionally similar interactions", len(interactions))

        return format_interactions(interactions)

    async def _arun(self, n: int = 5, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(n, run_manager=run_manager.get_sync())
        return self._run(n)


class EmotionalStateTool(BaseTool):
    """Tool to check current emotional state."""

    name: str = "check_how_you_feel"
    description: str = "Assess your current emotional state."

    def __init__(self, emotional_model: EmotionalResponseProtocol, logger: logging.Logger) -> None:
        self._emotional_model = emotional_model
        self._logger = logger
        super().__init__()

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Get focused emotional state."""
        if not self._emotional_model:
            self._logger.error("Emotional model not initialized for check_how_you_feel tool")
            raise InitializationError(
                component="EmotionalModel",
                message="Emotional model not initialized",
            )

        self._logger.debug("Getting focused emotional state")
        emotionality_info = self._emotional_model.get_focused_emotional_state()

        return str(emotionality_info)

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()


class ToolManager:
    """Tool manager class to manage tool dependencies."""

    def __init__(self, profile: AgentProfile, database: Database, verbose: bool) -> None:
        """Initialize the tool manager with capabilities or an agent profile.

        Args:
            profile: Agent profile containing configuration and capabilities
            database: Database connection
            verbose: Whether to enable verbose logging
        """
        self.logger = get_component_logger(
            "agent",
            "tools",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.database: Database = database
        self.llm: ChatOpenAI = profile.llm
        self.profile: AgentProfile = profile
        self.chroma_manager: ChromaManager | None = profile.chroma
        self.emotional_model: EmotionalResponseProtocol | None = profile.emotional_model

        self._tools: list[BaseTool] = []
        self.logger.info("Initializing tool manager")
        self._initialize_api_keys()

    def get_tools(self) -> Sequence[BaseTool]:
        """Get tools appropriate for the agent's capabilities."""
        if not self._tools:
            self.logger.info("Initializing tools for first use")
            self._create_tools()
        else:
            self.logger.debug("Returning previously created tools")

        self.logger.debug("Returning %s tools", len(self._tools))
        return self._tools

    def _create_tools(self) -> None:
        """Create tool instances bound to this manager instance."""
        self.logger.info("Creating tools based on agent profile")

        # Add sensor data tool
        sensor_tool = SensorDataTool(database=self.database, plant_id=self.profile.plant_id, logger=self.logger)
        self._tools.append(sensor_tool)
        self.logger.debug("Added get_sensor_data tool")

        # Add time tool
        time_tool = TimeNowTool(logger=self.logger)
        self._tools.append(time_tool)
        self.logger.debug("Added get_time_now tool")

        # Add plant information tool
        plant_info_tool = PlantInformationTool(
            api_key=self.api_key,
            api_secret=self.api_secret,
            llm=self.llm,
            logger=self.logger,
        )
        self._tools.append(plant_info_tool)
        self.logger.debug("Added get_plant_information tool")

        # Add memory tools if enabled
        if self.profile.memory_enabled:
            self.logger.info("Adding memory-related tools")

            # Add recent interactions tool
            if self.chroma_manager:
                recent_tool = RecentInteractionsTool(chroma_manager=self.chroma_manager, logger=self.logger)
                self._tools.append(recent_tool)
                self.logger.debug("Added get_recent_interactions tool")

                # Add remember tool
                remember_tool = RememberTool(chroma_manager=self.chroma_manager, logger=self.logger)
                self._tools.append(remember_tool)
                self.logger.debug("Added remember tool")

                # Add emotional search if emotional model is available too
                if self.emotional_model:
                    emotional_search = EmotionalSearchTool(
                        emotional_model=self.emotional_model,
                        chroma_manager=self.chroma_manager,
                        logger=self.logger,
                    )
                    self._tools.append(emotional_search)
                    self.logger.debug("Added search_by_emotionality tool")

        # Add emotion tools if emotional model is enabled
        if self.profile.emotional_model:
            self.logger.info("Adding emotion-related tools")

            emotional_state = EmotionalStateTool(
                emotional_model=self.profile.emotional_model,
                logger=self.logger,
            )
            self._tools.append(emotional_state)
            self.logger.debug("Added check_how_you_feel tool")

        self.logger.info("Created %s tools for agent", len(self._tools))

    def _initialize_api_keys(self) -> None:
        """Initialize API keys from config files."""
        try:
            with Path.open(Path("./.secrets/plant_keys.json"), encoding="utf-8") as f:
                template = json.load(f)
                self.api_key = template["API_KEY"]
                self.api_secret = template["API_SECRET"]
            self.logger.debug("Loaded API keys from plant_keys.json")
        except FileNotFoundError as err:
            raise InitializationError(component="ToolsAPIKeys", message="File was not found") from err
        except KeyError as err:
            raise InitializationError(component="APIKeys", message="Missing key in plant_keys.json") from err
