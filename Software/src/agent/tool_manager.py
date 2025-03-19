"""File that returns the tools that the agent can use."""

import json
import logging
from pathlib import Path
from typing import Annotated

from langchain.prompts import PromptTemplate
from langchain.schema.messages import AIMessage
from langchain_core.tools import BaseTool, InjectedToolArg, Tool, tool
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
from src.used_types import AgentProfile, EmotionalResponseProtocol
from src.utils.logging_config import get_component_logger


# Add missing tool classes for memory and emotional tools
class RecentInteractionsInput(BaseModel):
    """Input schema for recent interactions."""

    n: int = Field(5, description="Number of recent interactions to retrieve")
    chroma_manager: Annotated[ChromaManager, InjectedToolArg] = Field(..., description="Chroma manager for memory operations")
    logger: Annotated[logging.Logger, InjectedToolArg] = Field(..., description="Logger for tool output")


# Add missing tool classes for memory and emotional tools
class RecentInteractionsEmotionsInput(BaseModel):
    """Input schema for recent interactions."""

    n: int = Field(5, description="Number of recent interactions to retrieve")
    chroma_manager: Annotated[ChromaManager, InjectedToolArg] = Field(..., description="Chroma manager for memory operations")
    logger: Annotated[logging.Logger, InjectedToolArg] = Field(..., description="Logger for tool output")
    emotional_model: Annotated[EmotionalResponseProtocol, InjectedToolArg] = Field(..., description="Emotional model for emotional search")


class PlantInfoInput(BaseModel):
    """Input schema for plant information lookup."""

    plant_name: str = Field(..., description="Name of the plant to look up (common or Latin name)")
    api_key: Annotated[str, InjectedToolArg] = Field(..., description="API key for the OpenPlantBook API")
    api_secret: Annotated[str, InjectedToolArg] = Field(..., description="API secret for the OpenPlantBook API")
    llm: Annotated[ChatOpenAI, InjectedToolArg] = Field(..., description="Language model for selecting plant ID")
    logger: Annotated[logging.Logger, InjectedToolArg] = Field(..., description="Logger for tool output")


class RememberInput(BaseModel):
    """Input schema for remember tool."""

    query: str = Field(..., description="The text to search for in memory")
    n: int = Field(5, description="Maximum number of matching interactions to return")
    chroma_manager: Annotated[ChromaManager, InjectedToolArg] = Field(..., description="Chroma manager for memory operations")
    logger: Annotated[logging.Logger, InjectedToolArg] = Field(..., description="Logger for tool output")


class SensorDataInput(BaseModel):
    """Input schema for sensor data retrieval."""

    plant_id: Annotated[int, InjectedToolArg] = Field(..., description="Plant ID for which to retrieve sensor data")
    database: Annotated[Database, InjectedToolArg] = Field(..., description="Database connection")
    logger: Annotated[logging.Logger, InjectedToolArg] = Field(..., description="Logger for tool output")


# Function-based tool for sensor data
@tool(args_schema=SensorDataInput)
def get_sensor_data(
    database: Database,
    plant_id: int,
    logger: logging.Logger,
) -> dict[str, str]:
    """Use this to retrieve current environmental conditions for yourself."""
    sensor_types = ["light", "humidity", "temperature"]
    sensor_data = {}

    for sensor_type in sensor_types:
        value = get_individual_sensor_reading(database, sensor_type=sensor_type, plant_id=plant_id)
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
        db=database,
        sensor_type="soil_moisture",
        plant_id=plant_id,
    )
    if soil_moisture_average is not None:
        sensor_data["soil_moisture"] = f"{soil_moisture_average}%"

    logger.debug("Sensor data retrieved")
    return sensor_data


@tool
def get_time_now(logger: Annotated[logging.Logger, InjectedToolArg]) -> str:
    """Get the current system time. Use this as a watch on your wrist to know the current time."""
    time_str = get_formatted_time()
    logger.debug("Current time retrieved: %s", time_str)
    return time_str


@tool(args_schema=PlantInfoInput, parse_docstring=True)
def get_plant_information(
    plant_name: str,
    api_key: Annotated[str, InjectedToolArg],
    api_secret: Annotated[str, InjectedToolArg],
    llm: Annotated[ChatOpenAI, InjectedToolArg],
    logger: Annotated[logging.Logger, InjectedToolArg],
) -> str:
    """Get detailed care information about a plant species.

    Args:
        plant_name: Name of the plant to look up (common or Latin name)
        api_key: API key for the OpenPlantBook API
        api_secret: API secret for the OpenPlantBook API
        llm: Language model for selecting plant ID
        logger: Logger for tool output
    """
    search_result = None
    token = None

    try:
        logger.debug("Getting access token for plant search: %s", plant_name)
        token = get_access_token(api_key, api_secret)

        logger.debug("Searching for plant: %s", plant_name)
        search_result = search_plants(token, plant_name)
    except (KeyError, ValueError):
        logger.exception("Error in get_plant_information")

    if search_result:
        if not isinstance(search_result, dict) or "results" not in search_result or not search_result["results"]:
            logger.info("No plants found for name: %s", plant_name)
            return "No plants found for the given name."

        pid_list = [result["pid"].lower() for result in search_result["results"]]
        logger.debug("Found %s plant matches", len(pid_list))

        tool_template = PromptTemplate.from_template(
            """Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and
            return just the latin name and nothing else from the following list: {pid_list}""",
        )
        plant_id_str = tool_template.format(plant_name=plant_name, pid_list=", ".join(pid_list))

        logger.debug("Asking LLM to select most relevant plant ID")
        selected_plant_id = llm.invoke([AIMessage(content=plant_id_str)])
        plant_latin = str(selected_plant_id.content).lower()
        logger.debug("LLM selected plant ID: %s", plant_latin)

        if plant_latin in pid_list and token:
            logger.debug("Getting details for plant ID: %s", plant_latin)
            plant_details = get_plant_details(token, plant_latin)

            if plant_details:
                logger.info("Retrieved plant details for %s", plant_latin)
                return str(object=plant_details)

            logger.warning("No details found for plant ID: %s", plant_latin)
            return f"No details found for plant ID '{plant_latin}'."

        logger.warning("Plant ID not found in results: %s", plant_latin)
        return "No plant found with that name"

    logger.warning("No search results for plant: %s", plant_name)
    return "No plants found for the given name."


@tool(args_schema=RecentInteractionsInput)
def get_recent_interactions(
    chroma_manager: Annotated[ChromaManager, InjectedToolArg],
    logger: Annotated[logging.Logger, InjectedToolArg],
    n: int = 5,
) -> str:
    """Retrieve a number of memories of what happened recently."""
    logger.debug("Retrieving %s recent interactions", n)
    interactions = chroma_manager.get_recent_interactions(n)

    return format_interactions(interactions)


@tool(args_schema=RememberInput)
def remember(
    query: str,
    chroma_manager: Annotated[ChromaManager, InjectedToolArg],
    logger: Annotated[logging.Logger, InjectedToolArg],
    n: int = 5,
) -> str:
    """Search memory for specific information based on a text query."""
    logger.debug("Searching interactions by text query")
    interactions = chroma_manager.search_by_text(query, n)
    logger.debug("Found %s matching interactions", len(interactions))

    return format_interactions(interactions)


@tool(args_schema=RecentInteractionsEmotionsInput)
def search_by_emotionality(
    emotional_model: Annotated[EmotionalResponseProtocol, InjectedToolArg],
    chroma_manager: Annotated[ChromaManager, InjectedToolArg],
    logger: Annotated[logging.Logger, InjectedToolArg],
    n: int = 5,
) -> str:
    """Recall past interactions that had a similar emotional context to your current state."""
    if not emotional_model or not chroma_manager:
        logger.error("Required dependencies not initialized for search_by_emotionality tool")
        raise InitializationError(component="Dependencies", message="Required models not initialized")

    logger.debug("Getting current PAD values for emotional search")
    emotionality_dict = emotional_model.get_pad()

    logger.debug("Searching interactions by emotionality")
    interactions = chroma_manager.search_by_emotionality(emotionality_dict, n)
    logger.debug("Found %s emotionally similar interactions", len(interactions))

    return format_interactions(interactions)


@tool
def check_how_you_feel(
    emotional_model: Annotated[EmotionalResponseProtocol, InjectedToolArg],
    logger: Annotated[logging.Logger, InjectedToolArg],
) -> str:
    """Assess your current emotional state."""
    if not emotional_model:
        logger.error("Emotional model not initialized for check_how_you_feel tool")
        raise InitializationError(
            component="EmotionalModel",
            message="Emotional model not initialized",
        )

    logger.debug("Getting focused emotional state")
    emotionality_info = emotional_model.get_focused_emotional_state()

    return str(emotionality_info)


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
        self.database = database
        self.llm = profile.llm
        self.profile = profile
        self.chroma_manager = profile.chroma
        self.emotional_model = profile.emotional_model

        self._tools: list[BaseTool] = []
        self.logger.info("Initializing tool manager")
        self._initialize_api_keys()

    def get_tools(self) -> list[BaseTool]:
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

        # Add sensor data tool - using the function with injected args
        sensor_tool = Tool.from_function(
            func=get_sensor_data,
            name="get_sensor_data",
            description="Use this to retrieve current environmental conditions for yourself.",
            args_schema=None,
            return_direct=False,
            coroutine=None,
            kwargs={"database": self.database, "plant_id": self.profile.plant_id, "logger": self.logger},
        )
        self._tools.append(sensor_tool)
        self.logger.debug("Added get_sensor_data tool")

        # Add time tool
        time_tool = Tool.from_function(
            func=get_time_now,
            name="get_time_now",
            description="Get the current system time. Use this as a watch on your wrist to know the current time.",
            args_schema=None,
            return_direct=False,
            coroutine=None,
            kwargs={"logger": self.logger},
        )
        self._tools.append(time_tool)
        self.logger.debug("Added get_time_now tool")

        # Add plant information tool - keeping one arg for LLM
        plant_info_tool = Tool.from_function(
            func=get_plant_information,
            name="get_plant_information",
            description="Get detailed care information about a plant species.",
            return_direct=False,
            coroutine=None,
            kwargs={
                "api_key": self.api_key,
                "api_secret": self.api_secret,
                "llm": self.llm,
                "logger": self.logger,
            },
        )
        self._tools.append(plant_info_tool)
        self.logger.debug("Added get_plant_information tool")

        # Add memory tools if enabled
        if self.profile.memory_enabled and self.chroma_manager:
            self.logger.info("Adding memory-related tools")

            # Add recent interactions tool
            recent_tool = Tool.from_function(
                func=get_recent_interactions,
                name="get_recent_interactions",
                description="Retrieve a number of memories of what happened recently.",
                kwargs={"chroma_manager": self.chroma_manager, "logger": self.logger},
            )
            self._tools.append(recent_tool)
            self.logger.debug("Added get_recent_interactions tool")

            # Add remember tool
            remember_tool = Tool.from_function(
                func=remember,
                name="remember",
                description="Search memory for specific information based on a text query.",
                kwargs={"chroma_manager": self.chroma_manager, "logger": self.logger},
            )
            self._tools.append(remember_tool)
            self.logger.debug("Added remember tool")

            # Add emotional search if emotional model is available too
            if self.emotional_model:
                emotional_search = Tool.from_function(
                    func=search_by_emotionality,
                    name="search_by_emotionality",
                    description="Recall past interactions that had a similar emotional context to your current state.",
                    kwargs={"emotional_model": self.emotional_model, "chroma_manager": self.chroma_manager, "logger": self.logger},
                )
                self._tools.append(emotional_search)
                self.logger.debug("Added search_by_emotionality tool")

        # Add emotion tools if emotional model is enabled
        if self.profile.emodel and self.emotional_model:
            self.logger.info("Adding emotion-related tools")

            emotional_state = Tool.from_function(
                func=check_how_you_feel,
                name="check_how_you_feel",
                description="Assess your current emotional state.",
                handle_tool_error=True,
                kwargs={"emotional_model": self.emotional_model, "logger": self.logger},
            )
            self._tools.append(emotional_state)
            self.logger.debug("Added check_how_you_feel tool")

        self.logger.info("Created %s tools for agent", len(self._tools))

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
