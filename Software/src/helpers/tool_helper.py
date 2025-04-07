"""Helper functions for interacting with the Plant API.

This module provides a set of functions to interact with the Plant API,
including authentication, plant search, and data retrieval operations.
"""

from collections.abc import Callable
import logging
from typing import Any

from langchain.schema.messages import SystemMessage
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import ArgsSchema, BaseTool, ToolException
from langchain_openai import ChatOpenAI
import requests
from requests import Response

from src.database import (
    ChromaManager,
    Database,
    get_formatted_sensor_data,
    get_light_color_data,
)
from src.helpers.time_helpers import (
    get_formatted_time,
)
from src.used_types import (
    EmotionalResponseProtocol,
    FormattedSensorData,
    PlantInfoInput,
    ProcessedInteraction,
    RecentInteractionsInput,
    RememberAllInput,
    RememberInput,
)
from src.utils.logging_config import get_component_logger

logger = get_component_logger(component="agent", name="tool_helper", tqdm_compatible=False, level=logging.INFO)


def get_access_token(client_id: str, client_secret: str) -> str:
    """Get access token for plant API.

    Args:
        client_id: The client ID for API authentication
        client_secret: The client secret for API authentication

    Returns:
        str: The access token for API requests

    Raises:
        ValueError: If the API request fails or returns invalid data
    """
    url = "https://open.plantbook.io/api/v1/token/"
    credentials: dict[str, str] = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": "read",
    }

    try:
        response: Response = requests.post(url, data=credentials, timeout=10)
        response.raise_for_status()

        logger.info("Successfully obtained access token for plant API")
        return str(response.json()["access_token"])
    except requests.exceptions.RequestException as e:
        error = f"Failed to get access token: {e}"
        raise ValueError(error) from e


def search_plants(access_token: str, alias: str, limit: int = 10, offset: int = 0) -> dict[str, Any] | str:
    """Search for plants using the provided alias.

    Args:
        access_token: Valid API access token
        alias: Plant name or alias to search for
        limit: Maximum number of results to return (default: 10)
        offset: Number of results to skip (default: 0)

    Returns:
        Either a dictionary containing search results or an error message string
    """
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}

    try:
        response: Response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException:
        logger.exception("Failed to search plants")
        return "No plants found with that name. Try using the Latin name for better results."
    else:
        logger.info("Successfully searched for plants with name: %s", alias)
        return dict(response.json())


def get_plant_details(access_token: str, pid: str) -> dict[str, Any] | None:
    """Get detailed information about a specific plant.

    Args:
        access_token: Valid API access token
        pid: Plant ID (typically Latin name) to look up

    Returns:
        Dictionary containing plant details or None if the request fails
    """
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    headers = {"Authorization": f"Bearer {access_token}"}

    try:
        response: Response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

    except requests.exceptions.RequestException:
        logger.exception("Failed to get plant details")
        return None
    except ValueError:
        logger.exception("Invalid JSON response received for plant details")
        return None
    else:
        logger.info("Successfully retrieved details for plant: %s", pid)
        return dict(response.json())


def format_interactions(interactions: list[ProcessedInteraction]) -> str:
    """Format interaction data for output.

    Args:
        interactions: List of interaction records to format

    Returns:
        Formatted string containing interaction details
    """
    if not interactions:
        return "No interactions to display."

    formatted_entries = []
    # Iterate through each interaction and format the details
    for interaction in interactions:
        entry = ""
        if time_str := interaction.get("time"):
            entry += f"Time: {time_str}\n"

        if summary := interaction.get("summary"):
            entry += f"Summary: {summary}\n"

        # Get emotionality values with defaults
        if emotionality := interaction.get("emotionality"):
            pleasure = emotionality.get("pleasure")
            arousal = emotionality.get("arousal")
            dominance = emotionality.get("dominance")
            entry += f"Emotionality: Pleasure={pleasure}, Arousal={arousal}, Dominance={dominance}\n"

        formatted_entries.append(entry.strip())
    # Join all formatted entries with double newlines
    return "\n\n".join(formatted_entries)


class SensorDataTool(BaseTool):
    """Tool to retrieve sensor data for environmental conditions."""

    name: str = "get_sensor_data"
    description: str = "Use this to retrieve current environmental conditions for yourself."
    handle_tool_error: bool | str | Callable[[ToolException], str] | None = True

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, database: Database, plant_id: int, logger: logging.Logger) -> None:
        super().__init__(database=database, plant_id=plant_id, logger=logger)
        self.database = database
        self.plant_id = plant_id
        self.logger = logger

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> FormattedSensorData:
        """Retrieve and format sensor data from the database."""
        try:
            sensor_data = get_formatted_sensor_data(self.database, self.plant_id)

            if not sensor_data:
                msg = "No sensor data found"
                raise ToolException(msg)

            self.logger.debug("Formatted sensor data retrieved: %s", sensor_data)
        except Exception as e:
            msg = "Error retrieving formatted sensor data"
            self.logger.exception(msg)
            raise ToolException(msg) from e
        else:
            return sensor_data

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> FormattedSensorData:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()


class TimeNowTool(BaseTool):
    """Tool to get the current system time."""

    name: str = "get_time_now"
    description: str = "Get the current system time. Use this as a watch on your wrist to know the current time."
    handle_tool_error: bool | str | Callable[[ToolException], str] | None = "Couldn't get the time, something went wrong"

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, logger: logging.Logger) -> None:
        super().__init__(logger=logger)
        self.logger = logger

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Get the current formatted time."""
        time_str = get_formatted_time()
        self.logger.debug("Current time retrieved: %s", time_str)
        return time_str

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()


class PlantInformationTool(BaseTool):
    """Tool to get detailed care information and optimal stats about a plant species."""

    name: str = "get_plant_information"
    description: str = "Get detailed care information about a plant species."
    args_schema: ArgsSchema | None = PlantInfoInput

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, api_key: str, api_secret: str, llm: ChatOpenAI, logger: logging.Logger) -> None:
        super().__init__(api_key=api_key, api_secret=api_secret, llm=llm, logger=logger)
        self.api_key = api_key
        self.api_secret = api_secret
        self.llm = llm
        self.logger = logger

    def _run(self, plant_name: str, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Look up plant information by name."""
        search_result = None
        token = None

        try:
            token = get_access_token(client_id=self.api_key, client_secret=self.api_secret)
            search_result = search_plants(token, plant_name)
        except (KeyError, ValueError):
            self.logger.exception("Error in get_plant_information")
        if not search_result:
            self.logger.warning("No search results for plant: %s", plant_name)
            return "No plants found for the given name."

        if not isinstance(search_result, dict) or "results" not in search_result or not search_result["results"]:
            self.logger.warning("No plants found for name: %s", plant_name)
            return "No plants found for the given name."

        pid_list = [result["pid"].lower() for result in search_result["results"]]
        self.logger.debug("Found %s plant matches", len(pid_list))

        message = SystemMessage(
            content=f"""Given the plant name '{plant_name}', select the most relevant plant ID (Latin name) and return
            just the latin name and nothing else from the following list: {pid_list}""",
        )

        self.logger.debug("Asking LLM to select most relevant plant ID")
        selected_plant_id = self.llm.invoke([message])
        plant_latin = str(selected_plant_id.content).lower()
        self.logger.debug("LLM selected plant ID: %s", plant_latin)

        if plant_latin in pid_list and token:
            self.logger.debug("Getting details for plant ID: %s", plant_latin)
            plant_details = get_plant_details(token, plant_latin)

            if plant_details:
                self.logger.info("Retrieved plant details for %s", plant_latin)
                return str(object=plant_details)

            self.logger.warning("No details found for plant ID: %s", plant_latin)
            msg = f"No details found for plant ID '{plant_latin}'."
            raise ToolException(msg)

        self.logger.warning("Plant ID not found in results: %s", plant_latin)
        msg = "No plant found with that name"
        raise ToolException(msg)


class RecentInteractionsTool(BaseTool):
    """Tool to retrieve recent interactions."""

    name: str = "get_recent_interactions"
    description: str = "Retrieve a number of memories of what happened recently."
    args_schema: ArgsSchema | None = RecentInteractionsInput

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, chroma_manager: ChromaManager, logger: logging.Logger) -> None:
        super().__init__(chroma_manager=chroma_manager, logger=logger)
        self.chroma_manager = chroma_manager
        self.logger = logger

    def _run(self, n: int = 5, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Retrieve recent interactions."""
        self.logger.debug("Retrieving %s recent interactions", n)
        interactions = self.chroma_manager.get_recent_interactions(n)
        return format_interactions(interactions=interactions)

    async def _arun(self, n: int = 5, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(n, run_manager=run_manager.get_sync())
        return self._run(n)


class RememberTool(BaseTool):
    """Tool to search memory for specific information."""

    name: str = "remember"
    description: str = "Search memory for specific information based on a text query."
    args_schema: ArgsSchema | None = RememberInput

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, chroma_manager: ChromaManager, logger: logging.Logger) -> None:
        super().__init__(chroma_manager=chroma_manager, logger=logger)
        self.chroma_manager = chroma_manager
        self.logger = logger

    def _run(self, query: str, n: int = 5, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Search memory by text query."""
        self.logger.debug("Searching interactions by text query")
        interactions = self.chroma_manager.search_by_text(query, n)
        return format_interactions(interactions)

    async def _arun(self, query: str, n: int = 5, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(query, n, run_manager=run_manager.get_sync())
        return self._run(query, n)


class FullSearchTool(BaseTool):
    """Tool to search memory by text query and emotional similarity."""

    name: str = "full_search"
    description: str = "Search memory by text query and emotional similarity."
    args_schema: ArgsSchema | None = RememberAllInput

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(
        self,
        emotional_model: EmotionalResponseProtocol,
        chroma_manager: ChromaManager,
        logger: logging.Logger,
    ) -> None:
        super().__init__(emotional_model=emotional_model, logger=logger)
        self.emotional_model = emotional_model
        self.chroma_manager = chroma_manager
        self.logger = logger

    def _run(self, occurance: str, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Get focused emotional state."""
        self.logger.debug("Getting focused emotional state")
        pad = self.emotional_model.get_pad()
        memories = self.chroma_manager.search_by_text_and_emotion(query_text=occurance, emotionality=pad)
        return format_interactions(memories)

    async def _arun(self, occurance: str, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(occurance=occurance, run_manager=run_manager.get_sync())
        return self._run(occurance=occurance)


class EmotionalSearchTool(BaseTool):
    """Tool to search memory by emotional similarity."""

    name: str = "search_by_emotionality"
    description: str = "Recall past interactions that had a similar emotional context to your current state."

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, emotional_model: EmotionalResponseProtocol, chroma_manager: ChromaManager, logger: logging.Logger) -> None:
        super().__init__(emotional_model=emotional_model, chroma_manager=chroma_manager, logger=logger)
        self.emotional_model = emotional_model
        self.chroma_manager = chroma_manager
        self.logger = logger

    def _run(self, n: int = 5, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Search interactions by emotional similarity."""
        emotionality_dict = self.emotional_model.get_pad()

        self.logger.debug("Searching interactions by emotionality with %s", emotionality_dict)
        interactions = self.chroma_manager.search_by_emotionality(emotionality_dict, n)
        self.logger.debug("Found %s emotionally similar interactions", len(interactions))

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

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, emotional_model: EmotionalResponseProtocol, logger: logging.Logger) -> None:
        super().__init__(emotional_model=emotional_model, logger=logger)
        self.emotional_model = emotional_model
        self.logger = logger

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Get focused emotional state."""
        self.logger.debug("Getting focused emotional state")
        emotionality_info = self.emotional_model.get_focused_emotional_state()
        return str(emotionality_info)

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()


class CheckLightColoursTool(BaseTool):
    """Tool to check light colors."""

    name: str = "check_light_colors"
    description: str = "Check the colours of the light around you."

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, database: Database, plant_id: int, logger: logging.Logger) -> None:
        super().__init__(database=database, plant_id=plant_id, logger=logger)
        self.database = database
        self.plant_id = plant_id
        self.logger = logger

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Get the light color information."""
        self.logger.debug("Retrieving light color information")
        try:
            light_data = get_light_color_data(self.database, self.plant_id)
            if not light_data:
                return "I can't detect any light or color information right now."

            response = "Light information:\n"
            response += f"- Brightness: {light_data.get('lux', 'unknown')} lux\n"

            if "dominant_color" in light_data:
                response += f"- Dominant color: {light_data.get('dominant_color')}\n"

            if "color_temperature" in light_data:
                response += f"- Color temperature: {light_data.get('color_temperature')} K\n"

            if "light_status" in light_data:
                response += f"- Light status: {light_data.get('light_status')}\n"

            if "rgb" in light_data:
                rgb = light_data["rgb"]
                response += f"- RGB values: Red={rgb.get('red', 0)}, Green={rgb.get('green', 0)}, Blue={rgb.get('blue', 0)}"
                if "clear" in rgb:
                    response += f", Clear={rgb.get('clear', 0)}"
                response += "\n"

        except Exception:
            self.logger.exception("Error retrieving light color information")
            return "I'm having trouble detecting the light and colors around me right now."
        else:
            return response

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()
