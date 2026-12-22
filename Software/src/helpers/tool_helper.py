"""Helper functions for interacting with the Plant API.

This module provides a set of functions to interact with the Plant API,
including authentication, plant search, and data retrieval operations.
"""

from collections.abc import Callable
import logging
import math
from typing import Any, Final, cast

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
from src.used_types import (
    EmotionalResponseProtocol,
    FlagBasedSensorData,
    FlagEntry,
    FormattedSensorData,
    MemorizeSomethingInput,
    PlantInfoInput,
    ProcessedInteraction,
    RecentInteractionsInput,
    RememberAllInput,
    RememberInput,
)
from src.utils.logging_config import get_component_logger
from src.utils.time_utils import (
    get_formatted_time,
    get_time,
)

logger = get_component_logger(component="agent", name="tool_helper", level=logging.INFO)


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

        if felt := interaction.get("felt"):
            entry += f"How it felt: {felt}\n"

        # Get emotionality values with defaults
        if emotionality := interaction.get("emotionality"):
            pleasure = emotionality.get("pleasure")
            arousal = emotionality.get("arousal")
            dominance = emotionality.get("dominance")
            entry += f"Emotionality: Pleasure={pleasure}, Arousal={arousal}, Dominance={dominance}\n"

        formatted_entries.append(entry.strip())
    # Join all formatted entries with double newlines
    return "\n\n".join(formatted_entries)


# Lowest, highest and usual value of a reading; no usual value means the time of day decides
type ReadingRange = tuple[float, float, float | None]
type Readings = dict[str, ReadingRange]

ANY: Final = 1e9

# The readings under which each flag is true, from the check_* rules in flagger_helper.py and
# configs/plant.json. A flag with several rows is true under any of them. The order is the precedence:
# a flag that cannot be true together with the flags above it gives way. Averages that "hs", "hd" and
# "dr" are compared with are those of an uneventful simulated day, about 17 C and 64%.
FLAG_READINGS: Final[dict[str, list[Readings]]] = {
    # Soil. Watering is a rise from dry soil, so it ends inside the comfortable range
    "wat": [{"soil_moisture": (30, 100, 55)}],
    "nwat": [{"soil_moisture": (30, 100, 55)}],
    "wl": [{"soil_moisture": (1, 9, 7)}],
    "wh": [{"soil_moisture": (61, 100, 85)}],
    # Temperature and humidity
    "th": [{"temperature": (32, 40, 34)}],
    "tl": [{"temperature": (0, 13, 11)}],
    "hh": [{"humidity": (81, 100, 85)}],
    "hl": [{"humidity": (5, 29, 25)}],
    "hs": [{"humidity": (79, 100, 80)}],
    "hd": [{"humidity": (5, 45, 40)}],
    # Both together
    "fr": [{"temperature": (21, 40, 24), "humidity": (81, 100, 85)}],
    "lvpd": [
        {"temperature": (0, 24, 22), "humidity": (78, 100, 78)},
        {"temperature": (0, 40, 30), "humidity": (90, 100, 90)},
    ],
    "hvpd": [{"temperature": (28, 40, 29), "humidity": (5, 40, 35)}],
    "dr": [
        {"temperature": (21, 40, 21), "humidity": (5, 48, 45)},
        {"temperature": (21, 40, 21), "humidity": (76, 100, 78)},
        {"temperature": (0, 13, 13), "humidity": (5, 48, 45)},
        {"temperature": (0, 13, 13), "humidity": (76, 100, 78)},
    ],
    "or": [{"soil_moisture": (71, 100, 75), "humidity": (71, 100, 75)}],
    # Light
    "nlh": [{"light_level": (160, ANY, 200)}],
    "ll": [{"light_level": (1, 2.5, 2)}],
    "vhl": [{"light_level": (1000, ANY, 15000)}],
    "lmh": [{"light_level": (400, 999, 700)}],
    # No rule about a single reading, only a usual value
    "tu": [{"temperature": (0, 40, 24)}],
    "wake": [{"temperature": (0, 40, 20), "light_level": (0, ANY, 200)}],
    "sleep": [{"temperature": (0, 40, 18), "light_level": (0, ANY, 5)}],
    "nmv": [{"temperature": (0, 40, 17), "light_level": (0, ANY, 5)}],
}

# Without a flag that says otherwise, readings stay within the limits of configs/plant.json
UNFLAGGED_READINGS: Final[Readings] = {
    "temperature": (14, 31, None),
    "humidity": (30, 80, None),
    "soil_moisture": (10, 60, None),
}


def _narrow(current: Readings, added: Readings) -> Readings | None:
    """Return the ranges that satisfy both, keeping the current usual values, or None if there are none."""
    result = dict(current)
    for name, (low, high, usual) in added.items():
        old_low, old_high, old_usual = current.get(name, (low, high, None))
        low, high = max(low, old_low), min(high, old_high)  # noqa: PLW2901
        if low > high:
            return None
        result[name] = (low, high, usual if old_usual is None else old_usual)
    return result


def combine_flags(flags: list[str]) -> tuple[Readings, list[str]]:
    """Find readings under which as many of the flags as possible are true, whatever their order.

    Args:
        flags: The flags of one event

    Returns:
        The range of each reading, and the flags that are true within them. Flags that say nothing
        about the readings are in neither.
    """
    options: list[Readings] = [{}]
    kept = []
    for flag, rows in FLAG_READINGS.items():
        if flag in flags:
            narrowed = [ranges for option in options for row in rows if (ranges := _narrow(option, row)) is not None]
            if narrowed:
                options = narrowed
                kept.append(flag)
    for name, limits in UNFLAGGED_READINGS.items():
        options = [ranges for option in options if (ranges := _narrow(option, {name: limits})) is not None] or options
    return options[0], kept


def generate_flag_based_sensor_data(flags: list[str]) -> FlagBasedSensorData:
    """Generate fake sensor data based on the current flags.

    This function creates consistent fake sensor data that correlates
    with specific flag values, ensuring the agent receives sensor
    readings that match the simulated environment conditions.
    Values are dynamically adjusted based on the exact time of day
    to create smooth transitions between different periods.

    Args:
        flags: The current flags being processed

    Returns:
        FlagBasedSensorData: Generated sensor data based on the flag
    """
    current_datetime = get_time()

    # Default values dictionary
    data: dict[str, str | float] = {
        "timestamp": current_datetime.isoformat(),
    }
    # Calculate time-based values using hour as a continuous variable
    hour_float = current_datetime.hour + current_datetime.minute / 60.0

    # Temperature curve throughout the day
    # Lowest at early morning (5am), highest in afternoon (2pm/14:00)
    # Morning to afternoon - rising
    if 5 <= hour_float < 14:
        # Linear interpolation from 12°C at 5am to 24°C at 2pm (14:00)
        progress = (hour_float - 5) / (14 - 5)  # Progress from 0 to 1
        temperature = 12.0 + progress * (24.0 - 12.0)
    # Afternoon to night - falling
    elif 14 <= hour_float < 22:
        # Linear interpolation from 24°C at 2pm (14:00) to 10°C at 10pm (22:00)
        progress = (hour_float - 14) / (22 - 14)  # Progress from 0 to 1
        temperature = 24.0 - progress * (24.0 - 10.0)

    # Night - stable lower temperature (adjusting for wrap-around time)
    elif hour_float >= 22:
        # Interpolate from 10°C at 22:00 down to 8°C at 0:00, then up to 12°C at 5:00
        progress = (hour_float - 22) / 2  # Progress over 2 hours
        temperature = 10.0 - progress * (10.0 - 8.0)
    else:  # 00:00 to 04:59
        progress = hour_float / 5  # Progress over 5 hours
        temperature = 8.0 + progress * (12.0 - 8.0)

    # Humidity curve (inverse to temperature)
    # Highest at night/early morning (5am), lowest in afternoon (2pm/14:00)
    # Morning to afternoon - falling
    if 5 <= hour_float < 14:
        # Linear interpolation from 70% at 5am to 50% at 2pm (14:00)
        progress = (hour_float - 5) / (14 - 5)
        humidity = 70.0 - progress * (70.0 - 50.0)

    # Afternoon to night - rising
    elif 14 <= hour_float < 22:
        # Linear interpolation from 50% at 2pm (14:00) to 70% at 10pm (22:00)
        progress = (hour_float - 14) / (22 - 14)
        humidity = 50.0 + progress * (70.0 - 50.0)

    # Interpolate from 70% at 22:00 up to 75% at 0:00, then down to 70% at 5:00
    elif hour_float >= 22:  # 22:00 to 23:59
        progress = (hour_float - 22) / 2  # Progress over 2 hours
        humidity = 70.0 + progress * (75.0 - 70.0)

    else:  # 00:00 to 04:59
        progress = hour_float / 5  # Progress over 5 hours
        humidity = 75.0 - progress * (75.0 - 70.0)

    # Base moisture around 50%, varying by +/- 3%
    # Peaks in early morning, lowest in late afternoon
    soil_moisture = 50.0 - math.sin((hour_float - 5) / 24 * 2 * math.pi) * 3.0

    # Light level
    # Morning: gradually increasing, Afternoon: gradually decreasing, Night: very low
    if 6 <= hour_float < 10:  # Morning, sunrise to mid-morning
        # Linear increase from dawn (20 lux) to mid-morning (2000 lux)
        progress = (hour_float - 6) / 4  # 0 at 6am, 1 at 10am
        light_level = 20.0 + progress * (2000.0 - 20.0)
    elif 10 <= hour_float < 14:  # Late morning to early afternoon
        # Plateau with slight variations, peak at noon
        base_level = 2000.0
        peak_boost = 3000.0
        # Sine wave modulation for natural variation around noon
        variation = math.sin(((hour_float - 10) / 4) * math.pi) * peak_boost
        light_level = base_level + variation
    elif 14 <= hour_float < 20:  # Afternoon to sunset
        # Gradual decrease from afternoon (3000 lux) to sunset (50 lux)
        progress = (hour_float - 14) / 6  # 0 at 2pm, 1 at 8pm
        light_level = 3000.0 - progress * (3000.0 - 50.0)
    else:  # Nighttime
        # Very low light at night
        light_level = 5.0  # Default nighttime ambient light

    # Update data with the calculated values, rounded to one decimal place
    data.update({
        "temperature": round(temperature, 1),
        "humidity": round(humidity, 1),
        "soil_moisture": round(soil_moisture, 1),
        "light_level": round(light_level, 1),
    })

    # Move each value to what the flags say, or into the comfortable range when no flag is about it
    ranges, _ = combine_flags(flags)
    for name, (low, high, usual) in ranges.items():
        value = float(data[name]) if usual is None else usual
        data[name] = float(min(max(value, low), high))

    return cast("FlagBasedSensorData", data)


class SensorDataTool(BaseTool):
    """Tool to retrieve sensor data for environmental conditions."""

    name: str = "sense_environment"
    description: str = "Get current environmental sensor readings (temperature, humidity, soil moisture, light)."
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
    description: str = "Get current date and time."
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

    name: str = "recall_recent_experiences"
    description: str = "Retrieve recent interaction history and context."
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

    name: str = "search_memories_for"
    description: str = "Search stored memories by text query."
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
        interactions = self.chroma_manager.search_by_text(query, n, include_memories=True)
        return format_interactions(interactions)

    async def _arun(self, query: str, n: int = 5, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(query, n, run_manager=run_manager.get_sync())
        return self._run(query, n)


class FullSearchTool(BaseTool):
    """Tool to search memory by text query and emotional similarity."""

    name: str = "deep_memory_search"
    description: str = "Search memories combining both text content and emotional patterns."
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

    def _run(self, occurrence: str, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Recall what fits both the occurrence and the current mood."""
        self.logger.debug("Recalling by occurrence and mood: %s", occurrence)
        memories = self.chroma_manager.recall(query_text=occurrence, emotionality=self.emotional_model.get_pad())
        return format_interactions(memories)

    async def _arun(self, occurrence: str, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(occurrence=occurrence, run_manager=run_manager.get_sync())
        return self._run(occurrence=occurrence)


class EmotionalSearchTool(BaseTool):
    """Tool to search memory by emotional similarity."""

    name: str = "find_similar_emotional_moments"
    description: str = "Find past experiences with similar emotional patterns to current state."

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(
        self,
        emotional_model: EmotionalResponseProtocol,
        chroma_manager: ChromaManager,
        logger: logging.Logger,
    ) -> None:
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
    description: str = "Get current emotional state values and what's affecting them."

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
    description: str = "Get detailed information about current light conditions including color, brightness, and spectral data."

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


class FlagBasedSensorDataTool(BaseTool):
    """Tool to provide spoofed sensor data based on the current simulation time and flags.

    This tool uses a timeline of flags with timestamps to determine which
    environmental conditions to report at any given simulation time.    Attributes:
        name: Tool name for the agent to identify it
        description: Tool description for the agent to understand its purpose
        flag_timeline: Timeline of flag entries with timestamps and flags
        logger: Component logger for this tool
        flag_cache: Cache of flags indexed by timestamp for performance
    """

    name: str = "sense_environment"
    description: str = "Get current environmental sensor readings (temperature, humidity, soil moisture, light)."
    handle_tool_error: bool | str | Callable[[ToolException], str] | None = True

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, flag_timeline: list[FlagEntry], logger: logging.Logger | None = None) -> None:
        """Initialize the FlagBasedSensorDataTool.

        Args:
            flag_timeline: Timeline of flag entries with timestamps and flags
            logger: Optional logger instance
        """
        super().__init__(flag_timeline=flag_timeline, logger=logger)
        self.flag_timeline = flag_timeline
        self.logger: logging.Logger = logger or get_component_logger(
            component="agent",
            name="flag_sensor_tool",
            level=logging.INFO,
        )
        self.flag_cache: dict[str, list[str]] = {}

    def _get_current_flags(self) -> list[str]:
        """Get the flags corresponding to the current simulation time.

        This method determines which flags apply based on the current time
        and the provided flag timeline. It also prunes older entries that
        won't be needed anymore to prevent memory buildup.

        Returns:
            Sequence of flags for the current time, or default flag if none found
        """
        if not self.flag_timeline:
            self.logger.warning("Flag timeline is empty, returning default flag")
            return ["huh"]  # Default neutral flag if no timeline data
        current_time = get_time()
        current_time_str = current_time.isoformat()

        # Check if we already have this time in our cache
        if current_time_str in self.flag_cache:
            return self.flag_cache[current_time_str]

        # Find the most recent flag entry before or matching the current time
        closest_entry: FlagEntry | None = None
        closest_index = -1

        for i, entry in enumerate(self.flag_timeline):
            flag_time = entry["flag_time"]
            # If entry time is less than or equal to current time and is more recent than previous found entry
            if flag_time <= current_time and (closest_entry is None or flag_time > closest_entry["flag_time"]):
                closest_entry = entry
                closest_index = i

        # If we found a matching entry, clean up older entries that won't be used anymore
        if closest_index > 0 and closest_entry is not None:
            # Keep a few history entries for context and remove older ones
            # This prevents memory buildup with very large flag files
            history_keep = 5  # Number of older entries to keep for context
            outdated_entries = self.flag_timeline[:closest_index]

            if len(outdated_entries) > 10:  # Only clean up if we have plenty of history
                self.logger.debug(
                    "Removing %d outdated flag entries before %s",
                    len(outdated_entries) - history_keep,
                    closest_entry["flag_time"],
                )
                self.flag_timeline = self.flag_timeline[closest_index - history_keep :]

        if closest_entry:
            flags = closest_entry["flags"]
            self.logger.debug("Current time: %s, selected flags: %s from time: %s", current_time_str, flags, closest_entry["flag_time"])

            # Cache this result
            self.flag_cache[current_time_str] = flags

            # Limit cache size to prevent memory issues
            max_cache_size = 100
            cache_prune_target = 50

            if len(self.flag_cache) > max_cache_size:
                # Remove oldest items when cache gets too large
                oldest_keys = sorted(self.flag_cache.keys())[:cache_prune_target]
                for key in oldest_keys:
                    del self.flag_cache[key]

            return flags

        self.logger.debug("No flags found for current time: %s", current_time_str)
        return ["huh"]  # Default neutral flag if no match found

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> dict[str, str]:
        """Generate and return fake sensor data based on the current simulation time.

        This method dynamically determines which flags apply at the current
        simulation time and generates appropriate sensor readings.

        Args:
            run_manager: Optional callback manager for tool execution

        Returns:
            Formatted sensor data dictionary based on current flags

        Raises:
            ToolException: If there's an error generating the sensor data
        """
        try:
            # Dynamically get current flags based on simulation time
            current_flags = self._get_current_flags()

            # Generate fake sensor data based on the determined flags
            self.logger.debug("Generating sensor data for flags: %s", current_flags)
            sensor_data = generate_flag_based_sensor_data(current_flags)

            # Return properly formatted sensor data
            formatted_data = {
                "temperature": f"{sensor_data['temperature']:.1f}°C",
                "humidity": f"{sensor_data['humidity']:.1f}%",
                "soil_moisture": f"{sensor_data['soil_moisture']:.1f}%",
                "light": f"{sensor_data['light_level']:.1f} lux",
            }

        except Exception as e:
            error_msg = f"Error generating spoofed sensor data: {e}"
            self.logger.exception(error_msg)
            raise ToolException(error_msg) from e
        else:
            self.logger.debug("Returning spoofed sensor data for current time with flags '%s': %s", current_flags, formatted_data)
            return formatted_data

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> dict[str, str]:
        """Run the tool asynchronously.

        Args:
            run_manager: Callback manager for async tool execution

        Returns:
            Formatted sensor data dictionary
        """
        if run_manager:
            return self._run(run_manager=run_manager.get_sync())
        return self._run()


class MemorizeTool(BaseTool):
    """Tool to memorize a specific interaction."""

    name: str = "commit_to_memory"
    description: str = "Store important information in long-term memory for future reference."
    args_schema: ArgsSchema | None = MemorizeSomethingInput

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, chroma_manager: ChromaManager, logger: logging.Logger, emotional_model: EmotionalResponseProtocol) -> None:
        super().__init__(chroma_manager=chroma_manager, logger=logger)
        self.chroma_manager = chroma_manager
        self.emotional_model = emotional_model
        self.logger = logger

    def _run(self, text: str, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Memorize a specific text."""
        self.logger.debug("Memorizing: %s", text)
        emotionality = self.emotional_model.get_pad()
        self.chroma_manager.add_memory(summary=text, emotionality=emotionality)
        return "You have successfully memorized what you said"

    async def _arun(self, text: str, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(text, run_manager=run_manager.get_sync())
        return self._run(text)


class RememberSomethingSpecific(BaseTool):
    """Tool to remember something specific."""

    name: str = "retrieve_specific_knowledge"
    description: str = "Search both stored memories and interaction history for information about a specific topic."
    args_schema: ArgsSchema | None = RememberInput

    class Config:
        """Configuration for the tool."""

        extra = "allow"

    def __init__(self, chroma_manager: ChromaManager, logger: logging.Logger) -> None:
        super().__init__(chroma_manager=chroma_manager, logger=logger)
        self.chroma_manager = chroma_manager
        self.logger = logger

    def _run(self, query: str, n: int = 5, run_manager: CallbackManagerForToolRun | None = None) -> str:
        """Remember something specific: returns both memories and interactions."""
        self.logger.debug("Remembering something specific: %s", query)
        # Get explicit memories
        memories = self.chroma_manager.get_memories(query_text=query, n=n)
        # Get general interactions
        interactions = self.chroma_manager.search_by_text(query_text=query, n=n)
        # Format both, label them
        result = []
        if memories:
            result.append("[Memories (explicitly kept)]\n" + format_interactions(memories))
        if interactions:
            result.append("[Interactions (general history)]\n" + format_interactions(interactions))
        if not result:
            return "Couldn't remember anything specific about that."
        return "\n\n".join(result)

    async def _arun(self, query: str, n: int = 5, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        """Run the tool asynchronously."""
        if run_manager:
            return self._run(query, n, run_manager=run_manager.get_sync())
        return self._run(query, n)
