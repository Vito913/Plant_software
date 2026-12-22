"""File that returns the tools that the agent can use."""

from collections.abc import Sequence
from datetime import datetime
import json
import logging
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool

from src.database import ChromaManager, Database
from src.errors import InitializationError
from src.helpers.tool_helper import (
    CheckLightColoursTool,
    EmotionalSearchTool,
    EmotionalStateTool,
    FlagBasedSensorDataTool,
    FullSearchTool,
    MemorizeTool,
    PlantInformationTool,
    RecentInteractionsTool,
    RememberSomethingSpecific,
    RememberTool,
    SensorDataTool,
    TimeNowTool,
)
from src.used_types import AgentProfile, EmotionalResponseProtocol, FlagEntry
from src.utils import ensure_timezone_aware
from src.utils.logging_config import get_component_logger

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI


def pin_simulated_flags(tools: Sequence[BaseTool], *, flag_time: datetime, flags: list[str]) -> None:
    """Make the simulated sensor tool report one event, however long the agent takes to answer.

    The simulated clock keeps ticking during an event and entries can be 15 seconds apart, so choosing
    the entry by the clock could give the next one.

    Args:
        tools: The tools of the agent. Other tools, live sensors included, are left alone.
        flag_time: Timezone-aware time of the event.
        flags: The flags of the event.
    """
    for tool in tools:
        if isinstance(tool, FlagBasedSensorDataTool):
            tool.flag_timeline = [{"flag_time": flag_time, "flags": list(flags)}]
            tool.flag_cache.clear()


class ToolManager:
    """Tool manager class to manage tool dependencies."""

    def __init__(
        self,
        profile: AgentProfile,
        database: Database,
        verbose: bool,
        *,
        simulation_mode: bool = False,
        flags_path: Path | None = None,
    ) -> None:
        """Initialize the tool manager with capabilities or an agent profile.

        Args:
            profile: Agent profile containing configuration and capabilities
            database: Database connection
            verbose: Whether to enable verbose logging
            simulation_mode: Whether the agent is running in simulation mode
            flags_path: Path to the flags file of the run, required in simulation mode
        """
        self.logger = get_component_logger(
            component="agent",
            name="tools",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.database: Database = database
        self.profile: AgentProfile = profile
        self.llm: ChatOpenAI = profile.llm
        self.chroma_manager: ChromaManager | None = profile.chroma
        self.emotional_model: EmotionalResponseProtocol | None = profile.emotional_model
        self.simulation_mode: bool = simulation_mode
        self._tools: list[BaseTool] = []
        self.logger.info("Initializing tool manager")
        self._initialize_api_keys()

        # Load flags data if in simulation mode
        self.flags_data: list[FlagEntry] = self._load_flags_data(flags_path) if self.simulation_mode else []

    def _load_flags_data(self, flags_path: Path | None) -> list[FlagEntry]:
        """Load the event timeline of a simulated run, oldest entry first.

        Args:
            flags_path: Path to the flags file of the run.

        Returns:
            list[FlagEntry]: The entries with timezone-aware times.

        Raises:
            InitializationError: If no file is given or it cannot be used. Another file is never tried,
                because the agent would then sense a different environment from the one it is told about.
        """
        if flags_path is None:
            raise InitializationError(component="FlagsFile", message="A simulated run needs flags_path")

        self.logger.info("Loading flags data from %s", flags_path)
        try:
            with Path.open(flags_path, encoding="utf-8") as f:
                entries: list[FlagEntry] = [
                    {"flag_time": ensure_timezone_aware(datetime.fromisoformat(entry["flag_time"])), "flags": list(entry["flags"])}
                    for entry in json.load(f)
                ]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise InitializationError(component="FlagsFile", message=f"Cannot use {flags_path}: {e!r}") from e

        if not entries:
            raise InitializationError(component="FlagsFile", message=f"No entries in {flags_path}")

        self.logger.info("Loaded %d flag entries from %s", len(entries), flags_path)
        return sorted(entries, key=itemgetter("flag_time"))

    def get_flag_timeline(self) -> list[FlagEntry]:
        """Get a copy of the current flag timeline data.

        This provides the necessary data for tools to determine appropriate
        sensor values based on the current simulation time.

        Returns:
            List of flag entries with timestamps and flags
        """
        if not self.flags_data:
            self.logger.warning("Flag timeline is empty - this will cause the sensor tool to use default flags")
            self.logger.warning("Check that flags data was properly loaded from file and that simulation_mode is enabled")
        else:
            self.logger.info("Returning flag timeline with %d entries", len(self.flags_data))
            # Log a sample of timestamps and flags to help with debugging
            if len(self.flags_data) > 0:
                sample_size = min(3, len(self.flags_data))
                self.logger.debug(
                    "Sample flag entries: %s",
                    [{"time": entry["flag_time"].isoformat(), "flags": entry["flags"]} for entry in self.flags_data[:sample_size]],
                )

        return self.flags_data.copy()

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
        # Add appropriate sensor data tool based on simulation mode
        if self.simulation_mode:
            self.logger.info("Using flag-based sensor data tool with time-based flag determination")
            sensor_tool = FlagBasedSensorDataTool(flag_timeline=self.flags_data.copy(), logger=self.logger)
            self._tools.append(sensor_tool)
            self.logger.debug("Flag-based sensor data tool created with %d flag entries", len(self.flags_data))
        else:
            # Use the standard sensor data tool if not in simulation mode
            self.logger.info("Using standard sensor data tool")
            real_sensor_tool = SensorDataTool(
                database=self.database,
                plant_id=self.profile.plant_id,
                logger=self.logger,
            )
            self._tools.append(real_sensor_tool)
            self.logger.debug("Standard sensor data tool created successfully")
            # Add light colors tool
            light_colors_tool = CheckLightColoursTool(
                database=self.database,
                plant_id=self.profile.plant_id,
                logger=self.logger,
            )
            self._tools.append(light_colors_tool)
            self.logger.debug("Added check_light_colors tool")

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

                    # Add full search tool (text + emotional similarity)
                    full_search_tool = FullSearchTool(
                        emotional_model=self.emotional_model,
                        chroma_manager=self.chroma_manager,
                        logger=self.logger,
                    )
                    self._tools.append(full_search_tool)
                    self.logger.debug("Added full_search tool")

        # Add emotion tools if emotional model is enabled
        if self.profile.emotional_model:
            self.logger.info("Adding emotion-related tools")

            emotional_state = EmotionalStateTool(
                emotional_model=self.profile.emotional_model,
                logger=self.logger,
            )
            self._tools.append(emotional_state)
            self.logger.debug("Added check_how_you_feel tool")

        # Add MemorizeTool if memory and emotional model are available
        if self.profile.memory_enabled and self.chroma_manager and self.emotional_model:
            memorize_tool = MemorizeTool(
                chroma_manager=self.chroma_manager,
                logger=self.logger,
                emotional_model=self.emotional_model,
            )
            self._tools.append(memorize_tool)
            self.logger.debug("Added memorize something tool")

        # Add RememberSomethingSpecific if memory is enabled and chroma_manager is available
        if self.profile.memory_enabled and self.chroma_manager:
            remember_specific_tool = RememberSomethingSpecific(
                chroma_manager=self.chroma_manager,
                logger=self.logger,
            )
            self._tools.append(remember_specific_tool)
            self.logger.debug("Added remember something specific tool")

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
