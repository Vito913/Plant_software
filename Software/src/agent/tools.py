"""File that returns the tools that the agent can use."""

from collections.abc import Sequence
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool

from src.database import ChromaManager, Database
from src.errors import InitializationError
from src.helpers import (
    CheckLightColoursTool,
    EmotionalSearchTool,
    EmotionalStateTool,
    FullSearchTool,
    PlantInformationTool,
    RecentInteractionsTool,
    RememberTool,
    SensorDataTool,
    TimeNowTool,
)
from src.used_types import AgentProfile, EmotionalResponseProtocol
from src.utils.logging_config import get_component_logger

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI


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
            component="agent",
            name="tools",
            tqdm_compatible=False,
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.database: Database = database
        self.profile: AgentProfile = profile
        self.llm: ChatOpenAI = profile.llm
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

        # Add light colors tool
        light_colors_tool = CheckLightColoursTool(database=self.database, plant_id=self.profile.plant_id, logger=self.logger)
        self._tools.append(light_colors_tool)
        self.logger.debug("Added check_light_colors tool")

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
