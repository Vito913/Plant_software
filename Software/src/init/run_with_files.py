"""
TestRunner module.
Processes flags from flags.json file and uses timestamps for running simulations.
"""

import json
import logging
from datetime import datetime
from typing import Any

from langchain_openai import ChatOpenAI

from src.agent import PlantAgent, ToolManager
from src.database import ChromaManager, get_all_chat_history
from src.emotionality import EmotionalResponse
from src.helpers import set_current_time
from src.init import initialize_main
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import AgentProfile, AgentType, FlagList
from src.utils.logging_config import get_component_logger

logger = get_component_logger("simulation_simplified", level=logging.INFO)


class TestRunner:
    """TestRunner: processes flags from flags.json file by adding them to the
    plant system's shared queue and then calling process_messages."""

    def __init__(
        self,
        config_path: str = "./json/agent_config.json",
        flags_path: str = "./json/flags.json",
        verbose: bool = False,
    ) -> None:
        self.config_path = config_path
        self.flags_path = flags_path
        self.verbose = verbose
        self.set_verbose(verbose)

    def set_verbose(self, verbose: bool) -> None:
        """Configure logging based on verbose flag.

        Args:
            verbose: Whether to enable verbose logging
        """
        self.verbose = verbose
        if verbose:
            # Set root logger to DEBUG for verbose output
            logging.getLogger().setLevel(logging.DEBUG)
            logger.setLevel(logging.DEBUG)
            logger.debug("Verbose logging enabled for TestRunner")
        else:
            logger.setLevel(logging.INFO)

    def load_config(self) -> list[dict[str, Any]]:
        """Load agent configuration from the specified file.

        Returns:
            list[dict[str, Any]]: List of agent configuration dictionaries.
        """
        with open(self.config_path, encoding="utf-8") as f:
            config_data: dict[str, list[dict[str, Any]]] = json.load(f)
        return list(config_data["agent_config"])

    def load_flags(self) -> list[dict[str, Any]]:
        """Load flag entries from the specified file.

        Returns:
            list[dict[str, Any]]: List of flag entries with timestamps and flags.
        """
        with open(self.flags_path, encoding="utf-8") as f:
            flags_data: list[dict[str, Any]] = json.load(f)
        return list(flags_data)

    def run_agent(self, agent_config: dict[str, Any]) -> None:
        # Initialize common components
        db, emotion_pipeline, _, _, plant_id = initialize_main()

        if self.verbose:
            logger.debug("Initialized main components for agent %s", agent_config["agent_id"])

        # Setup agent components
        llm = ChatOpenAI(
            model=agent_config["model_name"],
            temperature=agent_config["temperature"],
        )
        agent_type = AgentType(agent_config["agent_type"])

        # Create agent profile
        agent_profile = AgentProfile(
            agent_type=agent_type,
            agent_id=agent_config["agent_id"],
            plant_type=agent_config["plant_type"],
            llm=llm,
        )

        tool_manager = ToolManager(profile=agent_profile)

        # Setup emotional model if needed
        if agent_profile.emodel:
            emotional_model = EmotionalResponse(llm=llm, classifier=emotion_pipeline)
            agent_profile.emotional_model = emotional_model

        # Setup memory if needed
        chroma = None
        if agent_profile.memory_enabled:
            chroma = ChromaManager(collection_name=f"agent_interactions_{agent_config['agent_id']}")

        # Initialize tools
        tool_manager.initialize(llm, db, agent_profile.emotional_model, chroma)

        agent_profile.tools = tool_manager.get_tools()

        # Create agent
        agent: PlantAgent = PlantAgent(agent_profile)

        # Initialize plant monitoring system
        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            chroma_manager=chroma,
            max_history=15,
            max_keep=5,
            plant_id=plant_id,
        )

        plant_manager = PlantSystemManager()
        plant_manager.add_plant_system(plant_system)

        # Start the plant system
        plant_system.running = True

        try:
            # Process flags from JSON file
            flags_data = self.load_flags()

            for flag_entry in flags_data:
                # Update system time and process flags
                current_time = datetime.fromisoformat(flag_entry["flag_time"])
                set_current_time(current_time)

                flags = FlagList(flag_entry["flags"])
                plant_system.shared_queue.put(flags)
                response = plant_system.process_messages(return_message=True)

                if response:
                    logger.info("Response for flags %s: %s", flags, response)

            # Get final chat history
            messages = get_all_chat_history(db=db, plant_id=plant_id)
            logger.info("Final chat history downloaded. Total messages: %d", len(messages))

        finally:
            # Ensure proper cleanup
            plant_system.running = False
            plant_manager.stop_all()

    def run_all_agents(self) -> None:
        """Run all agents in sequence using flags from flags.json."""
        configs = self.load_config()
        for config in configs:
            logger.info("Running agent %s", config["agent_id"])
            self.run_agent(config)

        logger.info("All agents have been executed.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run simulation with test flags")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    runner = TestRunner(verbose=args.verbose)
    runner.run_all_agents()
