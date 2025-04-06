"""TestRunner module.

Processes flags from flags.json file and uses timestamps for running simulations.
"""

from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any

from src.database import get_all_chat_history
from src.helpers import get_time, reset_time_override, set_current_time
from src.init import initialize_agent_from_config, initialize_main
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import FlagList
from src.utils.logging_config import get_component_logger


class TestRunner:
    """Run the simulation with the specified parameters.

    TestRunner: processes flags from flags.json file by adding them to the
    plant system's shared queue and then calling process_messages.
    """

    def __init__(
        self,
        config_path: Path,
        flags_path: Path,
        verbose: bool,
    ) -> None:
        self.config_path = config_path
        self.flags_path = flags_path
        self.verbose = verbose

        self.logger = get_component_logger(
            component="simulation",
            name="test_runner",
            tqdm_compatible=False,
            level=logging.DEBUG if verbose else logging.INFO,
        )
        if verbose:
            self.logger.debug("Verbose mode enabled for TestRunner")

        # Ensure we start with a clean time state
        reset_time_override()

    def load_config(self) -> list[dict[str, Any]]:
        """Load agent configuration from the specified file.

        Returns:
            list[dict[str, Any]]: List of agent configuration dictionaries.
        """
        with Path.open(self.config_path, encoding="utf-8") as f:
            config_data: dict[str, list[dict[str, Any]]] = json.load(f)
        return list(config_data["agent_config"])

    def load_flags(self) -> list[dict[str, Any]]:
        """Load flag entries from the specified file.

        Returns:
            list[dict[str, Any]]: List of flag entries with timestamps and flags.
        """
        with Path.open(self.flags_path, encoding="utf-8") as f:
            flags_data: list[dict[str, Any]] = json.load(f)
        return list(flags_data)

    def run_agent(self, agent_config: dict[str, Any]) -> None:
        """Uses the agent configuration to initialize and run a plant monitoring system.

        Args:
            agent_config (dict[str, Any]): Agent configuration dictionary.
        """
        # Initialize common components
        db, emotion_pipeline, _, _, plant_id = initialize_main(logger=self.logger)

        if self.verbose:
            self.logger.debug("Initialized main components for agent %s", agent_config["agent_id"])

        # Initialize agent and related components
        agent = initialize_agent_from_config(
            config=agent_config,
            db=db,
            emotion_pipeline=emotion_pipeline,
            plant_id=plant_id,
            logger=self.logger,
        )
        # Initialize plant monitoring system
        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            max_history=15,
            max_keep=5,
            verbose=self.verbose,
        )

        plant_manager = PlantSystemManager(verbose=self.verbose)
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

                # Verify time was correctly set
                actual_time = get_time()
                self.logger.debug("Time set to: %s (Verification: %s)", current_time.isoformat(), actual_time.isoformat())

                flags = FlagList(flag_entry["flags"])
                plant_system.shared_queue.put(flags)

                # Log before processing to ensure time is still correct
                self.logger.debug("Before processing flags, time is: %s", get_time().isoformat())

                response = plant_system.process_messages(
                    return_message=True,
                    save_to_file=True,
                    run_id=agent.profile.agent_type,
                )

                # Log after processing to check if time remains consistent
                self.logger.debug("After processing flags, time is: %s", get_time().isoformat())

                if response:
                    self.logger.info("Response for flags %s: %s", flags, response)

            # Get final chat history
            messages = get_all_chat_history(db=db, agent_id=agent.profile.agent_id)
            self.logger.info("Final chat history downloaded. Total messages: %d", len(messages))

        finally:
            # Ensure proper cleanup
            plant_system.running = False
            plant_manager.stop_all()
            # Reset time override to not affect other runs
            reset_time_override()

    def run_all_agents(self) -> None:
        """Run all agents in sequence using flags from flags.json."""
        configs = self.load_config()
        for config in configs:
            self.logger.info("Running agent %s", config["agent_id"])
            self.run_agent(config)
            # Reset time override between agent runs
            reset_time_override()

        self.logger.info("All agents have been executed.")
