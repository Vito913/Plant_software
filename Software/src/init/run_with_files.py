"""TestRunner module.

Processes flags from flags.json file and uses timestamps for running simulations.
"""

from datetime import datetime
import json
import logging
from pathlib import Path
import time
from typing import Any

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

        If the primary flags path fails, tries alternative filenames
        in the same directory.

        Returns:
            list[dict[str, Any]]: List of flag entries with timestamps and flags.

        Raises:
            FileNotFoundError: If no valid flags file can be found.
        """
        # Log the path we're trying to use
        self.logger.debug("Attempting to load flags from: %s", self.flags_path)

        try:
            # Try the primary path first
            with Path.open(self.flags_path, encoding="utf-8") as f:
                flags_data: list[dict[str, Any]] = json.load(f)
                return list(flags_data)
        except FileNotFoundError as err:
            # If the original path failed, try alternative filenames
            self.logger.warning("Could not find flags at: %s. Trying alternative filenames.", self.flags_path)

            # Create a list of alternative paths to try
            alt_paths = []
            parent_dir = self.flags_path.parent

            # Add alternative file names to try
            if self.flags_path.name == "finalized_flags.json":
                alt_paths.append(parent_dir / "flags.json")
            elif self.flags_path.name == "flags.json":
                alt_paths.append(parent_dir / "finalized_flags.json")

            # Try each alternative path
            for alt_path in alt_paths:
                self.logger.debug("Trying alternative path: %s", alt_path)
                try:
                    with Path.open(alt_path, encoding="utf-8") as f:
                        flags_data = json.load(f)
                        self.logger.info("Successfully loaded flags from alternative path: %s", alt_path)
                        return list(flags_data)
                except FileNotFoundError:
                    continue

            # If we got here, none of the paths worked
            available_files = list(parent_dir.glob("*.json"))
            msg = f"""Could not find flags file. Tried: {self.flags_path}, and {alt_paths}.
            Available JSON files in directory:{[f.name for f in available_files]}"""
            self.logger.exception(msg=msg)
            raise FileNotFoundError(msg) from err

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
            max_history=16,
            max_keep=6,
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
                self.logger.debug(
                    "Time set to: %s (Verification: %s)",
                    current_time.isoformat(),
                    actual_time.isoformat(),
                )

                flags = FlagList(flag_entry["flags"])
                plant_system.shared_queue.put(flags)

                # Log before processing to ensure time is still correct
                self.logger.debug(
                    "Before processing flags, time is: %s",
                    get_time().isoformat(),
                )

                response = plant_system.process_messages(
                    return_message=True,
                    save_to_file=True,
                    run_id=agent.profile.agent_type,
                )

                # Log after processing to check if time remains consistent
                self.logger.debug(
                    "After processing flags, time is: %s",
                    get_time().isoformat(),
                )

                if response:
                    self.logger.info("Response for flags %s: %s", flags, response)

        finally:
            plant_manager.stop_all()
            reset_time_override()

    def run_all_agents(self) -> None:
        """Run all agents in sequence using flags from flags.json."""
        configs = self.load_config()
        for config in configs:
            self.logger.info("Running agent %s", config["agent_id"])
            self.run_agent(config)
        self.logger.info("All agents have been executed.")

    def setup_all_agents_for_concurrent_run(self) -> PlantSystemManager:
        """Initialize all agents from configuration and prepare them for concurrent execution.

        Returns:
            PlantSystemManager: A manager with all plant systems ready to run.
        """
        configs = self.load_config()
        self.logger.info("Setting up %d agents for concurrent execution", len(configs))

        # Initialize a single plant system manager for all agents
        plant_manager = PlantSystemManager(verbose=self.verbose)

        # Shared components can be initialized once
        db, emotion_pipeline, _, _, plant_id = initialize_main(logger=self.logger)

        # Initialize all agents and add them to the manager
        for config in configs:
            agent_id = config["agent_id"]
            self.logger.info("Initializing agent %s of type %s", agent_id, config["agent_type"])

            try:
                # Initialize agent from config
                agent = initialize_agent_from_config(
                    config=config,
                    db=db,
                    emotion_pipeline=emotion_pipeline,
                    plant_id=plant_id,
                    logger=self.logger,
                )

                # Create plant monitoring system for the agent
                plant_system = PlantMonitoringSystem(
                    db=db,
                    agent=agent,
                    max_history=15,
                    max_keep=5,
                    verbose=self.verbose,
                )

                # Add the plant system to the manager
                plant_manager.add_plant_system(plant_system)
                self.logger.debug("Agent %s added to plant manager", agent_id)

            except Exception:
                self.logger.exception("Failed to initialize agent %s", agent_id)

        self.logger.info("Successfully set up %d agents for concurrent execution", len(plant_manager.plant_systems))
        return plant_manager

    def run_all_agents_concurrently(self, duration: int = 60) -> None:
        """Run all agents concurrently using PlantSystemManager.

        This method initializes all agents from the config file, sets them up
        in a PlantSystemManager, and runs them concurrently with a progress bar.

        Args:
            duration: Duration of the monitoring session in seconds.
        """
        self.logger.info("Starting concurrent execution of all agents")

        try:
            # Set up all agents in a plant manager
            plant_manager = self.setup_all_agents_for_concurrent_run()

            # Get the count of successfully initialized agents
            agent_count = len(plant_manager.plant_systems)
            self.logger.info("Running %d agents concurrently for %d seconds", agent_count, duration)

            if agent_count == 0:
                self.logger.error("No agents were successfully initialized. Aborting execution.")
                return
            time.sleep(20)
            # Run the concurrent execution with a progress bar
            plant_manager.run_all_agents_concurrently(duration=duration)

            self.logger.info("Concurrent execution of all agents completed")

        except Exception:
            self.logger.exception("Error during concurrent execution")
        finally:
            # Ensure we reset the time override
            reset_time_override()

    def process_flags_concurrently(self) -> None:
        """Process flags from the flags.json file for all agents concurrently.

        This method initializes all agents, loads flags, and processes them for all agents
        in parallel until all flags are processed. Progress tracking is based on completed
        flags rather than time duration.
        """
        self.logger.info("Processing flags concurrently for all agents")

        try:
            # Set up all agents in a plant manager
            plant_manager = self.setup_all_agents_for_concurrent_run()

            # Get the count of successfully initialized agents
            agent_count = len(plant_manager.plant_systems)
            if agent_count == 0:
                self.logger.error("No agents were successfully initialized. Aborting execution.")
                return

            # wait for the database to catch up
            time.sleep(20)

            self.logger.info("Processing flags for %d agents concurrently", agent_count)
            # Load flags from JSON file
            flags_data = self.load_flags()
            if not flags_data:
                self.logger.warning("No flags found in the flags file. Nothing to process.")
                return

            # Log flags loading information
            self.logger.info("Loaded %d flags from %s", len(flags_data), self.flags_path)

            # Use the PlantSystemManager to process all flags concurrently
            plant_manager.process_flags_concurrently(flags_data)

            self.logger.info("All flags have been processed for all agents")

        except Exception:
            self.logger.exception("Error during concurrent flag processing")
        finally:
            # Ensure we reset the time override
            reset_time_override()
            self.logger.info("Concurrent flag processing completed")
