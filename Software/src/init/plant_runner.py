"""Unified Plant Runner module for Plant Monitoring System.

This module consolidates functionality from regular_run.py, record.py,
and run_with_files.py into a single parameterized interface.
"""

from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Literal

from tqdm import tqdm

from src.errors import MQTTError
from src.init import (
    initialize_agent_from_config,
    initialize_app_and_services,
    initialize_main,
)
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import FlagInitialList, FlagList
from src.utils import get_time, reset_time_override, set_current_time
from src.utils.logging_config import get_component_logger


class PlantRunner:
    """Unified runner for plant monitoring system operations.

    This class consolidates functionality from regular_run.py, record.py, and
    run_with_files.py into a single interface with configurable parameters.

    Attributes:
        verbose: Whether to enable verbose logging
        run_mode: The operation mode ("live", "record", or "simulate")
        simulation_mode: Whether to run in simulation mode (dry run)
        output_dir: Directory for output files
        logger: Component logger for this runner
        plant_manager: Manager for plant monitoring systems
    """

    def __init__(
        self,
        *,
        verbose: bool = False,
        run_mode: Literal["live", "record", "simulate"] = "live",
        simulation_mode: bool = False,
        output_dir: str | None = None,
    ) -> None:
        """Initialize the PlantRunner.

        Args:
            verbose: Whether to enable verbose logging
            run_mode: The operation mode ("live", "record", or "simulate")
            simulation_mode: Whether to run in simulation mode (dry run)
            output_dir: Directory for output files
        """
        self.verbose = verbose
        self.run_mode = run_mode
        self.simulation_mode = simulation_mode
        self.output_dir = output_dir
        self.plant_manager = PlantSystemManager(verbose=verbose)

        # Initialize logger with appropriate component name based on run mode
        component = "system" if run_mode == "live" else "monitoring" if run_mode == "record" else "simulation"
        self.logger = get_component_logger(
            component=component,
            name=f"plant_runner_{run_mode}",
            level=logging.DEBUG if verbose else logging.INFO,
        )

        if verbose:
            self.logger.debug("Verbose logging enabled for %s mode", run_mode)

    def run_live_system(self) -> None:
        """Run the live plant monitoring system.

        This replaces the functionality from regular_run.py.
        """
        self.logger.info("Starting live system")

        try:
            # Initialize core components
            db, emotion_pipeline, mqtt_service, configs, plant_id = initialize_main(logger=self.logger)

            for config in configs:
                self.logger.info("Starting Plant Monitoring System for Agent ID: %s", config["agent_id"])

                # Initialize agent and related components
                agent = initialize_agent_from_config(
                    config=config,
                    db=db,
                    emotion_pipeline=emotion_pipeline,
                    plant_id=plant_id,
                    logger=self.logger,
                )

                # Setup monitoring system
                plant_system = PlantMonitoringSystem(
                    db=db,
                    agent=agent,
                    verbose=self.verbose,
                    output_dir=self.output_dir,
                )

                # Add to plant manager
                self.plant_manager.add_plant_system(plant_system=plant_system)

            # Initialize app and service threads
            mqtt_thread, api_thread = initialize_app_and_services(
                mqtt_service=mqtt_service,
                plant_manager=self.plant_manager,
                logger=self.logger,
            )

            self.plant_manager.start_all_systems()

            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                self.logger.info("Keyboard interrupt received. Stopping all systems.")
            finally:
                self.plant_manager.stop_all()
                if api_thread.is_alive():
                    api_thread.join()
                if mqtt_service and mqtt_thread:
                    mqtt_service.stop()
                    if mqtt_thread.is_alive():
                        mqtt_thread.join()

        except Exception:
            self.logger.exception("Error running live system")
            sys.exit(1)

    def run_recorder(self, duration: int) -> None:
        """Record agent behavior and plant monitoring for a specified duration.

        This replaces the functionality from record.py.

        Args:
            duration: Duration of the monitoring session in hours
        """
        self.logger.info("Starting recording session for %s hours", duration)

        try:
            if duration <= 0:
                self.logger.error("Invalid duration value: %s", duration)
                msg = "Duration must be a positive integer"
                raise ValueError(msg)

            self.logger.info("Initializing core components")

            # Initialize core components
            db, emotion_pipeline, mqtt_service, configs, plant_id = initialize_main(logger=self.logger)
            self.logger.info("Core components initialized")

            config = configs[0]

            # Initialize agent from config
            agent = initialize_agent_from_config(
                config=config,
                db=db,
                emotion_pipeline=emotion_pipeline,
                plant_id=plant_id,
                logger=self.logger,
            )

            plant_system = PlantMonitoringSystem(
                db=db,
                agent=agent,
                verbose=self.verbose,
                output_dir=self.output_dir,
            )
            # Setup monitoring system
            self.plant_manager.add_plant_system(plant_system=plant_system)

            # Initialize app and service threads
            mqtt_thread, api_thread = initialize_app_and_services(
                mqtt_service=mqtt_service,
                plant_manager=self.plant_manager,
                logger=self.logger,
            )

            # Calculate monitoring period
            end_time = datetime.now() + timedelta(hours=duration)
            start_time = datetime.now()
            self.logger.info("Monitoring session will last %s hours", duration)
            try:
                total_seconds = int((end_time - start_time).total_seconds())
                with tqdm(total=total_seconds, desc="Monitoring", unit="sec", unit_scale=True) as pbar:
                    self.logger.info("Starting monitoring session")
                    self.plant_manager.start_all_systems()
                    elapsed_seconds = 0
                    while datetime.now() < end_time:
                        current_time = datetime.now()
                        new_elapsed = int((current_time - start_time).total_seconds())

                        # Update the progress bar only when time has changed
                        if new_elapsed > elapsed_seconds:
                            pbar.update(new_elapsed - elapsed_seconds)
                            elapsed_seconds = new_elapsed

                        # Log time passed every 20 minutes (1200 seconds)
                        if elapsed_seconds % 1200 == 0 and elapsed_seconds > 0:
                            self.logger.info("Time passed %s", current_time - start_time)

                        time.sleep(1)

                self.logger.info("Monitoring period complete")

            except KeyboardInterrupt:
                self.logger.warning("Keyboard interrupt received - initiating graceful shutdown")
            finally:
                self.logger.info("Starting shutdown sequence")

                # Stop all systems with status tracking
                try:
                    self.plant_manager.stop_all_systems()
                    self.logger.info("All systems stopped successfully")
                except Exception:
                    self.logger.exception("Error stopping systems")

                thread_timeout = 10
                # Wait for threads to complete
                self.logger.info("Waiting for threads to complete")

                for thread, name in [(mqtt_thread, "MQTT"), (api_thread, "API")]:
                    if thread and thread.is_alive():
                        thread.join(timeout=thread_timeout)
                        if thread.is_alive():
                            self.logger.warning("%s thread did not terminate gracefully", name)
                        else:
                            self.logger.info("%s thread terminated", name)
                self.logger.info("Shutdown complete")

        except Exception:
            self.logger.exception("Error running recorder")
            sys.exit(1)

    def load_config(self, config_path: Path) -> list[dict[str, Any]]:
        """Load agent configuration from the specified file.

        Args:
            config_path: Path to the configuration file

        Returns:
            List of agent configuration dictionaries
        """
        try:
            with Path.open(config_path, encoding="utf-8") as f:
                config_data: dict[str, list[dict[str, Any]]] = json.load(f)
            return list(config_data["agent_config"])
        except FileNotFoundError:
            self.logger.exception("Config file not found: %s", config_path)
            # List available JSON files in the config directory
            parent_dir = config_path.parent
            available_files = list(parent_dir.glob("*.json"))
            if available_files:
                self.logger.info("Available JSON files in config directory: %s", [f.name for f in available_files])
            raise
        except json.JSONDecodeError:
            self.logger.exception("Invalid JSON in config file: %s", config_path)
            raise

    def load_flags(self, flags_path: Path) -> list[FlagInitialList]:
        """Load flag entries from the specified file.

        If the primary flags path fails, tries alternative filenames
        in the same directory.

        Args:
            flags_path: Path to the flags file

        Returns:
            List of flag entries with timestamps and flags

        Raises:
            FileNotFoundError: If no valid flags file can be found
        """
        # Log the path we're trying to use
        self.logger.debug("Attempting to load flags from: %s", flags_path)

        try:
            # Try the primary path first
            with Path.open(flags_path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError as err:
            # If the original path failed, try alternative filenames
            self.logger.warning("Could not find flags at: %s. Trying alternative filenames.", flags_path)

            # Create a list of alternative paths to try
            alt_paths = []
            parent_dir = flags_path.parent

            # Add alternative file names to try
            if flags_path.name == "finalized_flags.json":
                alt_paths.append(parent_dir / "flags.json")
            elif flags_path.name == "flags.json":
                alt_paths.append(parent_dir / "finalized_flags.json")

            # Try each alternative path
            for alt_path in alt_paths:
                self.logger.debug("Trying alternative path: %s", alt_path)
                try:
                    with Path.open(alt_path, encoding="utf-8") as f:
                        flags_data = json.load(f)
                        self.logger.info("Successfully loaded flags from alternative path: %s", alt_path)
                        return flags_data
                except FileNotFoundError:
                    continue

            # If we got here, none of the paths worked
            available_files = list(parent_dir.glob("*.json"))
            msg = f"""Could not find flags file. Tried: {flags_path}, and {alt_paths}.
            Available JSON files in directory:{[f.name for f in available_files]}"""
            self.logger.exception(msg=msg)
            raise FileNotFoundError(msg) from err

    def run_agent(self, agent_config: dict[str, Any]) -> None:
        """Uses the agent configuration to initialize and run a plant monitoring system.

        Args:
            agent_config: Agent configuration dictionary
        """
        # Initialize common components - skip MQTT for simulation
        db, emotion_pipeline, _, _, plant_id = initialize_main(
            logger=self.logger,
            dry_run=self.simulation_mode,
        )

        if self.verbose:
            self.logger.debug("Initialized main components for agent %s", agent_config["agent_id"])

        # Initialize agent and related components
        agent = initialize_agent_from_config(
            config=agent_config,
            db=db,
            emotion_pipeline=emotion_pipeline,
            plant_id=plant_id,
            logger=self.logger,
            simulation_mode=self.simulation_mode,
        )

        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            max_history=16,
            max_keep=6,
            verbose=self.verbose,
            simulation_mode=self.simulation_mode,
            output_dir=self.output_dir,
        )

        self.plant_manager.add_plant_system(plant_system)

        # Start the plant system
        plant_system.running = True

        try:
            # Process flags from JSON file
            flags_data = self.flags_data

            if not flags_data:
                self.logger.warning("No flags data available for processing")
                return

            for flag_entry in flags_data:
                flag_list: list[str] = list(flag_entry["flags"])
                # Update system time and process flags
                set_current_time(new_time=datetime.fromisoformat(flag_entry["flag_time"]))
                flags = FlagList(flag_list)
                # Add flags to the queue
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

                if response:
                    self.logger.info("Response for flags %s: %s", flags, response)

        finally:
            self.plant_manager.stop_all()
            reset_time_override()

    def run_simulation(
        self,
        config_path: Path,
        flags_path: Path,
        agent_id: int | None = None,
        mode: Literal["sequential", "concurrent", "flags-concurrent"] = "sequential",
        duration: int = 60,
    ) -> None:
        """Run simulation with the provided parameters.

        This replaces the functionality from run_with_files.py TestRunner.

        Args:
            config_path: Path to agent configuration file
            flags_path: Path to flags file
            agent_id: Specific agent ID to run (default: None, runs all agents)
            mode: Execution mode (default: "sequential")
            duration: Duration for concurrent execution modes in seconds (default: 60)
        """
        self.logger.info("Starting simulation with mode: %s", mode)

        try:
            # Load configurations
            configs = self.load_config(config_path)
            self.flags_data = self.load_flags(flags_path)

            if agent_id:
                # If a specific agent ID is provided, run only that agent
                self.logger.info("Running simulation for specific agent ID: %s", agent_id)
                target_config = next((config for config in configs if config["agent_id"] == agent_id), None)

                if target_config:
                    self.run_agent(target_config)
                else:
                    self.logger.error("Agent ID %s not found in config file", agent_id)
                    sys.exit(1)
                return

            # Run according to the specified mode
            if mode == "concurrent":
                self.logger.info("Running all agents concurrently for %d seconds", duration)
                self.setup_all_agents_for_concurrent_run(configs)
                self.plant_manager.run_all_agents_concurrently(duration=duration)
            elif mode == "flags-concurrent":
                self.logger.info("Processing all flags concurrently for all agents")
                self.setup_all_agents_for_concurrent_run(configs)
                self.plant_manager.process_flags_concurrently(
                    flags_data=self.flags_data,
                    run_simulation=self.simulation_mode,
                )
            else:
                self.logger.info("Running all agents sequentially")
                for config in configs:
                    self.logger.info("Processing agent %s", config["agent_id"])
                    self.run_agent(config)

        except FileNotFoundError:
            self.logger.exception("File not found")
            sys.exit(1)
        except json.JSONDecodeError:
            self.logger.exception("Invalid JSON file")
            sys.exit(1)
        except Exception:
            self.logger.exception("Error running simulation")
            sys.exit(1)
        finally:
            # Ensure we reset any time overrides
            reset_time_override()

    def setup_all_agents_for_concurrent_run(self, configs: list[dict[str, Any]]) -> None:
        """Initialize all agents from configuration and prepare them for concurrent execution.

        Args:
            configs: List of agent configurations
        """
        self.logger.info("Setting up %d agents for concurrent execution", len(configs))

        # Shared components can be initialized once
        db, emotion_pipeline, mqtt_service, _, plant_id = initialize_main(logger=self.logger, dry_run=self.simulation_mode)

        # Start the MQTT service in a separate thread
        if mqtt_service:
            mqtt_thread = threading.Thread(target=mqtt_service.start, daemon=True)
            mqtt_thread.start()
            self.logger.info("MQTT service thread started")

        elif not mqtt_service and not self.simulation_mode:
            msg = "MQTT service is not available for normal run"
            raise MQTTError(msg, "happened during initialization of the MQTT service")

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
                    simulation_mode=self.simulation_mode,
                )

                # Create plant monitoring system for the agent
                plant_system = PlantMonitoringSystem(
                    db=db,
                    agent=agent,
                    max_history=15,
                    max_keep=5,
                    verbose=self.verbose,
                    simulation_mode=self.simulation_mode,
                    output_dir=self.output_dir,
                )

                # Add the plant system to the manager
                self.plant_manager.add_plant_system(plant_system)
                self.logger.debug("Agent %s added to plant manager", agent_id)

            except Exception:
                self.logger.exception("Failed to initialize agent %s", agent_id)

        self.logger.info(
            "Successfully set up %d agents for concurrent execution",
            len(self.plant_manager.plant_systems),
        )

    def _stop_service_thread(self, thread: threading.Thread, name: str) -> None:
        """Stop a service thread if it's alive.

        Args:
            thread: The thread to stop
            name: The name of the service thread
        """
        if thread.is_alive():
            self.logger.info("Stopping service thread: %s", name)
            thread.join(timeout=10)
            if thread.is_alive():
                self.logger.warning("Service thread %s did not terminate gracefully", name)
            else:
                self.logger.info("Service thread %s terminated", name)
