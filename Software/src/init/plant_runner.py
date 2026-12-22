"""Unified Plant Runner module for Plant Monitoring System.

This module consolidates functionality from regular_run.py, record.py,
and run_with_files.py into a single parameterized interface.
"""

from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import re
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Final, Literal

from tqdm import tqdm

from src.agent.tools import pin_simulated_flags
from src.errors import MQTTError
from src.init import (
    initialize_agent_from_config,
    initialize_app_and_services,
    initialize_main,
)
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import FlagInitialList, FlagList
from src.utils import ensure_timezone_aware, get_time, reset_time_override, set_current_time
from src.utils.logging_config import get_component_logger

if TYPE_CHECKING:
    from src.database import MQTTService

    from .main_initialization import InitializedServices

type SimulationMode = Literal["sequential", "concurrent", "flags-concurrent"]

RUN_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
SENSOR_WARMUP_SECONDS: Final[int] = 180


def default_run_name(flags_path: Path) -> str:
    """Name a run after its flags file: "good" and "bad" for the two standard files, else the file name."""
    standard_names = {"finalized_flags": "good", "finalized_flags_bad": "bad"}
    return standard_names.get(flags_path.stem) or re.sub(r"[^A-Za-z0-9-]+", "_", flags_path.stem).strip("_-")


class PlantRunner:
    """Unified runner for plant monitoring system operations.

    This class consolidates functionality from regular_run.py, record.py, and
    run_with_files.py into a single interface with configurable parameters.

    Attributes:
        verbose: Whether to enable verbose logging
        run_mode: The operation mode ("live", "record", or "simulate")
        simulation_mode: Whether to run in simulation mode (dry run)
        logger: Component logger for this runner
        plant_manager: Manager for plant monitoring systems
    """

    def __init__(
        self,
        *,
        verbose: bool = False,
        dry_run: bool = False,
    ) -> None:
        """Initialize the PlantRunner.

        Args:
            verbose: Whether to enable verbose logging
            dry_run: Whether to run in simulation mode (dry run)
        """
        self.verbose = verbose
        self.dry_run = dry_run
        self.plant_manager = PlantSystemManager(verbose=verbose)

        # Initialize logger with appropriate component name based on run mode
        self.logger = get_component_logger(
            component="plant_runner",
            name="runner",
            level=logging.DEBUG if verbose else logging.INFO,
        )

        if verbose:
            self.logger.debug("Verbose logging enabled for plant runner")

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
                    simulation_mode=self.dry_run,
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
        """Load flag entries from the specified file, and only from that file.

        Args:
            flags_path: Path to the flags file

        Returns:
            List of flag entries with timestamps and flags

        Raises:
            FileNotFoundError: If the file does not exist
            ValueError: If the file has no entries
        """
        self.logger.debug("Loading flags from: %s", flags_path)
        try:
            with Path.open(flags_path, encoding="utf-8") as f:
                flags_data: list[FlagInitialList] = json.load(f)
        except FileNotFoundError as err:
            available_files = [f.name for f in flags_path.parent.glob("*.json")]
            msg = f"Could not find flags file {flags_path}. Available JSON files in that directory: {available_files}"
            raise FileNotFoundError(msg) from err

        if not flags_data:
            msg = f"No flag entries in {flags_path}"
            raise ValueError(msg)
        return flags_data

    def run_simulation(
        self,
        config_path: Path,
        flags_path: Path,
        agent_id: int | None = None,
        mode: SimulationMode = "sequential",
        duration: int = 60,
        *,
        run_name: str | None = None,
        repeat: int = 1,
    ) -> None:
        """Run simulation with the provided parameters.

        Every repeat builds its agents again and gets its own label, which names its result files
        and its memory collection, so runs never share mood, history, memory or results.

        Args:
            config_path: Path to agent configuration file
            flags_path: Path to flags file
            agent_id: Specific agent ID to run (default: None, runs all agents)
            mode: Execution mode (default: "sequential")
            duration: Duration for concurrent execution modes in seconds (default: 60)
            run_name: Name of the run (default: None, derived from the flags file)
            repeat: How many times to run (default: 1)

        Raises:
            ValueError: If the run name has characters other than letters, digits, - and _
        """
        name = default_run_name(flags_path) if run_name is None else run_name
        if not RUN_NAME_PATTERN.fullmatch(name):
            msg = f"Invalid run name {name!r}: use letters, digits, - and _, starting with a letter or digit"
            raise ValueError(msg)

        self.logger.info("Starting simulation '%s' with mode: %s", name, mode)

        try:
            configs = self.load_config(config_path)
            flags_data = self.load_flags(flags_path)

            if agent_id is not None:
                configs = [config for config in configs if config["agent_id"] == agent_id]
                if not configs:
                    self.logger.error("Agent ID %s not found in config file", agent_id)
                    sys.exit(1)
                # A single agent always replays the flags
                mode = "sequential"

            # Loaded once: the classifier is slow to load and holds no state of a run
            services = initialize_main(logger=self.logger, dry_run=self.dry_run)
            if mode != "sequential":
                self._start_simulation_mqtt(services[2])
            if mode == "flags-concurrent" and not self.dry_run:
                self.logger.info("Waiting %d seconds for sensor information in the database", SENSOR_WARMUP_SECONDS)
                time.sleep(SENSOR_WARMUP_SECONDS)

            started = get_time().strftime("%Y%m%d-%H%M%S-%f")
            for number in range(1, repeat + 1):
                run_label = f"{name}_{started}_r{number}"
                self.logger.info("Run %d/%d, results are saved as data_%s_<agent type>.json", number, repeat, run_label)

                if mode == "concurrent":
                    self._build_systems(configs, services, flags_path, run_label, max_history=15, max_keep=5)
                    self.plant_manager.run_all_agents_concurrently(duration=duration)
                elif mode == "flags-concurrent":
                    self._run_replay(configs, services, flags_data, flags_path, run_label, max_history=15, max_keep=5)
                else:
                    for config in configs:
                        self._run_replay([config], services, flags_data, flags_path, run_label, max_history=16, max_keep=6)

        except KeyboardInterrupt:
            self.logger.warning("Keyboard interrupt received. Simulation stopped.")
        except FileNotFoundError:
            self.logger.exception("File not found")
            sys.exit(1)
        except json.JSONDecodeError:
            self.logger.exception("Invalid JSON file")
            sys.exit(1)
        except Exception:
            self.logger.exception("Error running simulation")
            sys.exit(1)

    def _start_simulation_mqtt(self, mqtt_service: "MQTTService | None") -> None:
        """Start the MQTT service in its own thread, which a run with real sensors needs."""
        if mqtt_service:
            threading.Thread(target=mqtt_service.start, daemon=True).start()
            self.logger.info("MQTT service thread started")
        elif not self.dry_run:
            msg = "MQTT service is not available for normal run"
            raise MQTTError(msg, "happened during initialization of the MQTT service")

    def _build_systems(
        self,
        configs: list[dict[str, Any]],
        services: "InitializedServices",
        flags_path: Path,
        run_label: str,
        *,
        max_history: int,
        max_keep: int,
    ) -> list[PlantMonitoringSystem]:
        """Create new agents for a run and register them with the plant manager.

        Args:
            configs: Agent configurations
            services: Shared components from initialize_main
            flags_path: Flags file of the run, which the simulated sensors follow
            run_label: Label of the run
            max_history: Number of messages that triggers a summary
            max_keep: Number of messages kept after a summary

        Returns:
            list[PlantMonitoringSystem]: One system per configuration, with a fresh mood, history and memory
        """
        db, emotion_pipeline, _, _, plant_id = services
        systems = []
        for config in configs:
            agent = initialize_agent_from_config(
                config=config,
                db=db,
                emotion_pipeline=emotion_pipeline,
                plant_id=plant_id,
                logger=self.logger,
                simulation_mode=self.dry_run,
                flags_path=flags_path,
                run_label=run_label,
            )
            plant_system = PlantMonitoringSystem(
                db=db,
                agent=agent,
                verbose=self.verbose,
                simulation_mode=self.dry_run,
                max_history=max_history,
                max_keep=max_keep,
            )
            self.plant_manager.add_plant_system(plant_system)
            systems.append(plant_system)
        return systems

    def _run_replay(
        self,
        configs: list[dict[str, Any]],
        services: "InitializedServices",
        flags_data: list[FlagInitialList],
        flags_path: Path,
        run_label: str,
        *,
        max_history: int,
        max_keep: int,
    ) -> None:
        """Build the agents and give them every event of the flags file, in file order.

        Args:
            configs: Agent configurations; each event goes to all of them before the next event
            services: Shared components from initialize_main
            flags_data: Entries of the flags file
            flags_path: The flags file itself
            run_label: Label of the run
            max_history: Number of messages that triggers a summary
            max_keep: Number of messages kept after a summary
        """
        events = [(ensure_timezone_aware(datetime.fromisoformat(entry["flag_time"])), list(entry["flags"])) for entry in flags_data]
        try:
            # The emotional model stores its start time, so the simulated time must be set before it is built
            set_current_time(events[0][0])
            systems = self._build_systems(configs, services, flags_path, run_label, max_history=max_history, max_keep=max_keep)
            for plant_system in systems:
                plant_system.running = True

            for event_time, flags in events:
                for plant_system in systems:
                    # Set again for each agent: the clock ran on while the previous one answered
                    set_current_time(event_time)
                    pin_simulated_flags(plant_system.agent.profile.tools, flag_time=event_time, flags=flags)
                    plant_system.shared_queue.put(FlagList(list(flags)))
                    response = plant_system.process_messages(
                        return_message=True,
                        save_to_file=True,
                        run_id=f"{run_label}_{plant_system.agent.profile.agent_type}",
                    )
                    self.logger.info("Response for flags %s: %s", flags, response)
        finally:
            self.plant_manager.stop_all()
            reset_time_override()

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
