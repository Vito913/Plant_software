"""Manages multiple PlantMonitoringSystem instances."""

from collections.abc import Sequence
from datetime import datetime
import logging
import threading
import time
from typing import Any

from tqdm import tqdm

from src.helpers import set_current_time
from src.used_types import FlagList, PlantInfo
from src.utils.logging_config import get_component_logger

from .plant_monitoring_system import PlantMonitoringSystem

type PlantSystems = dict[int, PlantMonitoringSystem]
type Threads = dict[int, threading.Thread]
type FlagEntry = dict[str, Any]


class PlantSystemManager:
    """Manages multiple PlantMonitoringSystem instances."""

    def __init__(self, verbose: bool) -> None:
        self.logger = get_component_logger(
            component="monitor",
            name="manager",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.logger.info("Initializing Plant System Manager")
        self.plant_systems: PlantSystems = {}
        self.threads: Threads = {}
        self.logger.debug("Plant System Manager initialized")

    def add_plant_system(self, plant_system: PlantMonitoringSystem) -> None:
        """Add a PlantMonitoringSystem to the manager."""
        agent_id = plant_system.agent.profile.agent_id
        self.plant_systems[agent_id] = plant_system
        self.logger.info("Added PlantMonitoringSystem")

    def get_all_systems(self) -> list[PlantInfo]:
        """Get all PlantMonitoringSystem instances."""
        systems = []
        self.logger.debug("Getting all plant systems")

        for agent_id, plant_system in self.plant_systems.items():
            info: PlantInfo = {
                "agent_id": agent_id,
                "agent_type": plant_system.agent.profile.agent_type.value,
                "plant_type": plant_system.agent.profile.plant_type,
            }
            systems.append(info)

        if not systems:
            msg = "No PlantMonitoringSystem instances found."
            self.logger.warning(msg)
            raise ValueError(msg)

        self.logger.debug("Retrieved all plant systems")
        return systems

    def get_plant_system(self, agent_id: int) -> PlantMonitoringSystem:
        """Get the PlantMonitoringSystem for the given agent ID."""
        self.logger.debug("Retrieving plant system")

        plant_system = self.plant_systems.get(agent_id)
        if plant_system is None:
            msg = f"No PlantMonitoringSystem found for Agent ID: {agent_id}"
            self.logger.error(msg)
            raise ValueError(msg)

        self.logger.debug("Retrieved plant system")
        return plant_system

    def start_system(self, agent_id: int) -> None:
        """Start the PlantMonitoringSystem for the given agent ID."""
        self.logger.info("Starting plant system")

        plant_system = self.get_plant_system(agent_id)
        if agent_id in self.threads and self.threads[agent_id].is_alive():
            self.logger.warning("System is already running")
            return

        # Set running flag before starting thread
        plant_system.running = True

        # Create and start thread
        thread = threading.Thread(target=plant_system.run, name=f"PlantThread-{agent_id}", daemon=True)
        # Store thread before starting it
        self.threads[agent_id] = thread

        self.logger.debug("Starting plant system thread")

        thread.start()
        time.sleep(1)

        if not thread.is_alive():
            del self.threads[agent_id]
            plant_system.running = False
            self.logger.error("Thread failed to start")
            msg = f"Thread failed to start for Agent ID {agent_id}"
            raise RuntimeError(msg)

        self.logger.info("Plant system started successfully")

    def stop_system(self, agent_id: int) -> None:
        """Stop the PlantMonitoringSystem for the given agent ID."""
        self.logger.info("Stopping plant system")

        plant_system = self.get_plant_system(agent_id)
        if agent_id in self.threads:
            thread = self.threads[agent_id]
            self.logger.debug("Stopping thread %s", thread)

            plant_system.running = False
            self.threads[agent_id].join(timeout=5.0)

            # Check if thread stopped
            if self.threads[agent_id].is_alive():
                self.logger.warning("Thread did not stop within timeout period")
            else:
                self.logger.info("Thread stopped successfully")

            del self.threads[agent_id]
        else:
            self.logger.warning("System is not running")

    def start_all_systems(self) -> None:
        """Start all PlantMonitoringSystem instances."""
        self.logger.info("Starting all plant systems")

        started_count = 0
        failed_count = 0

        for agent_id in list(self.plant_systems.keys()):
            try:
                self.start_system(agent_id)
                started_count += 1
            except Exception:
                failed_count += 1
                self.logger.exception("Failed to start system")

        self.logger.info("Completed starting all systems")

    def stop_all_systems(self) -> None:
        """Stop all PlantMonitoringSystem instances."""
        self.logger.info("Stopping all plant systems")

        stopped_count = 0

        for agent_id in list(self.threads.keys()):
            try:
                self.stop_system(agent_id)
                stopped_count += 1
            except Exception:
                self.logger.exception("Error stopping system")

        self.logger.info("Completed stopping all systems. Stopped count: %d", stopped_count)

    def get_status(self, agent_id: int) -> str:
        """Get the status of the PlantMonitoringSystem for the given agent ID."""
        self.logger.debug("Checking system status")

        if agent_id in self.threads and self.threads[agent_id].is_alive():
            status = "running"
        elif agent_id in self.plant_systems:
            status = "stopped"
        else:
            status = "not found"

        self.logger.debug("System status: %s", status)

        return status

    def stop_all(self) -> None:
        """Stop all PlantMonitoringSystem instances."""
        self.logger.info("Stopping all plant systems (emergency stop)")

        for _, system in enumerate(self.plant_systems.values()):
            system.running = False

        self.logger.info("Emergency stop complete for all systems")

    def run_all_agents_concurrently(self, duration: int) -> None:
        """Run all agents concurrently with a progress bar.

        Args:
            duration: Duration of the monitoring session in seconds.
        """
        self.logger.info("Starting all agents concurrently")

        # Start all systems
        self.start_all_systems()

        try:
            with tqdm(total=duration, desc="Running Agents", unit="sec", unit_scale=True) as pbar:
                elapsed_time = 0
                while elapsed_time < duration:
                    time.sleep(1)
                    elapsed_time += 1
                    pbar.update(1)
        except KeyboardInterrupt:
            self.logger.warning("Keyboard interrupt received. Stopping all systems.")
        finally:
            self.logger.info("Stopping all agents.")
            self.stop_all_systems()
            self.logger.info("All agents stopped.")

    def process_flags_concurrently(self, flags_data: Sequence[FlagEntry]) -> None:
        """Process flags for all agents concurrently.

        This method processes each flag entry for all agents in parallel and displays
        a progress bar showing the processing status based on completed flags.

        Args:
            flags_data: List of flag entries with timestamps and flags.
        """
        if not flags_data:
            self.logger.warning("No flags provided for processing.")
            return

        total_flags = len(flags_data)
        total_agents = len(self.plant_systems)

        self.logger.info(
            "Processing %d flags for %d agents concurrently (total operations: %d)",
            total_flags,
            total_agents,
            total_flags,
        )

        # Start all systems
        self.start_all_systems()
        # Sleep for 3 minutes to allow sensor information be added to the database
        time.sleep(180)
        pbar = None
        try:
            # Create a progress bar showing flags processed out of total
            with tqdm(
                total=total_flags,
                desc="Processing Flags",
                unit="flag",
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} flags [{elapsed}<{remaining}, {rate_fmt}]",
            ) as pbar:
                # Process each flag entry for all agents concurrently
                for flag_index, flag_entry in enumerate(flags_data):
                    # Update system time
                    current_time = datetime.fromisoformat(flag_entry["flag_time"])
                    set_current_time(current_time)

                    flags = FlagList(flag_entry["flags"])
                    self.logger.debug(
                        "Processing flag %d/%d: %s at time: %s",
                        flag_index + 1,
                        total_flags,
                        flags,
                        current_time.isoformat(),
                    )

                    # Add flags to each plant system's queue and process messages
                    for agent_id, plant_system in self.plant_systems.items():
                        plant_system.shared_queue.put(flags)

                        # Process messages for this plant system
                        response = plant_system.process_messages(
                            return_message=True,
                            save_to_file=True,
                            run_id=plant_system.agent.profile.agent_type,
                        )

                        if response and self.logger.level <= logging.DEBUG:
                            truncated_response = response[:50] + "..." if len(response) > 50 else response
                            self.logger.debug(
                                "Agent %d response to flag %d/%d: %s",
                                agent_id,
                                flag_index + 1,
                                total_flags,
                                truncated_response,
                            )

                    # Update progress bar after all agents have processed this flag
                    pbar.update(1)

                    # Calculate and display ETA based on completion percentage
                    completion_percentage = (flag_index + 1) / total_flags * 100
                    if flag_index > 0 and flag_index % 10 == 0:
                        self.logger.info(
                            "Progress: %.1f%% complete (%d/%d flags processed)",
                            completion_percentage,
                            flag_index + 1,
                            total_flags,
                        )
        except KeyboardInterrupt:
            self.logger.warning("Keyboard interrupt received. Stopping all agents.")
        finally:
            self.logger.info("Stopping all agents after flag processing.")
            self.stop_all_systems()
            processed_flags = pbar.n if pbar is not None else 0
            self.logger.info(
                "All agents stopped. Processed %d/%d flags.",
                min(processed_flags, total_flags),
                total_flags,
            )
