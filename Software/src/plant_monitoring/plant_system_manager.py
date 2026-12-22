"""Manages multiple PlantMonitoringSystem instances."""

import logging
import threading
import time

from src.used_types import PlantInfo
from src.utils.logging_config import get_component_logger

from .plant_monitoring_system import PlantMonitoringSystem

type PlantSystems = dict[int, PlantMonitoringSystem]
type Threads = dict[int, threading.Thread]

STOP_TIMEOUT = 5.0  # seconds to wait for a system to finish what it is doing


class PlantSystemManager:
    """Manages multiple PlantMonitoringSystem instances."""

    def __init__(self, verbose: bool) -> None:
        self.logger = get_component_logger(
            component="monitor",
            name="manager",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.verbose = verbose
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
            self.threads[agent_id].join(timeout=STOP_TIMEOUT)

            # Check if thread stopped
            if self.threads[agent_id].is_alive():
                # Kept, so that a second run cannot start beside this one
                self.logger.warning("Thread did not stop within timeout period")
                return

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
            elapsed_time = 0
            while elapsed_time < duration:
                time.sleep(1)
                elapsed_time += 1
        except KeyboardInterrupt:
            self.logger.warning("Keyboard interrupt received. Stopping all systems.")
        finally:
            self.logger.info("Stopping all agents.")
            self.stop_all_systems()
            self.logger.info("All agents stopped.")
