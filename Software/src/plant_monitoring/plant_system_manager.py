"""Manages multiple PlantMonitoringSystem instances."""

import logging
import threading
import time

from logging_config import get_component_logger
from used_types import PlantInfo

from .plant_monitoring_system import PlantMonitoringSystem

type PlantSystems = dict[int, PlantMonitoringSystem]
type Threads = dict[int, threading.Thread]


class PlantSystemManager:
    """Manages multiple PlantMonitoringSystem instances."""

    def __init__(self) -> None:
        self.logger = get_component_logger("agent", "workflow", level=logging.INFO)
        self.plant_systems: PlantSystems = {}
        self.threads: Threads = {}

    def add_plant_system(self, plant_system: PlantMonitoringSystem) -> None:
        """Add a PlantMonitoringSystem to the manager."""
        agent_id = plant_system.agent.agent_id
        self.plant_systems[agent_id] = plant_system
        self.logger.info("Added PlantMonitoringSystem for Agent ID: %d", agent_id)

    def get_all_systems(self) -> list[PlantInfo]:
        """Get all PlantMonitoringSystem instances."""
        systems = []
        for agent_id in self.plant_systems:
            plant_system = self.plant_systems[agent_id]
            info: PlantInfo = {
                "agent_id": agent_id,
                "agent_type": plant_system.agent_type.value,
                "plant_type": plant_system.agent.profile.plant_type,
            }

            systems.append(info)
        if not systems:
            self.logger.warning("No PlantMonitoringSystems found.")
        return systems

    def get_plant_system(self, agent_id: int) -> PlantMonitoringSystem:
        """Get the PlantMonitoringSystem for the given agent ID."""
        plant_system = self.plant_systems.get(agent_id)
        if plant_system is None:
            raise ValueError(f"No PlantMonitoringSystem found for Agent ID: {agent_id}")
        return plant_system

    def start_system(self, agent_id: int) -> None:
        """Start the PlantMonitoringSystem for the given agent ID."""
        plant_system = self.get_plant_system(agent_id)
        if agent_id in self.threads and self.threads[agent_id].is_alive():
            self.logger.warning("System for Agent ID %d is already running.", agent_id)
            return

        # Set running flag before starting thread
        plant_system.running = True

        # Create and start thread
        thread = threading.Thread(
            target=plant_system.run, name=f"PlantThread-{agent_id}", daemon=True
        )
        # Store thread before starting it
        self.threads[agent_id] = thread
        thread.start()

        # Give thread time to initialize
        time.sleep(1)

        if not thread.is_alive():
            del self.threads[agent_id]
            plant_system.running = False
            raise RuntimeError(f"Thread failed to start for Agent ID {agent_id}")

        self.logger.info("Started PlantMonitoringSystem for Agent ID: %d", agent_id)

    def stop_system(self, agent_id: int) -> None:
        """Stop the PlantMonitoringSystem for the given agent ID."""
        plant_system = self.get_plant_system(agent_id)
        if agent_id in self.threads:
            plant_system.running = False
            self.threads[agent_id].join()
            del self.threads[agent_id]
            self.logger.info("Stopped PlantMonitoringSystem for Agent ID: %d", agent_id)
        else:
            self.logger.warning("System for Agent ID %d is not running.", agent_id)

    def start_all_systems(self) -> None:
        """Start all PlantMonitoringSystem instances."""
        for agent_id in self.plant_systems:
            self.start_system(agent_id)

    def stop_all_systems(self) -> None:
        """Stop all PlantMonitoringSystem instances."""
        for agent_id in list(self.threads.keys()):
            self.stop_system(agent_id)

    def get_status(self, agent_id: int) -> str:
        """Get the status of the PlantMonitoringSystem for the given agent ID."""
        if agent_id in self.threads and self.threads[agent_id].is_alive():
            return "running"
        elif agent_id in self.plant_systems:
            return "stopped"
        else:
            return "not found"

    def stop_all(self) -> None:
        """Stop all PlantMonitoringSystem instances."""
        for system in self.plant_systems.values():
            system.running = False
