"""Manages multiple PlantMonitoringSystem instances."""

import logging
import threading
import time

from used_types import PlantInfo

from .plant_monitoring_system import PlantMonitoringSystem

PlantSystems = dict[int, PlantMonitoringSystem]
Threads = dict[int, threading.Thread]


class PlantSystemManager:
    """Manages multiple PlantMonitoringSystem instances."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(name="PlantSystemManager")
        self.plant_systems: PlantSystems = {}
        self.threads: Threads = {}

    def add_plant_system(self, plant_system: PlantMonitoringSystem) -> None:
        """Add a PlantMonitoringSystem to the manager."""
        agent_id = plant_system.agent_id
        self.plant_systems[agent_id] = plant_system
        self.logger.info("Added PlantMonitoringSystem for Agent ID: %d", agent_id)

    def get_all_systems(self) -> list[PlantInfo]:
        """Get all PlantMonitoringSystem instances."""
        systems = []
        for agent_id in self.plant_systems:
            info: PlantInfo = {
                "agent_id": agent_id,
                "agent_type": self.plant_systems[agent_id].agent_type.value,
                "plant_type": self.plant_systems[agent_id].agent.plant_type,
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

    # New methods added for better system management
    def restart_system(self, agent_id: int) -> None:
        """Restart the PlantMonitoringSystem for the given agent ID."""
        self.stop_system(agent_id)
        self.start_system(agent_id)
        self.logger.info("Restarted PlantMonitoringSystem for Agent ID: %d", agent_id)

    def list_active_systems(self) -> list[int]:
        """Return a list of agent IDs that have running systems."""
        return [
            agent_id for agent_id, thread in self.threads.items() if thread.is_alive()
        ]

    def pause_all_systems(self) -> None:
        """Pause all PlantMonitoringSystem instances that support pausing."""
        for system in self.plant_systems.values():
            if hasattr(system, "pause") and callable(getattr(system, "pause")):
                system.pause()
                self.logger.info("Paused system for Agent ID: %d", system.agent_id)

    def resume_all_systems(self) -> None:
        """Resume all paused PlantMonitoringSystem instances."""
        for system in self.plant_systems.values():
            if hasattr(system, "resume") and callable(getattr(system, "resume")):
                system.resume()
                self.logger.info("Resumed system for Agent ID: %d", system.agent_id)
