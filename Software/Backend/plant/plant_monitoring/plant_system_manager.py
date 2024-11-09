"""Manages multiple PlantMonitoringSystem instances."""
import logging

from plant_monitoring.plant_monitoring_system import PlantMonitoringSystem

class PlantSystemManager:
    """Manages multiple PlantMonitoringSystem instances."""

    def __init__(self):
        self.logger = logging.getLogger("PlantSystemManager")
        self.plant_systems: dict[int, PlantMonitoringSystem] = {}

    def add_plant_system(self, plant_system: PlantMonitoringSystem):
        """Add a PlantMonitoringSystem to the manager."""
        plant_id = plant_system.plant_id
        self.plant_systems[plant_id] = plant_system
        self.logger.info("Added PlantMonitoringSystem for Plant ID: %d", plant_id)

    def get_plant_system(self, plant_id: int) -> PlantMonitoringSystem:
        """Get the PlantMonitoringSystem for the given plant ID."""
        plant_system = self.plant_systems.get(plant_id)
        if plant_system is None:
            raise ValueError(f"No PlantMonitoringSystem found for Plant ID: {plant_id}")
        return plant_system

    def stop_all(self):
        """Stop all PlantMonitoringSystem instances."""
        for system in self.plant_systems.values():
            system.running = False
