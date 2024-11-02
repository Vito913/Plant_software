import logging

from plant_monitoring_system import PlantMonitoringSystem

class PlantSystemManager:
    """Manages multiple PlantMonitoringSystem instances."""
    
    def __init__(self):
        self.logger = logging.getLogger("PlantSystemManager")
        self.plant_systems: dict[int, PlantMonitoringSystem] = {}
    
    def add_plant_system(self, plant_system: PlantMonitoringSystem):
        plant_id = plant_system.plant_id
        self.plant_systems[plant_id] = plant_system
        self.logger.info(f"Added PlantMonitoringSystem for Plant ID: {plant_id}")
    
    def get_plant_system(self, plant_id: int) -> PlantMonitoringSystem:
           
        plant_system = self.plant_systems.get(plant_id)
        if plant_system is None:
            raise ValueError(f"No PlantMonitoringSystem found for Plant ID: {plant_id}")
        return plant_system
    
    def stop_all(self):
        for system in self.plant_systems.values():
            system.running = False
