import logging
import argparse
from plant_monitoring_system import PlantMonitoringSystem

logger = logging.getLogger(__name__)


def main():
    
    # Create parse line arguments for logging levels
    parser = argparse.ArgumentParser(description="Plant Monitoring System")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    
    parser = argparse.ArgumentParser(prog="Plant Monitoring System",
                                     description="Runs the agent and handles interactions with the server")
    parser.add_argument("--verbose", "-v", help="enable debug logging", action="store_true")
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Log the start of the program
    logger.info("Starting Plant Monitoring System")
    
    # Create an instance of the PlantMonitoringSystem and run it
    # This is the main loop of the code
    plant_system = PlantMonitoringSystem(plant_id="1", plant_type="Great Basil")
    # Checks if the database is running and if the mqtt service is started
    # correctly and properly initializes the system
    plant_system.initialize()
    # Starts the flagger, checks asynchronously for messages and updates the system
    # and passes those arguments to the agent for processing 
    plant_system.run()

if __name__ == "__main__":
    main()