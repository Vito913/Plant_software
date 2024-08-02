import logging
import argparse
from plant_monitoring_system import PlantMonitoringSystem

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Plant Monitoring System")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    
    parser = argparse.ArgumentParser(prog="Plant Monitoring System",
                                     description="Runs the agent and handles interactions with the server")
    parser.add_argument("--verbose", "-v", help="enable debug logging", action="store_true")
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("Starting Plant Monitoring System")
    
    plant_system = PlantMonitoringSystem()
    plant_system.initialize()
    plant_system.run()

if __name__ == "__main__":
    main()