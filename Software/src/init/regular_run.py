"""
Main module for the Plant Monitoring System.
"""

import argparse
import logging
import time

from src.init import (
    initialize_main,
    initialize_agent_from_config,
    setup_monitoring_system,
    initialize_app_and_services,
)
from src.plant_monitoring import PlantSystemManager
from src.utils.logging_config import get_component_logger

logger = get_component_logger(__name__)


def main(verbose: bool = False) -> None:
    """
    Main function to run the Plant Monitoring System.

    Args:
        verbose: Whether to enable verbose logging
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Initialize core components
    db, emotion_pipeline, mqtt_service, configs, plant_id = initialize_main()

    # Initialize PlantSystemManager
    plant_manager = PlantSystemManager()

    for config in configs:
        logger.info("Starting Plant Monitoring System for Agent ID: %s", config["agent_id"])

        # Initialize agent and related components
        agent, chroma = initialize_agent_from_config(config=config, db=db, emotion_pipeline=emotion_pipeline)

        # Setup monitoring system
        plant_system = setup_monitoring_system(db=db, agent=agent, chroma_manager=chroma, plant_id=plant_id)

        # Add to plant manager
        plant_manager.add_plant_system(plant_system=plant_system)

    # Initialize app and service threads
    mqtt_thread, api_thread = initialize_app_and_services(mqtt_service=mqtt_service, plant_manager=plant_manager)

    # Start API thread
    api_thread.start()

    # Start all plant systems
    plant_manager.start_all_systems()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Stopping all systems.")
    finally:
        plant_manager.stop_all()
        mqtt_service.stop()
        if mqtt_thread.is_alive():
            mqtt_thread.join()
        if api_thread.is_alive():
            api_thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Plant Monitoring System",
        description="Runs the agent and handles interactions with the server",
    )
    parser.add_argument("--verbose", "-v", help="enable debug logging", action="store_true")
    args: argparse.Namespace = parser.parse_args()

    main(verbose=args.verbose)
