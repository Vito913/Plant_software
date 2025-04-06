"""Main module for the Plant Monitoring System."""

import argparse
import logging
import time

from src.init import (
    initialize_agent_from_config,
    initialize_app_and_services,
    initialize_main,
)
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.utils.logging_config import get_component_logger


def main(verbose: bool) -> None:
    """Main function to run the Plant Monitoring System.

    Args:
        verbose: Whether to enable verbose logging
    """
    logger = get_component_logger(
        component="system",
        name="regular_run",
        tqdm_compatible=False,
        level=logging.DEBUG if verbose else logging.INFO,
    )

    logger.info("Starting regular run of Plant Monitoring System")

    if verbose:
        logger.debug("Verbose logging enabled for regular run")

    # Initialize core components
    db, emotion_pipeline, mqtt_service, configs, plant_id = initialize_main(logger=logger)

    # Initialize PlantSystemManager
    plant_manager = PlantSystemManager(verbose=verbose)

    for config in configs:
        logger.info("Starting Plant Monitoring System for Agent ID: %s", config["agent_id"])

        # Initialize agent and related components
        agent = initialize_agent_from_config(
            config=config,
            db=db,
            emotion_pipeline=emotion_pipeline,
            plant_id=plant_id,
            logger=logger,
        )

        # Setup monitoring system
        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            verbose=verbose,
        )

        # Add to plant manager
        plant_manager.add_plant_system(plant_system=plant_system)

    # Initialize app and service threads
    mqtt_thread, api_thread = initialize_app_and_services(
        mqtt_service=mqtt_service,
        plant_manager=plant_manager,
        logger=logger,
    )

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
