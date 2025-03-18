"""Record agent behavior and plant monitoring for a day."""

import logging
import time
from datetime import datetime, timedelta

from src.plant_monitoring import PlantSystemManager
from src.utils.logging_config import get_component_logger

from .main_initialization import (
    initialize_agent_from_config,
    initialize_app_and_services,
    initialize_main,
    setup_monitoring_system,
)

# Set up component loggers with debug level
logger = get_component_logger("monitoring", "recorder", level=logging.INFO)


def recorder(duration: int, verbose: bool = False) -> None:
    """Record agent behavior and plant monitoring.

    Args:
        duration: Duration of the monitoring session in hours.
        verbose: Whether to enable verbose logging
    """
    if verbose:
        # Enable debug logging across all loggers when verbose is True
        logging.getLogger().setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)
        logger.debug("Verbose logging enabled")

    start_time = datetime.now()

    if duration <= 0:
        logger.error("Invalid duration value: %s", duration)
        msg = "Duration must be a positive integer"
        raise ValueError(msg)

    logger.info("Initializing core components")

    # Initialize core components
    db, emotion_pipeline, mqtt_service, configs, plant_id = initialize_main()
    logger.info("Core components initialized")

    config = configs[0]

    # Initialize plant manager
    plant_manager = PlantSystemManager()
    # Initialize agent from config
    agent = initialize_agent_from_config(config=config, db=db, emotion_pipeline=emotion_pipeline, plant_id=plant_id)

    plant_system = setup_monitoring_system(db=db, agent=agent)
    # Setup monitoring system
    plant_manager.add_plant_system(plant_system=plant_system)

    # Initialize app and service threads
    mqtt_thread, api_thread = initialize_app_and_services(mqtt_service=mqtt_service, plant_manager=plant_manager)

    # Start API thread
    api_thread.start()

    # Calculate monitoring period
    end_time = datetime.now() + timedelta(hours=duration)
    start_time = datetime.now()

    logger.info("Starting monitoring session")

    try:
        plant_manager.start_all_systems()
        while datetime.now() < end_time:
            current_time = datetime.now()
            elapsed = current_time - start_time

            if elapsed.seconds % 1200 == 0 and elapsed.seconds > 0:
                logger.info("Time passed %s", elapsed)

            time.sleep(1)

        logger.info("Monitoring period complete")

    except KeyboardInterrupt:
        logger.warning("Keyboard interrupt received - initiating graceful shutdown")
    finally:
        logger.info("Starting shutdown sequence")

        # Stop all systems with status tracking
        try:
            plant_manager.stop_all_systems()
            mqtt_service.stop()
            logger.info("All systems stopped successfully")
        except Exception:
            logger.exception("Error stopping systems")

        thread_timeout = 10
        # Wait for threads to complete
        logger.info("Waiting for threads to complete")

        for thread, name in [(mqtt_thread, "MQTT"), (api_thread, "API")]:
            if thread.is_alive():
                thread.join(timeout=thread_timeout)
                if thread.is_alive():
                    logger.warning("%s thread did not terminate gracefully", name)
                else:
                    logger.info("%s thread terminated", name)
        logger.info("Shutdown complete")


if __name__ == "__main__":
    recorder(duration=5, verbose=True)
