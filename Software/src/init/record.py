"""Record agent behavior and plant monitoring for a day."""

from datetime import datetime, timedelta
import logging
import time

from tqdm import tqdm

from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.utils.logging_config import get_component_logger

from .main_initialization import (
    initialize_agent_from_config,
    initialize_app_and_services,
    initialize_main,
)


def recorder(duration: int, verbose: bool) -> None:
    """Record agent behavior and plant monitoring.

    Args:
        duration: Duration of the monitoring session in hours.
        verbose: Whether to enable verbose logging
    """
    logger = get_component_logger(
        component="monitoring",
        name="recorder",
        tqdm_compatible=False,
        level=logging.DEBUG if verbose else logging.INFO,
    )

    if verbose:
        logger.debug("Verbose logging enabled")

    if duration <= 0:
        logger.error("Invalid duration value: %s", duration)
        msg = "Duration must be a positive integer"
        raise ValueError(msg)

    logger.info("Initializing core components")

    # Initialize core components
    db, emotion_pipeline, mqtt_service, configs, plant_id = initialize_main(logger=logger)
    logger.info("Core components initialized")

    config = configs[0]

    # Initialize plant manager
    plant_manager = PlantSystemManager(verbose=verbose)
    # Initialize agent from config
    agent = initialize_agent_from_config(
        config=config,
        db=db,
        emotion_pipeline=emotion_pipeline,
        plant_id=plant_id,
        logger=logger,
    )

    plant_system = PlantMonitoringSystem(
        db=db,
        agent=agent,
        verbose=verbose,
    )
    # Setup monitoring system
    plant_manager.add_plant_system(plant_system=plant_system)

    # Initialize app and service threads
    mqtt_thread, api_thread = initialize_app_and_services(
        mqtt_service=mqtt_service,
        plant_manager=plant_manager,
        logger=logger,
    )

    # Calculate monitoring period
    end_time = datetime.now() + timedelta(hours=duration)
    start_time = datetime.now()
    logger.info("Monitoring session will last %s hours", duration)
    try:
        total_seconds = int((end_time - start_time).total_seconds())
        with tqdm(total=total_seconds, desc="Monitoring", unit="sec", unit_scale=True) as pbar:
            logger.info("Starting monitoring session")
            plant_manager.start_all_systems()
            elapsed_seconds = 0
            while datetime.now() < end_time:
                current_time = datetime.now()
                new_elapsed = int((current_time - start_time).total_seconds())

                # Update the progress bar only when time has changed
                if new_elapsed > elapsed_seconds:
                    pbar.update(new_elapsed - elapsed_seconds)
                    elapsed_seconds = new_elapsed

                # Log time passed every 20 minutes (1200 seconds)
                if elapsed_seconds % 1200 == 0 and elapsed_seconds > 0:
                    logger.info("Time passed %s", current_time - start_time)

                time.sleep(1)

        logger.info("Monitoring period complete")

    except KeyboardInterrupt:
        logger.warning("Keyboard interrupt received - initiating graceful shutdown")
    finally:
        logger.info("Starting shutdown sequence")

        # Stop all systems with status tracking
        try:
            plant_manager.stop_all_systems()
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
