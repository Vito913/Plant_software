"""Record agent behavior and plant monitoring for a day."""

import argparse
import logging
import os
import time
from datetime import datetime, timedelta

import pandas as pd

from database import get_specific_agent_chat
from initialization_helper import (
    initialize_main,
    initialize_agent_from_config,
    setup_monitoring_system,
    initialize_app_and_services,
)
from helpers import LOG_DIR
from plant_monitoring import PlantSystemManager
from logging_config import get_component_logger

# Set up component loggers with debug level
logger = get_component_logger("monitoring", "recorder", level=logging.INFO)


def recorder() -> None:
    """Record agent behavior and plant monitoring."""
    start_time = datetime.now()

    parser = argparse.ArgumentParser(
        description="Record agent behavior and plant monitoring."
    )
    parser.add_argument(
        "--duration",
        type=int,
        required=True,
        help="Duration of the monitoring session in hours",
    )
    args = parser.parse_args()
    # Allow duration override from environment
    try:
        duration = int(os.getenv("DURATION", args.duration))
    except ValueError:
        logger.error(
            "Invalid duration value in environment variable. Using default value."
        )
        duration = args.duration

    logger.info(
        "Starting recording session",
        extra={
            "start_time": start_time.isoformat(),
            "end_time": (start_time + timedelta(hours=duration)).isoformat(),
        },
    )

    logger.info("Initializing core components")

    try:
        # Initialize core components
        db, emotion_pipeline, mqtt_service, configs, plant_id = initialize_main()
        # Use the first config from the list returned by initialize_main
        config = configs[0] if configs else {}
        logger.info("Core components initialized")
    except Exception as e:
        logger.error(
            "Failed to initialize core components",
            extra={
                "error": str(e),
                "error_type": type(e).__name__,
                "stack_trace": True,
            },
        )
        raise

    # Initialize plant manager
    plant_manager = PlantSystemManager()

    # Initialize agent from config
    agent, chroma, emotional_model = initialize_agent_from_config(
        config, db, emotion_pipeline
    )

    plant_system = setup_monitoring_system(db, agent, chroma, plant_id)
    # Setup monitoring system
    plant_manager.add_plant_system(plant_system)

    # Initialize app and service threads
    app, mqtt_thread, api_thread = initialize_app_and_services( #remake
        mqtt_service, plant_manager
    )

    # Start API thread
    api_thread.start()

    # Calculate monitoring period
    end_time = datetime.now() + timedelta(hours=duration)
    start_time = datetime.now()

    logger.info(
        "Starting monitoring session",
        extra={
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration,
        },
    )

    try:
        total_events = 0
        plant_manager.start_all_systems()
        while datetime.now() < end_time:
            current_time = datetime.now()
            elapsed = current_time - start_time

            if elapsed.seconds % 3600 == 0 and elapsed.seconds > 0:
                # Get events from emotional model instead
                total_events = (
                    len(agent.emotional_model.get_events())
                    if agent.emotional_model
                    else 0
                )
                logger.info("Hourly monitoring status")

            time.sleep(1)

        logger.info(
            "Monitoring period complete",
            extra={
                "duration_hours": duration,
                "total_events": total_events,
            },
        )

    except KeyboardInterrupt:
        logger.warning("Keyboard interrupt received - initiating graceful shutdown")
    finally:
        logger.info("Starting shutdown sequence")
        shutdown_start = time.time()

        # Stop all systems with status tracking
        try:
            plant_manager.stop_all_systems()
            mqtt_service.stop()
            logger.info(
                "All systems stopped successfully",
                extra={"shutdown_time": time.time() - shutdown_start},
            )
        except Exception as e:
            logger.error(
                "Error stopping systems",
                extra={
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "affected_systems": ["plant_manager", "mqtt_service"],
                },
                exc_info=True,
            )

        # Wait for threads with timeout tracking
        thread_timeout = 5
        logger.info(
            "Waiting for threads to complete", extra={"timeout": thread_timeout}
        )

        for thread, name in [(mqtt_thread, "MQTT"), (api_thread, "API")]:
            thread_start = time.time()
            if thread.is_alive():
                thread.join(timeout=thread_timeout)
                thread_time = time.time() - thread_start
                if thread.is_alive():
                    logger.warning(
                        "%s thread did not terminate gracefully",
                        name,
                        extra={"thread_id": thread.ident, "wait_time": thread_time},
                    )
                else:
                    logger.info(
                        "%s thread terminated",
                        name,
                        extra={"shutdown_time": thread_time},
                    )

        # Save chat history with metrics
        try:
            save_start = time.time()
            agent_id = config.get("agent_id", 0)
            full_chat = get_specific_agent_chat(
                db=db, plant_id=plant_id, agent_id=agent_id
            )
            if not full_chat:
                logger.warning("No chat history found for agent")
                return

            df = pd.DataFrame(full_chat)
            filename = (
                LOG_DIR
                / "agent"
                / f"chat_history_{agent_id}_{datetime.now():%Y%m%d_%H%M%S}.csv"
            )
            df.to_csv(filename, index=False)

            save_time = time.time() - save_start
            logger.info(
                "Chat history saved successfully using pandas",
                extra={
                    "save_time": save_time,
                    "chat_size": len(full_chat),
                },
            )
        except Exception as e:
            logger.error(
                "Error saving chat history",
                extra={
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "operation": "chat_history_save",
                },
                exc_info=True,
            )

        total_shutdown_time = time.time() - shutdown_start
        logger.info(
            "Shutdown complete",
            extra={
                "total_shutdown_time": total_shutdown_time,
                "final_status": "success",
            },
        )


if __name__ == "__main__":
    recorder()
