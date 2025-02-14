"""Record agent behavior and plant monitoring for a day."""

import argparse
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta

from flask import Flask
from langchain_openai import ChatOpenAI
from tqdm import tqdm

from agent import (
    ToolManager,
    create_agent,
    get_agent_capabilities,
)
from database import ChromaManager, get_specific_agent_chat
from emotionality import EmotionalResponse
from frontend.api import setup_routes
from helpers import LOG_DIR, get_component_logger, initialize_main
from plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from used_types import AgentConfig, AgentType

# Set up component loggers with debug level
logger = get_component_logger(
    "monitoring", "recorder", level=logging.INFO, tqdm_compatible=True
)
api_logger = get_component_logger("api", level=logging.INFO)
agent_logger = get_component_logger("agent", level=logging.INFO)
db_logger = get_component_logger("database", level=logging.INFO)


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
    duration = int(os.getenv("DURATION", args.duration))
    logger.info(
        "Starting recording session",
        extra={
            "duration_hours": duration,
            "start_time": start_time.isoformat(),
            "end_time": (start_time + timedelta(hours=duration)).isoformat(),
        },
    )

    try:
        # Initialize core components
        logger.info("Initializing core components")
        db, emotion_pipeline, mqtt_service, init_metrics = initialize_main()
        logger.info(
            "Core components initialized",
            extra={
                "initialization_time": init_metrics.get("init_time", 0),
                "components": ["database", "emotion_pipeline", "mqtt_service"],
            },
        )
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

    # Create Flask app
    app = Flask(__name__)
    plant_manager = PlantSystemManager()

    # Start MQTT service with logging
    mqtt_thread = threading.Thread(target=mqtt_service.start, daemon=True)
    mqtt_thread.start()
    logger.info("MQTT service started", extra={"thread_id": mqtt_thread.ident})

    # Agent configuration
    config = {
        "plant_id": 1,
        "agent_id": 1,
        "plant_type": "Great Basil",
        "agent_type": "complex_text",
        "model_name": "gpt-4o-mini",
        "temperature": 0.7,
    }

    logger.info(
        "Initializing Plant Recording System",
        extra={"config": config, "start_time": datetime.now().isoformat()},
    )

    # Initialize agent components with logging
    llm = ChatOpenAI(
        model=config["model_name"],
        temperature=config["temperature"],
    )

    agent_type = AgentType(config["agent_type"])
    capabilities = get_agent_capabilities(agent_type=agent_type)
    tool_instances = ToolManager(capabilities)

    # Initialize optional components based on capabilities
    emotional_model = EmotionalResponse(
        llm=llm, classifier=emotion_pipeline, max_episode_duration=timedelta(hours=5)
    )
    chroma = ChromaManager(collection_name=f"agent_interactions_{config['agent_id']}")

    # Initialize tools with performance tracking
    tool_start = time.time()
    tool_instances.initialize(llm, db, emotional_model, chroma)
    selected_tools = tool_instances.get_tools()
    tool_init_time = time.time() - tool_start

    logger.info(
        "Tools initialized",
        extra={
            "initialization_time": tool_init_time,
            "tool_count": len(selected_tools),
            "capabilities": capabilities.__dict__,
        },
    )

    # Create agent configuration and instance
    agent_config = AgentConfig(
        agent_id=config["agent_id"],
        plant_type=config["plant_type"],
        llm=llm,
        capabilities=capabilities,
        emotional_model=emotional_model,
        tools=selected_tools,
    )

    agent = create_agent(agent_config, agent_type)
    logger.info(
        "Agent initialized",
        extra={
            "agent_id": config["agent_id"],
            "agent_type": agent_type.value,
            "capabilities": capabilities.__dict__,
        },
    )

    # Setup monitoring system
    plant_system = PlantMonitoringSystem(
        db=db,
        agent=agent,
        chroma_manager=chroma,
        max_history=15,
        max_keep=5,
        agent_type=agent_type,
    )
    plant_manager.add_plant_system(plant_system)

    logger.info("Plant monitoring system initialized")

    # Setup API routes
    setup_routes(plant_manager, app)

    # Start API thread
    api_thread = threading.Thread(
        target=app.run, kwargs={"host": "0.0.0.0", "port": 5000}, daemon=True
    )
    api_thread.start()
    api_logger.info(
        "API server started", extra={"port": 5000, "thread_id": api_thread.ident}
    )

    # Calculate monitoring period
    end_time = datetime.now() + timedelta(hours=duration)
    start_time = datetime.now()

    logger.info(
        "Starting monitoring session",
        extra={
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration,
            "components_ready": {
                "mqtt": mqtt_thread.is_alive(),
                "api": api_thread.is_alive(),
                "plant_system": bool(plant_system),
            },
        },
    )

    try:
        # Main monitoring loop with progress bar and metrics
        total_events = 0
        plant_manager.start_all_systems()
        with tqdm(
            total=duration * 3600,
            desc="Monitoring Progress",
            unit="s",
            dynamic_ncols=True,
        ) as pbar:
            while datetime.now() < end_time:
                current_time = datetime.now()
                elapsed = current_time - start_time
                remaining = end_time - current_time

                if elapsed.seconds % 3600 == 0 and elapsed.seconds > 0:
                    # Get events from emotional model instead
                    total_events = (
                        len(agent.emotional_model.get_events())
                        if agent.emotional_model
                        else 0
                    )
                    logger.info(
                        "Hourly monitoring status",
                        extra={
                            "elapsed_hours": elapsed.seconds // 3600,
                            "remaining_hours": remaining.seconds // 3600,
                            "total_hours": duration,
                            "total_events": total_events,
                            "events_per_hour": (
                                total_events / (elapsed.seconds / 3600)
                                if elapsed.seconds > 0
                                else 0
                            ),
                        },
                    )

                time.sleep(1)
                pbar.update(1)

        logger.info(
            "Monitoring period complete",
            extra={
                "duration_hours": duration,
                "total_events": total_events,
                "avg_events_per_hour": total_events / duration if duration > 0 else 0,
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
            full_chat = get_specific_agent_chat(
                db, config["plant_id"], config["agent_id"]
            )
            if full_chat == []:
                logger.warning("No chat history found for agent")
                return
            filename = (
                LOG_DIR
                / "agent"
                / f"chat_history_{config['agent_id']}_{datetime.now():%Y%m%d_%H%M%S}.json"
            )

            with open(filename, "w", encoding="utf-8") as f:
                json.dump(full_chat, f, indent=2)

            save_time = time.time() - save_start
            logger.info(
                "Chat history saved successfully",
                extra={
                    "save_time": save_time,
                    "chat_size": len(full_chat),
                },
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

        total_shutdown_time = time.time() - shutdown_start
        logger.info(
            "Shutdown complete",
            extra={
                "total_shutdown_time": total_shutdown_time,
                "final_status": "success",
            },
        )


if __name__ == "__main__":
    try:
        recorder()
    except Exception:
        logger.error("Fatal error in recorder", exc_info=True)
        raise
