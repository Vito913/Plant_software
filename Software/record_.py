"""Record agent behavior and plant monitoring for a day."""

import argparse
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from flask import Flask
from langchain_openai import ChatOpenAI

from agent import (
    ToolManager,
    create_agent,
    get_agent_capabilities,
)
from database import ChromaManager
from emotionality import EmotionalResponse
from frontend.api import setup_routes
from helpers import initialize_main
from plant_monitoring import PlantMonitoringSystem
from plant_monitoring.plant_system_manager import PlantSystemManager
from used_types import AgentConfig, AgentType

logger = logging.getLogger(__name__)

def setup_logging(output_dir: str, verbose: bool) -> Path:
    """Setup logging directory and configure logging."""
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "plant_monitor.log"),
            logging.StreamHandler()
        ]
    )
    
    return log_dir

def recorder() -> None:
    """Run the Plant Monitoring System for 24 hours and record all events."""
    parser = argparse.ArgumentParser(
        prog="Plant Recording System",
        description="Records agent interactions and plant monitoring data",
    )
    parser.add_argument(
        "--verbose", "-v", help="enable debug logging", action="store_true"
    )
    parser.add_argument(
        "--output-dir",
        help="directory for saving monitoring logs",
        default="monitoring_logs",
    )
    parser.add_argument(
        "--duration",
        type=int,
        help="duration to run in hours (default: 24)",
        default=24
    )

    args = parser.parse_args()
    log_dir = setup_logging(args.output_dir, args.verbose)

    # Initialize core components
    db, emotion_pipeline, mqtt_service, configs = initialize_main()

    # Create Flask app
    app = Flask(__name__)
    plant_manager = PlantSystemManager()

    # Start MQTT service
    mqtt_thread = threading.Thread(target=mqtt_service.start, daemon=True)
    mqtt_thread.start()

    # Agent configuration
    config = {
        "plant_id": 1,
        "agent_id": 1,
        "plant_type": "Great Basil",
        "agent_type": "complex_text",
        "model_name": "gpt-4o-mini",
        "temperature": 0.7
    }

    logger.info("Starting Plant Recording System for Agent ID: %s", config["agent_id"])
    
    # Initialize agent components
    llm = ChatOpenAI(
        model=config["model_name"],
        temperature=config["temperature"],
    )

    agent_type = AgentType(config["agent_type"])
    capabilities = get_agent_capabilities(agent_type=agent_type)
    tool_instances = ToolManager(capabilities)

    # Initialize optional components based on capabilities
    emotional_model = EmotionalResponse(llm=llm, classifier=emotion_pipeline) if capabilities.emodel else None
    chroma = ChromaManager(collection_name=f"agent_interactions_{config['agent_id']}") if capabilities.memory_enabled else None

    # Initialize tools
    tool_instances.initialize(llm, db, emotional_model, chroma)
    selected_tools = tool_instances.get_tools()
    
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
    
    # Setup monitoring system
    monitor_log = log_dir / f"agent_{config['agent_id']}_monitor.jsonl"
    plant_system = PlantMonitoringSystem(
        db=db,
        agent=agent,
        chroma_manager=chroma,
        max_history=15,
        max_keep=5,
        agent_type=agent_type,
    )
    plant_manager.add_plant_system(plant_system)

    # Setup API routes
    setup_routes(plant_manager, app)

    # Start API thread
    api_thread = threading.Thread(
        target=app.run, kwargs={"host": "0.0.0.0", "port": 5000}, daemon=True
    )
    api_thread.start()

    # Calculate monitoring period
    end_time = datetime.now() + timedelta(hours=args.duration)
    start_time = datetime.now()

    try:
        logger.info("Starting %d hour monitoring session...", args.duration)
        
        # Start monitoring system with logging enabled
        plant_system.process_messages(save_used=True, log_file=str(monitor_log))
        plant_manager.start_all_systems()
        
        # Main monitoring loop
        while datetime.now() < end_time:
            current_time = datetime.now()
            elapsed = current_time - start_time
            remaining = end_time - current_time
            
            if elapsed.seconds % 3600 == 0:  # Log every hour
                logger.info(
                    "Monitoring in progress - Elapsed: %d hours, Remaining: %d hours",
                    elapsed.seconds // 3600,
                    remaining.seconds // 3600
                )
            time.sleep(1)
            
        logger.info("%d-hour monitoring period complete. Saving final records...", args.duration)

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Saving records and stopping all systems...")

    finally:
        # Cleanup and shutdown
        logger.info("Shutting down systems...")
        plant_manager.stop_all_systems()
        mqtt_service.stop()
        
        logger.info("Waiting for threads to complete...")
        if mqtt_thread.is_alive():
            mqtt_thread.join(timeout=5)
        if api_thread.is_alive():
            api_thread.join(timeout=5)
            
        logger.info("Monitoring session complete. Records saved to %s", monitor_log)

if __name__ == "__main__":
    recorder()
