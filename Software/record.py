"""Record agent behavior and plant monitoring for a day."""

import argparse
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm

from flask import Flask
from langchain_openai import ChatOpenAI

from agent import (
    ToolManager,
    create_agent,
    get_agent_capabilities,
)

from database import ChromaManager
from database.database_getters import get_specific_agent_chat
from emotionality import EmotionalResponse
from frontend.api import setup_routes
from helpers import initialize_main
from plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from used_types import AgentConfig, AgentType

# Create logs directory if it doesn't exist
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

# Configure logging with both file and console handlers
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# File handler for persistent logs
file_handler = logging.FileHandler(LOG_DIR / f"agent_record_{datetime.now():%Y%m%d_%H%M%S}.log")
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)

class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

def recorder() -> None:
    parser = argparse.ArgumentParser(description="Record agent behavior and plant monitoring.")
    parser.add_argument("--duration", type=int, required=True, help="Duration of the monitoring session in hours")
    args = parser.parse_args()

    # Allow duration override from environment
    duration = int(os.getenv("DURATION", args.duration))
    logger.info("Starting recording session for %d hours", duration)

    try:
        # Initialize core components
        db, emotion_pipeline, mqtt_service, _ = initialize_main()
    except Exception as e:
        logger.error("Failed to initialize core components: %s", e)
        raise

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

    # Set up logging with tqdm-compatible handler
    tqdm_handler = TqdmLoggingHandler()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    tqdm_handler.setFormatter(formatter)
    logger.handlers = [tqdm_handler]

    # Calculate monitoring period
    end_time = datetime.now() + timedelta(hours=duration)
    start_time = datetime.now()

    logger.info("Starting %d hour monitoring session...", duration)
        
    try:
        # Main monitoring loop with progress bar
        with tqdm(total=duration * 3600, desc="Monitoring Progress", unit="s", dynamic_ncols=True) as pbar:
            while datetime.now() < end_time:
                current_time = datetime.now()
                elapsed = current_time - start_time
                remaining = end_time - current_time
                
                if elapsed.seconds % 3600 == 0 and elapsed.seconds > 0:
                    logger.info(
                        "Monitoring in progress - Elapsed: %d hours, Remaining: %d hours",
                        elapsed.seconds // 3600,
                        remaining.seconds // 3600
                    )
                
                time.sleep(1)
                pbar.update(1)
            
        logger.info("%d-hour monitoring period complete. Saving final records...", duration)

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Saving records and stopping all systems...")
    except (ValueError, RuntimeError) as e:
        logger.error("Error processing message: %s", e)
    finally:        
        logger.info("Shutting down systems...")
        plant_manager.stop_all_systems()
        mqtt_service.stop()
        
        logger.info("Waiting for threads to complete...")
        if mqtt_thread.is_alive():
            mqtt_thread.join(timeout=5)
        if api_thread.is_alive():
            api_thread.join(timeout=5)
        
        # Save chat history to logs directory
        full_chat = get_specific_agent_chat(db, config["plant_id"], config["agent_id"])
        filename = LOG_DIR / f"agent_{config['agent_id']}_chat_{datetime.now():%Y%m%d_%H%M%S}.json"
        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(full_chat, f, indent=2)
            logger.info("Chat history saved to %s", filename)
        except Exception as e:
            logger.error("Error saving chat history to file: %s", e)

if __name__ == "__main__":
    try:
        recorder()
    except Exception as e:
        logger.error("Fatal error in recorder: %s", e, exc_info=True)
        raise
