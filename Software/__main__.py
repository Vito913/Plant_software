"""
Main module for the Plant Monitoring System.
"""
import argparse
import logging
import threading
import time

from flask import Flask
from langchain_openai import ChatOpenAI
from transformers import Pipeline

from agent.agent import PlantAgent, create_agent
from agent.agent_helpers.agent_helper import get_agent_capabilities
from agent.emotional_model import EmotionalResponse

from database import Database, MQTTService, ChromaManager
from frontend.api import setup_routes
from helpers import initialize_main
from plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from agent.agent_tools import ToolManager
from used_types import AgentCapabilities, AgentConfig, AgentType

logger = logging.getLogger(__name__)


def main() -> None:
    """
    Main function to run the Plant Monitoring System.
    """
    
    parser = argparse.ArgumentParser(
        prog="Plant Monitoring System",
        description="Runs the agent and handles interactions with the server"
    )
    parser.add_argument(
        "--verbose", "-v", help="enable debug logging", action="store_true"
    )
    parser.add_argument("--simple", "-s", help="only runs the model with small tools")

    parser.add_argument(
        "--pad-used", "-p", help="use pad values", action="store_true"
    )
    parser.add_argument("--pad-text", "-t", help="use pad text", action="store_true")
    parser.add_argument("--memory", "-m", help="use memory", action="store_true")
    parser.add_argument("--chroma", "-c", help="use chroma", action="store_true")
    
    parser.add_argument("-za-alexa", "-za", help="implementacija biljke za alexov projekt", action="store_true")
    
    args: argparse.Namespace = parser.parse_args()
    
    
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    db: Database
    emotion_pipeline: Pipeline
    mqtt_service: MQTTService
    chroma: ChromaManager | None
    db, emotion_pipeline, mqtt_service, chroma = initialize_main()
    app = Flask(__name__)  # Initialize Flask app

    # Start MQTT service thread
    mqtt_thread = threading.Thread(target=mqtt_service.start, daemon=True)
    mqtt_thread.start()

    plant_configs = [
        {
            'plant_id': 1,
            'agent_id': 1,
            'plant_type': 'Great Basil',
            'agent_type': AgentType.COMPLEX,
            'model_name': 'gpt-4o-mini',
            'temperature': 0.7
        },
        {
            "plant_id": 1,
            "agent_id": 2,
            "plant_type": "Dracaena trifasciata (SnakePlant)",
            "agent_type": AgentType.ALEX,
            "model_name": "gpt-4o-mini",
            "temperature": 0.7
            
        }
    ]

    if args.za_alexa:
        plant_configs = plant_configs[1:]
    
    # Initialize PlantSystemManager
    plant_manager = PlantSystemManager()
    
    for config in plant_configs:
        logger.info(
            "Starting Plant Monitoring System for Agent ID: %s", config.get('agent_id')
        )
        model_name: str = str(config.get('model_name'))
        temperature: float = float(config.get('temperature', 0.7))
        agent_id: int = int(config.get('agent_id', 0))
        plant_type: str = str(config.get('plant_type'))
        plant_id: int = int(config.get('plant_id', 1))
        llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
        )
        emotional_model = None
        # Get agent capabilities
        
        agent_type=config.get('agent_type')
        if agent_type is None:
            raise ValueError("Agent type must be specified in plant configuration")
        # Initialize optional components based on capabilities
        tool_manager = ToolManager()
        tool_manager.initialize(chroma=chroma, emotion_model=emotional_model, llm_instance=llm, database=db)

        capabilities: AgentCapabilities = get_agent_capabilities(agent_type=agent_type)


        if capabilities.pad_values or capabilities.pad_text:
            emotional_model = EmotionalResponse(llm=llm, classifier=emotion_pipeline)
        else:
            emotional_model = None
        if capabilities.memory_enabled:
            selected_tools = tool_manager.get_all_tools()
        else:
            selected_tools = tool_manager.get_basic_tools()
            chroma = None
        
        # Create agent configuration
        agent_config = AgentConfig(
            agent_id=agent_id,
            plant_type=plant_type,
            llm=llm,
            capabilities=capabilities,
            emotional_model=emotional_model,
            tools=selected_tools,
        )
        agent: PlantAgent = create_agent(agent_config,agent_type)
        # Initialize plant monitoring system
        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            chroma_manager=chroma,
            plant_id=plant_id,
            max_history=15,
            max_keep=5,
            agent_type=agent_type,
        ) 
        plant_manager.add_plant_system(plant_system)

    # Setup API routes with plant_manager and app
    setup_routes(plant_manager, app)

    # Start API thread
    api_thread = threading.Thread(
        target=app.run, kwargs={'host': '0.0.0.0', 'port': 5000}, daemon=True
    )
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
        # No need to join threads here as they are managed by PlantSystemManager
        if mqtt_thread.is_alive():
            mqtt_thread.join()
        if api_thread.is_alive():
            api_thread.join()

if __name__ == "__main__":
    main()
