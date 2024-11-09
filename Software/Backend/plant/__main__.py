"""
Main module for the Plant Monitoring System.
"""
import logging
import argparse
import threading
import time
from flask import Flask
from langchain_openai import ChatOpenAI
from agent.emotional_model import EmotionalResponse
from plant_monitoring.plant_monitoring_system import PlantMonitoringSystem
from plant_monitoring.plant_system_manager import PlantSystemManager
from frontend.api import setup_routes
from helpers import initialize_main

logger = logging.getLogger(__name__)

def main():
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
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    db, emotion_pipeline, mqtt_service, chroma = initialize_main()
    app = Flask(__name__)  # Initialize Flask app

    # Start MQTT service thread
    mqtt_thread = threading.Thread(target=mqtt_service.start, daemon=True)
    mqtt_thread.start()

    plant_configs = [
        {
            'plant_id': 1,
            'plant_type': 'Great Basil',
            'agent_type': 'complex',  # Full system
            'model_name': 'gpt-4o-mini',
            'temperature': 0.7
        },
    ]

    # Initialize PlantSystemManager
    plant_manager = PlantSystemManager()

    for config in plant_configs:
        logger.info(
            "Starting Plant Monitoring System for Plant ID: %s", config['plant_id']
        )
        # Initialize llm with plant-specific model parameters
        llm = ChatOpenAI(
            model=config['model_name'],
            temperature=config['temperature'],
        )
        emotional_response = EmotionalResponse(llm=llm, classifier=emotion_pipeline)
        plant_system = PlantMonitoringSystem(
            plant_id=config['plant_id'],
            plant_type=config['plant_type'],
            agent_type=config['agent_type'],
            llm=llm,
            db=db,
            emotional_model=emotional_response,
            chroma_manager=chroma
        )
        # Add plant system to manager
        plant_manager.add_plant_system(plant_system)

    # Setup API routes with plant_manager and app
    setup_routes(plant_manager, app)

    # Start API thread
    api_thread = threading.Thread(
        target=app.run, kwargs={'host': '0.0.0.0', 'port': 5000}, daemon=True
    )
    api_thread.start()

    # Start each PlantMonitoringSystem in its own thread
    threads = []
    for system in plant_manager.plant_systems.values():
        t = threading.Thread(target=system.run, name=f"PlantThread-{system.plant_id}")
        t.start()
        threads.append(t)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Stopping all systems.")
        plant_manager.stop_all()
        mqtt_service.stop()
    finally:
        for t in threads:
            t.join()
        if mqtt_thread.is_alive():
            mqtt_thread.join()
        if api_thread.is_alive():
            api_thread.join()

if __name__ == "__main__":
    main()
