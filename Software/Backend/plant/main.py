import logging
import argparse
import threading  # Add this import
import time
import sys
from transformers import pipeline
from langchain_openai import ChatOpenAI
from plant_monitoring_system import PlantMonitoringSystem
import os  
from database import Database
import json


logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(prog="Plant Monitoring System",
                                     description="Runs the agent and handles interactions with the server")
    parser.add_argument("--verbose", "-v", help="enable debug logging", action="store_true")
    # parser.add_argument("--agent-type", choices=["simple", "complex", "advanced"],
    #                     default="complex", help="Type of agent to use")
    # parser.add_argument("--plant-id", type=int, default=1, help="ID of the plant to monitor")
    # parser.add_argument("--plant-type", default="Great Basil", help="Type of plant being monitored")
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s [%(threadName)s] - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Loads langsmith API key for tracking and testing
    with open("./.secrets/key2", "r") as f:
        langsmith = f.read().strip()
    with open("./.secrets/key", "r") as f:
        openai_key = f.read().strip()
    # Set up environment variables for LangChain
    os.environ.update({
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": langsmith,
        "LANGCHAIN_PROJECT": "plant",
        "OPENAI_API_KEY": openai_key,
    })

    # Initialize the database
    logger.info("Initializing database...")
    try:
        config_file = open("./.secrets/credentials.json", "r")
    except FileNotFoundError:
        logger.error("Config file not found. Exiting.")
        sys.exit(1)
    try:
        logger.info("Checking database...")
        db_credentials = json.load(config_file)
        Database.check_db(db_credentials=db_credentials)
        db = Database.get_instance(config_file)
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Error initializing database: {str(e)}")
        sys.exit(1)

    # Define configurations for multiple plants with model parameters
    plant_configs = [
        {
            'plant_id': 1,
            'plant_type': 'Great Basil',
            'agent_type': 'complex',
            'temperature': 0.7
        },
    ]

    logger.info("Initializing emotional model...")
    emotion_pipeline =pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,)
    
    logger.info("Emotional model initialized successfully")
    
    plant_systems = []

    for config in plant_configs:
        logger.info(f"Starting Plant Monitoring System for Plant ID: {config['plant_id']}")
        # Initialize llm with plant-specific model parameters
        llm = ChatOpenAI(temperature=config['temperature'])

        plant_system = PlantMonitoringSystem(
            plant_id=config['plant_id'],
            plant_type=config['plant_type'],
            agent_type=config['agent_type'],
            llm=llm,
            db=db,
            emotional_classifier= emotion_pipeline
        )
        plant_system.run()
        plant_systems.append(plant_system)

    # Start each PlantMonitoringSystem in its own thread
    threads = []
    for system in plant_systems:
        t = threading.Thread(target=system.run, name=f"PlantThread-{system.plant_id}")
        t.start()
        threads.append(t)

    try:
        # Keep the main thread running
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Stopping all systems.")
        for system in plant_systems:
            system.running = False
        for t in threads:
            t.join()

if __name__ == "__main__":
    main()
