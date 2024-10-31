import logging
import argparse
import threading  
import time
from langchain_openai import ChatOpenAI
from emotional_model import EmotionalResponse
from plant_monitoring_system import PlantMonitoringSystem
import helper
import agent_tools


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
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    db, emotion_pipeline, mqtt_service, chroma =helper.initialize_main()
    plant_configs = [
        {
            'plant_id': 1,
            'plant_type': 'Great Basil',
            'agent_type': 'complex',
            'model_name': 'gpt-4o-mini',
            'temperature': 0.7
        },
    ] 

    plant_systems = []

    for config in plant_configs:
        
        logger.info(f"Starting Plant Monitoring System for Plant ID: {config['plant_id']}")
        # Initialize llm with plant-specific model parameters
        llm = ChatOpenAI(model=config['model_name'],
            temperature=config['temperature'],
        )
        
        emotional_response = EmotionalResponse(llm=llm, classifier=emotion_pipeline)
        agent_tools.initialize_tools(chroma, emotional_response, llm_instance=llm)
        plant_system = PlantMonitoringSystem(
            plant_id=config['plant_id'],
            plant_type=config['plant_type'],
            agent_type=config['agent_type'],
            llm=llm,
            db=db,
            emotional_model= emotional_response,
            mqtt_service=mqtt_service,
            chroma_manager=chroma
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
