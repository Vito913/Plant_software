import logging
import argparse

from langchain_openai import ChatOpenAI
from plant_monitoring_system import PlantMonitoringSystem
import os 
from agent import PlantAgent    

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

    logger.info("Starting Plant Monitoring System")
    plant_id = 1
    plant_type = "Great Basil"
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)
    
    agent_runner = PlantAgent(plant_type=plant_type, llm=llm)
    plant_system = PlantMonitoringSystem(plant_id=plant_id,plant_type=plant_type, agent_runner=agent_runner,llm=llm)
    plant_system.initialize()
    plant_system.run()

if __name__ == "__main__":
    main()
