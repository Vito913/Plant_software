# language: python
# filepath: c:\Users\vitov\Documents\Coding\github\Plant_software\Software\simulation\simplified_run_with_time.py
"""
Simplified TestRunner module.
Processes a set of flags, updates time after each flag processed,
outputs responses, and downloads all messages from the database.
"""

import logging
import time
from datetime import timedelta
from typing import Any

from langchain_openai import ChatOpenAI

from agent import create_agent, get_agent_capabilities, PlantAgent, ToolManager
from database import ChromaManager
from database.database_getters import get_all_chat_history
from emotionality import EmotionalResponse
from plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from helpers import initialize_main, get_component_logger
from helpers.time_helpers import get_time, set_current_time
from used_types import AgentConfig, AgentType

logger = get_component_logger("simulation_simplified", level=logging.INFO)


class TestRunner:
    """
    Simplified TestRunner: processes a set of flags by adding them to the
    plant system's shared queue and then calling process_messages. After
    processing each flag, updates time by a set time_step.
    """
    def __init__(
        self,
        config_path: str = "./json/agent_config.json",
        time_step: timedelta = timedelta(minutes=30),
    ) -> None:
        self.config_path = config_path
        self.time_step = time_step

    def _load_config(self) -> list[dict[str, Any]]:
        with open(self.config_path, "r", encoding="utf-8") as f:
            import json
            config = json.load(f)
        return config["agent_config"]

    def run_agent(self, agent_config: dict[str, Any], input_flags: list[Any]) -> None:
        # Initialize common components
        db, emotion_pipeline, _, _, plant_id = initialize_main()

        # Setup agent
        llm = ChatOpenAI(
            model=agent_config["model_name"],
            temperature=agent_config["temperature"],
        )
        agent_type = AgentType(agent_config["agent_type"])
        capabilities = get_agent_capabilities(agent_type=agent_type)
        tool_manager = ToolManager(capabilities)
        emotional_model = (
            EmotionalResponse(llm=llm, classifier=emotion_pipeline)
            if capabilities.emodel
            else None
        )
        chroma = (
            ChromaManager(collection_name=f"agent_interactions_{agent_config['agent_id']}")
            if capabilities.memory_enabled
            else None
        )
        tool_manager.initialize(llm, db, emotional_model, chroma)
        selected_tools = tool_manager.get_tools()

        # Create agent configuration
        agent_config_obj = AgentConfig(
            agent_id=agent_config["agent_id"],
            plant_type=agent_config["plant_type"],
            llm=llm,
            capabilities=capabilities,
            emotional_model=emotional_model,
            tools=selected_tools,
        )
        agent: PlantAgent = create_agent(agent_config_obj, agent_type)

        # Initialize plant monitoring system and register with system manager
        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            chroma_manager=chroma,
            max_history=15,
            max_keep=5,
            agent_type=agent_type,
            plant_id=plant_id,
        )
        plant_manager = PlantSystemManager()
        plant_manager.add_plant_system(plant_system)

        # Process each flag, update time after each execution
        for flags in input_flags:
            plant_system.shared_queue.put(flags)
            response = plant_system.process_messages(return_message=True)
            logger.info("Response for flags %s: %s", flags, response)
            
            # Update the current time by self.time_step
            current_time = get_time()
            new_time = current_time + self.time_step
            set_current_time(new_time)
            logger.info("Time updated from %s to %s", current_time.strftime("%H:%M:%S"), new_time.strftime("%H:%M:%S"))
            
            time.sleep(1)  # Small delay to prevent overwhelming the system

        # Download messages data from the database; replace with your actual method
        messages = get_all_chat_history(db=db, plant_id=plant_id)  # Placeholder for actual dataset retrieval
        logger.info("Downloaded Messages: %s", messages)

        # Clean up all systems
        plant_manager.stop_all()

    def run_all_agents(self, input_flags: list[Any]) -> None:
        """
        Run all agents in sequence with the provided flags.
        """
        configs = self._load_config()
        for config in configs:
            logger.info("Running agent %s", config["agent_id"])
            self.run_agent(config, input_flags)