"""
TestRunner module.
Processes flags from flags.json file and uses timestamps for running simulations.
"""

import json
import logging
from datetime import datetime
from typing import Any

from langchain_openai import ChatOpenAI

from agent import create_agent, get_agent_capabilities, PlantAgent, ToolManager
from database import ChromaManager
from database.database_getters import get_all_chat_history
from emotionality import EmotionalResponse
from plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from helpers import initialize_main, get_component_logger
from helpers.time_helpers import set_current_time
from used_types import AgentConfig, AgentType
from used_types.flag_types import FlagList

logger = get_component_logger("simulation_simplified", level=logging.INFO)


class TestRunner:
    """TestRunner: processes flags from flags.json file by adding them to the
    plant system's shared queue and then calling process_messages."""
    
    def __init__(
        self,
        config_path: str = "./json/agent_config.json",
        flags_path: str = "./json/flags.json"
    ) -> None:
        self.config_path = config_path
        self.flags_path = flags_path

    def _load_config(self) -> list[dict[str, Any]]:
        with open(self.config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config["agent_config"]

    def _load_flags(self) -> list[dict[str, Any]]:
        with open(self.flags_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def run_agent(self, agent_config: dict[str, Any]) -> None:
        # Initialize common components
        db, emotion_pipeline, _, _, plant_id = initialize_main()

        # Setup agent components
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

        # Create agent configuration and initialize agent
        agent_config_obj = AgentConfig(
            agent_id=agent_config["agent_id"],
            plant_type=agent_config["plant_type"],
            llm=llm,
            capabilities=capabilities,
            emotional_model=emotional_model,
            tools=selected_tools,
        )
        agent: PlantAgent = create_agent(agent_config_obj, agent_type)

        # Initialize plant monitoring system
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

        # Start the plant system
        plant_system.running = True

        try:
            # Process flags from JSON file
            flags_data = self._load_flags()
            
            for flag_entry in flags_data:
                # Update system time and process flags
                current_time = datetime.fromisoformat(flag_entry["flag_time"])
                set_current_time(current_time)
                
                flags = FlagList(flag_entry["flags"])
                plant_system.shared_queue.put(flags)
                response = plant_system.process_messages(return_message=True)
                
                if response:
                    logger.info("Response for flags %s: %s", flags, response)

            # Get final chat history
            messages = get_all_chat_history(db=db, plant_id=plant_id)
            logger.info("Final chat history downloaded. Total messages: %d", len(messages))

        finally:
            # Ensure proper cleanup
            plant_system.running = False
            plant_manager.stop_all()

    def run_all_agents(self) -> None:
        """Run all agents in sequence using flags from flags.json."""
        configs = self._load_config()
        for config in configs:
            logger.info("Running agent %s", config["agent_id"])
            self.run_agent(config)

if __name__ == "__main__":
    runner = TestRunner()
    runner.run_all_agents()