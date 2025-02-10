"""Test runner for running agents with simulated time and flag tracking."""

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Any

from flask import Flask
from langchain_openai import ChatOpenAI


from agent import PlantAgent, ToolManager, create_agent, get_agent_capabilities
from database import ChromaManager
from emotionality import EmotionalResponse
from frontend.api import setup_routes
from helpers import initialize_main
from plant_monitoring import PlantMonitoringSystem, PlantSystemManager, load_flags_from_file
from used_types import AgentCapabilities, AgentConfig, AgentType


logger = logging.getLogger(__name__)




class TestRunner:
    """Handles running agents with simulated time and flag tracking."""

    def __init__(
        self,
        config_path: str = "./json/agent_config.json",
        flags_file: str = "./json/flags.json",
        time_step: timedelta = timedelta(minutes=30),
    ) -> None:
        """

        Initialize the test runner.

        Args:
            config_path: Path to agent configuration file
            flags_file: Path to flags file for saving/loading flags
            time_step: Time increment between checks
        """
        self.config_path = config_path
        self.flags_file = flags_file
        self.time_step = time_step

    def _load_config(self) -> list[dict[str, Any]]:
        """Load agent configurations from file."""
        with open(self.config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config["agent_config"]

    def run_agent(
        self, agent_config: dict[str, Any], replay_flags: bool = False
    ) -> None:
        """
        Run a single agent with the given configuration.

        Args:
            agent_config: Configuration for the agent
            replay_flags: Whether to replay flags from a previous run
        """
        # Initialize components
        db, emotion_pipeline, mqtt_service, _ = initialize_main()
        app = Flask(__name__)

        # Setup agent
        llm = ChatOpenAI(
            model=agent_config["model_name"],
            temperature=agent_config["temperature"],
        )

        agent_type = AgentType(agent_config["agent_type"])
        capabilities: AgentCapabilities = get_agent_capabilities(agent_type=agent_type)
        tool_instances = ToolManager(capabilities)

        if capabilities.emodel:
            emotional_model = EmotionalResponse(llm=llm, classifier=emotion_pipeline)
        else:
            emotional_model = None

        if capabilities.memory_enabled:
            chroma = ChromaManager(
                collection_name=f"agent_interactions_{agent_config['agent_id']}"
            )
        else:
            chroma = None

        tool_instances.initialize(llm, db, emotional_model, chroma)
        selected_tools = tool_instances.get_tools()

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

        # Initialize plant monitoring system
        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            chroma_manager=chroma,
            max_history=15,
            max_keep=5,
            agent_type=agent_type,
        )

        plant_manager = PlantSystemManager()
        plant_manager.add_plant_system(plant_system)

        # Setup API routes
        setup_routes(plant_manager, app)

        # Start API thread
        api_thread = threading.Thread(
            target=app.run, kwargs={"host": "0.0.0.0", "port": 5000}, daemon=True
        )
        api_thread.start()

        try:
            if replay_flags:
                # Replay flags from previous run
                flags_data = load_flags_from_file(self.flags_file)
                if flags_data:
                    for flags, flag_time_str in flags_data:
                        # Set the time to match when the flag was originally generated
                        TimeManager.set_time(datetime.fromisoformat(str(flag_time_str)))

                        # Add flags to the shared queue for processing
                        plant_system.shared_queue.put(flags)
                        # Process messages with the flags
                        plant_system.process_messages(
                            return_message=True, update_time=True
                        )
                        time.sleep(1)  # Small delay to prevent overwhelming
            else:
                # Start the plant monitoring system
                started_event = threading.Event()
                plant_system.run(started_event=started_event)
                started_event.wait()  # Wait for system to start

                # Let it run until interrupted
                try:
                    while True:
                        time.sleep(1)
                        TimeManager.advance_time(self.time_step)
                except KeyboardInterrupt:
                    logger.info("Test run interrupted")

        except KeyboardInterrupt:
            logger.info("Test run interrupted")
        finally:
            plant_manager.stop_all()
            if api_thread.is_alive():
                api_thread.join()

    def run_all_agents(self, replay_flags: bool = False) -> None:
        """
        Run all agents in sequence.

        Args:
            replay_flags: Whether to replay flags from previous runs
        """
        configs = self._load_config()
        for config in configs:
            logger.info("Running agent %s", config["agent_id"])
            self.run_agent(config, replay_flags)
