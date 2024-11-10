"""
Initialize the main components of the system.
This function sets up and initializes all core components required for the plant software system:
- Loads and sets up API keys for Langsmith and OpenAI
- Initializes the database connection
- Sets up MQTT service
- Initializes emotion classification pipeline
- Sets up ChromaManager for vector storage
- Initializes tool manager with base dependencies
Returns:
    tuple[Database, Pipeline, MQTTService, ChromaManager]: A tuple containing:
        - Database: Initialized database connection instance
        - Pipeline: Emotion classification pipeline
        - MQTTService: Initialized MQTT service instance 
        - ChromaManager: Vector storage manager instance
Raises:
    InitializationError: If initialization fails for any component, with details about:
        - "langsmith": Issues with Langsmith API key
        - "openai": Issues with OpenAI API key
        - "database": Database connection/configuration issues
        - "MQTT": MQTT service initialization problems
        - "chroma": ChromaManager initialization issues
    FileNotFoundError: If required configuration files are not found
    DatabaseError: If database initialization fails
    ChromaError: If ChromaManager initialization fails"""
import json
import logging
import os
from typing import Callable

from langchain_openai import ChatOpenAI
from transformers import Pipeline, pipeline

from agent.agent_customisation import get_agent_capabilities
from agent.agent_tools import ToolManager
from agent.agent_types import AgentConfig, AgentType
from agent.emotional_model import EmotionalResponse
from database.chroma_manager import ChromaManager
from database.database import Database, DatabaseError
from errors.custom_errors import ChromaError, InitializationError
from database.mqtt_manager import MQTTService

logger = logging.getLogger(__name__)

def initialize_main() -> tuple[Database, Pipeline, MQTTService, ChromaManager]:
    """
    Initialize the main components of the system
    the database, the emotional model, and the MQTT service.
    """

    # Loads langsmith API key for tracking and testing
    try:
        with open("./.secrets/key2", "r", encoding="utf-8") as f:
            langsmith = f.read().strip()
    except FileNotFoundError as exc:
        logger.error("Langsmith API key file not found. Exiting.")
        raise InitializationError("langsmith", "Langsmith API key file not found.") from exc
    except Exception as e:
        logger.error("Error reading Langsmith API key file: %s", str(e))
        raise InitializationError(
            "langsmith", f"Error reading Langsmith API key file: {str(e)}"
        ) from e
    try:
        with open("./.secrets/key", "r", encoding="utf-8") as f:
            openai_key = f.read().strip()
    except FileNotFoundError as exc:
        logger.error("OpenAI API key file not found.")
        raise InitializationError("openai", "OpenAI API key file not found.") from exc
    except Exception as e:
        logger.error("Error reading OpenAI API key file: %s", str(e))
        raise InitializationError(
            "openai", f"Error reading OpenAI API key file: {str(e)}"
        ) from e
    # Set up environment variables for LangChain
    os.environ.update(
        {
            "LANGCHAIN_TRACING_V2": "true",
            "LANGCHAIN_API_KEY": langsmith,
            "LANGCHAIN_PROJECT": "plant",
            "OPENAI_API_KEY": openai_key,
        }
    )

    # Initialize the database
    logger.info("Initializing database...")
    try:
        config_file = open("./.secrets/credentials.json", "r", encoding="utf-8")
    except FileNotFoundError as exc:
        logger.error("Config file not found.")
        raise InitializationError("database", "Config file not found.") from exc
    try:
        logger.info("Checking database...")
        db_credentials = json.load(config_file)
        Database.check_db(db_credentials=db_credentials)
        db = Database.get_instance(config_file)
        logger.info("Database initialized successfully")
    except DatabaseError as e:
        logger.error("Error initializing database: %s", str(e))
        raise InitializationError("database", f"Error initializing database: {str(e)}") from e

    # Initialize the MQTT service
    logger.info("Initializing MQTT service...")
    # connect to the MQTT service
    try:
        mqtt_service = MQTTService(host="mqtt", database=db)
        # start the service
        mqtt_service.start()
    except Exception as e:
        raise InitializationError("MQTT", f"Error initializing MQTT service: {str(e)}") from e
    logger.info("MQTT service started successfully")

    logger.info("Initializing emotional model...")
    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )

    logger.info("Emotional model initialized successfully")

    try:
        chroma_manager = ChromaManager()
        logger.info("ChromaManager initialized successfully")
    except ChromaError as e:
        raise InitializationError(
            "chroma", f"Error initializing ChromaManager: {str(e)}"
        ) from e

    return (db, emotion_pipeline, mqtt_service, chroma_manager)

def create_agent_dependencies(
    config: dict,
    emotion_pipeline,
    db,  
    chroma
) -> tuple[AgentConfig, list[Callable]]:
    """Creates agent dependencies based on agent type"""
    # Initialize base LLM
    llm = ChatOpenAI(
        model=config['model_name'],
        temperature=config['temperature'],
    )

    # Get agent capabilities
    agent_type = AgentType(config['agent_type'])
    capabilities = get_agent_capabilities(agent_type)
    
    # Initialize tool manager with minimum requirements
    tool_manager = ToolManager()
    tool_manager.initialize(
        database=db,
        llm_instance=llm,
        chroma=None,  # Will be set later if needed
        emotion_model=None,  # Will be set later if needed
    )

    # Initialize optional components based on capabilities
    emotional_model = None

    if capabilities.pad_values or capabilities.pad_text:
        emotional_model = EmotionalResponse(llm=llm, classifier=emotion_pipeline)
        tool_manager.initialize(emotion_model=emotional_model)

    if capabilities.memory_enabled:
        tool_manager.initialize(chroma=chroma)
        selected_tools = tool_manager.get_all_tools()
    else:
        selected_tools = tool_manager.get_basic_tools()
    # Create agent configuration
    agent_config = AgentConfig(
        plant_id=config['plant_id'],
        plant_type=config['plant_type'],
        llm=llm,
        capabilities=capabilities,
        emotional_model=emotional_model,
        chroma_manager=chroma if capabilities.memory_enabled else None,
    )

    return agent_config, selected_tools
