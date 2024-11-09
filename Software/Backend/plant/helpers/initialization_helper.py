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

from langchain_openai import ChatOpenAI
from transformers import Pipeline, pipeline

from database.chroma_manager import ChromaManager
from database.database import Database, DatabaseError
from errors.custom_errors import ChromaError, InitializationError
from database.mqtt_manager import MQTTService

from .tool_initializer import initialize_tools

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

    # Initialize tool manager with base dependencies - only needs to happen once
    base_llm = ChatOpenAI(model="gpt-4o-mini")
    initialize_tools(
        chroma=chroma_manager,
        database=db,
        llm_instance=base_llm,
        emotion_model=None
    )
    logger.info("Tool manager initialized with base dependencies")

    return (db, emotion_pipeline, mqtt_service, chroma_manager)
