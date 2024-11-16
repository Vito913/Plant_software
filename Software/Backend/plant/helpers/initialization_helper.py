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
from typing import Any
from transformers import Pipeline, pipeline

from database import ChromaManager, Database, MQTTService
from errors.custom_errors import ChromaError, InitializationError, DatabaseError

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
        logger.error("Error reading Langsmith API key file: %s", e)
        raise InitializationError(
            "langsmith", f"Error reading Langsmith API key file: {e}"
        ) from e
    try:
        with open("./.secrets/key", "r", encoding="utf-8") as f:
            openai_key = f.read().strip()
    except FileNotFoundError as exc:
        logger.error("OpenAI API key file not found.")
        raise InitializationError("openai", "OpenAI API key file not found.") from exc
    except Exception as e:
        logger.error("Error reading OpenAI API key file: %s",e)
        raise InitializationError(
            "openai", f"Error reading OpenAI API key file: {e}"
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

    logger.info("Initializing emotional model...")
    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
    )

    logger.info("Emotional model initialized successfully")

    # Initialize the database
    logger.info("Initializing database...")
    try:
        config_file = open("./.secrets/credentials.json", "r", encoding="utf-8")
    except FileNotFoundError as exc:
        logger.error("Config file not found.")
        raise InitializationError("database", "Config file not found.") from exc
    try:
        logger.info("Checking database...")
        db_credentials:dict[str,Any] = json.load(config_file)
        Database.check_db(db_credentials=db_credentials)
        db: Database = Database.get_instance(credentials=db_credentials)
        logger.info("Database initialized successfully")
    except DatabaseError as e:
        logger.error("Error initializing database: %s", e)
        raise InitializationError("database", f"Error initializing database: {e}") from e

    # Initialize sensors for the plant
    logger.info("Initializing sensors for the plant...")
    sensor_types = [
        "light",
        "humidity",
        "temperature",
        "soil_moisture",
        "color_temperature",
        "light_red",
        "light_green",
        "light_blue",
        "light_clear",
        "shock",
    ]
    plant_id = 1  # Replace with the actual plant_id as needed
    add_sensors_to_plant(db, plant_id, sensor_types)
    logger.info("Sensors initialized successfully")

    # Initialize the MQTT service
    logger.info("Initializing MQTT service...")
    # connect to the MQTT service
    try:
        mqtt_service = MQTTService(host="mqtt", database=db)
        # start the service
        mqtt_service.start()
    except Exception as e:
        raise InitializationError("MQTT", f"Error initializing MQTT service: {e}") from e
    logger.info("MQTT service started successfully")

    try:
        chroma_manager = ChromaManager()
        logger.info("ChromaManager initialized successfully")
    except ChromaError as e:
        raise InitializationError(
            "chroma", f"Error initializing ChromaManager: {e}"
        ) from e

    # initialize sensors for plant
    
    
    return (db, emotion_pipeline, mqtt_service, chroma_manager)

def add_sensors_to_plant(db: Database, plant_id: int, sensor_types: list[str]) -> None:
    """Add sensors to a plant in the database"""
    query = "INSERT IGNORE INTO sensor (plant_id, sensor_type) VALUES (%s, %s)"
    for sensor_type in sensor_types:
        db.execute_query(query, (plant_id, sensor_type))

