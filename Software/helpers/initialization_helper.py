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
import time
from typing import Any
from transformers import Pipeline, pipeline

from database import ChromaManager, Database, MQTTService
from errors import InitializationError, DatabaseError

logger = logging.getLogger(__name__)

def initialize_main() -> tuple[Database, Pipeline, MQTTService, ChromaManager]:
    """
    Initialize the main components of the system
    the database, the emotional model, and the MQTT service.
    """

    # Initialize langchain and open ai api keys
    initialize_language_model()


    emotion_pipeline = initialize_emotion_pipeline()
    
    db = initialize_database()
    
    
    # Initialize sensors for the plant
 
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

    # Initialize the ChromaManager for vector storage
    chroma_manager = initialize_chroma_manager()

    # Initialize the MQTT service
    logger.info("Initializing MQTT service...")
    mqtt_service = initialize_mqtt(db)

    # initialize sensors for plant
    
    
    return (db, emotion_pipeline, mqtt_service, chroma_manager)

def add_sensors_to_plant(db: Database, plant_id: int, sensor_types: list[str]) -> None:
    """Add sensors to a plant in the database"""
    logger.info("Initializing sensors for the plant...")
    query = "INSERT IGNORE INTO sensor (plant_id, sensor_type) VALUES (%s, %s)"
    for sensor_type in sensor_types:
        db.execute_query(query, (plant_id, sensor_type))


def initialize_language_model() -> None:
    
    logger.debug("Initializing langsmith...")
    # Loads langsmith API key for tracking and testing
    with open("./.secrets/key2", "r", encoding="utf-8") as f:
        langsmith = f.read().strip()
   
    logger.debug("Initializing openai key...")
    with open("./.secrets/key", "r", encoding="utf-8") as f:
        openai_key = f.read().strip()

    # Set up environment variables for LangChain
    os.environ.update(
        {
            "LANGCHAIN_TRACING_V2": "true",
            "LANGCHAIN_API_KEY": langsmith,
            "LANGCHAIN_PROJECT": "plant",
            "OPENAI_API_KEY": openai_key,
        }
    )
    

def initialize_emotion_pipeline() -> Pipeline:
    """Initialize the emotion classification pipeline"""
    logger.info("Initializing emotional model...")
    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
    )
    logger.info("Emotional model initialized successfully")
    return emotion_pipeline

def initialize_database() -> Database:
    
    config_file = open("./.secrets/credentials.json", "r", encoding="utf-8")

    logger.info("Checking database...")
    db_credentials:dict[str,Any] = json.load(config_file)
    
    check_database(db_credentials=db_credentials)

    db: Database = Database.get_instance(credentials=db_credentials)

    logger.info("Database initialized successfully")

    return db


def check_database(db_credentials: dict[str, Any], max_retries:int = 5, delay:int = 15) -> None:
    """Check the database connection"""

    for attempt in range(max_retries):
        logger.info("Checking database connection (Attempt %d/%d)", attempt + 1, max_retries)
        try:
            db = Database.get_instance(db_credentials)
            connection = db.get_connection()
            if connection.is_connected():
                logger.info("Connected to the database")
                tables = db.execute_query("SHOW TABLES", params=())
                logger.info("Tables: %s", tables)
                connection.close()

        except (DatabaseError, InitializationError) as e:
            logger.warning("Database still not finished initializing: %s", e)
            if attempt < max_retries - 1:
                time.sleep(delay)
            else:
                raise DatabaseError(
                    "Failed to connect to the database after maximum retries"
                ) from e


def initialize_mqtt(database:Database) -> MQTTService:
    """Initialize the MQTT service"""
    logger.info("Initializing MQTT service...")
    mqtt_service = MQTTService(database)
    logger.info("MQTT service initialized successfully")
    return mqtt_service


def initialize_chroma_manager() -> ChromaManager:
    """Initialize the ChromaManager for vector storage"""

    chroma_manager = ChromaManager()
    logger.info("ChromaManager initialized successfully")
    return chroma_manager