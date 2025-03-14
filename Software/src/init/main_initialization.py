"""Initialization helpers for the plant monitoring system.

This module provides functionality to initialize core system components:
- Database connection and schema
- Plant and sensor configuration
- Language models and API keys
- MQTT service
- Emotion classification pipeline

The initialization process follows a modular pattern where each component
is initialized independently with proper error handling and validation.
"""

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Final

from flask import Flask
from langchain_openai import ChatOpenAI
from transformers.pipelines import Pipeline, pipeline  # type: ignore

from src.agent import PlantAgent
from src.database import ChromaManager, Database, MQTTService
from src.emotionality import EmotionalResponse
from src.errors import DatabaseError, InitializationError
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import AgentProfile, AgentType, DatabaseSchemaValidator, SensorConfig
from src.utils.logging_config import get_component_logger

# Type definitions
type AgentConfig = dict[str, Any]
type InitializedServices = tuple[Database, Pipeline, MQTTService, list[AgentConfig], int]
type DbCredentials = dict[str, str]
type AgentInitialization = tuple[PlantAgent, ChromaManager | None]
type AppThreads = tuple[threading.Thread, threading.Thread]

# Constants
SECRETS_DIR: Final[Path] = Path("./.secrets")
DB_RETRY_DELAY: Final[int] = 15
MAX_DB_RETRIES: Final[int] = 5
CONFIG_DIR: Final[Path] = Path("./json")


# Configure module logger
logger = get_component_logger("initialization", "helpers", level=logging.INFO)


def initialize_main() -> InitializedServices:
    """Initialize main system components.

    Returns:
        Tuple containing:
            - Database connection
            - Emotion pipeline
            - MQTT service
            - List of agent configurations (each is a dictionary)
            - Plant ID

    Raises:
        InitializationError: If any component fails to initialize
        FileNotFoundError: If required config files are missing
        DatabaseError: If database connection fails
    """

    logger.info("Starting system initialization...")

    try:
        # Initialize API keys and LLM
        initialize_language_model()
        emotion_pipeline = initialize_emotion_pipeline()

        # Load agent configuration - returns a list of configs
        configs = get_config()

        if not configs:
            raise InitializationError("Config", "No agent configurations found")

        # Use the first config for plant initialization
        one_config = configs[0]
        logger.debug("Using plant type '%s' from first config", one_config.get("plant_type"))

        # Initialize database and plant configuration
        db = initialize_database()
        plant_id = initialize_plant(db, str(one_config.get("plant_type", "default_plant")))

        # Configure sensors
        sensor_config = SensorConfig()
        add_sensors_to_plant(db, plant_id, sensor_config.types)

        # Initialize MQTT service
        mqtt_service = initialize_mqtt(db, plant_id)

        logger.info(
            "System initialization completed successfully with %s agent configs",
            len(configs),
        )
        return db, emotion_pipeline, mqtt_service, configs, plant_id

    except Exception as e:
        logger.error("System initialization failed: %s", e)
        raise InitializationError("System", str(e)) from e


def initialize_language_model() -> None:
    """Initialize language model API keys and environment.

    Raises:
        FileNotFoundError: If key files are missing
        InitializationError: If environment setup fails
    """
    try:
        # Load API keys
        with open(SECRETS_DIR / "key2", encoding="utf-8") as f:
            langsmith_key = f.read().strip()

        with open(SECRETS_DIR / "key", encoding="utf-8") as f:
            openai_key = f.read().strip()

        os.environ.update(
            {
                "LANGCHAIN_TRACING_V2": "true",
                "LANGCHAIN_API_KEY": langsmith_key,
                "LANGCHAIN_PROJECT": "plant",
                "OPENAI_API_KEY": openai_key,
            }
        )
        logger.info("Language model environment initialized")

    except FileNotFoundError as e:
        raise FileNotFoundError(f"API key file not found: {e.filename}") from e
    except Exception as e:
        raise InitializationError("LanguageModel", str(e)) from e


def initialize_emotion_pipeline() -> Pipeline:
    """Initialize the emotion classification pipeline.

    Returns:
        Initialized emotion classification pipeline

    Raises:
        InitializationError: If pipeline creation fails
    """
    try:
        emotion_pipeline = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        )
        logger.info("Emotion classification pipeline initialized")
        return emotion_pipeline
    except Exception as e:
        raise InitializationError("EmotionPipeline", str(e)) from e


def initialize_database() -> Database:
    """Initialize database connection and validate schema.

    Returns:
        Initialized database connection

    Raises:
        DatabaseError: If connection or validation fails
        FileNotFoundError: If credentials file is missing
    """
    try:
        with open(SECRETS_DIR / "credentials.json", encoding="utf-8") as f:
            raw_credentials = json.load(f)
            db_credentials: dict[str, str] = {str(k): str(v) for k, v in raw_credentials.items()}

        # Validate required credentials
        required_fields = ["host", "user", "password", "database"]
        missing_fields = [field for field in required_fields if field not in db_credentials]
        if missing_fields:
            raise DatabaseError(f"Missing required database credentials: {missing_fields}")

        # Check database connection
        check_database(db_credentials)

        # Initialize database instance
        db = Database.get_instance(credentials=db_credentials)

        # Validate schema using the validator
        validator = DatabaseSchemaValidator.create(db)
        validation_errors = validator.validate_schema()

        if validation_errors:
            error_msg = "\n".join(validation_errors)
            logger.error("Database schema validation failed:\n%s", error_msg)
            raise DatabaseError(f"Schema validation failed:\n{error_msg}")

        logger.info("Database initialized and schema validated successfully")
        return db

    except FileNotFoundError as exc:
        raise FileNotFoundError("Database credentials file not found") from exc
    except Exception as e:
        raise DatabaseError("Database initialization failed") from e


def check_database(
    db_credentials: dict[str, str],
    max_retries: int = MAX_DB_RETRIES,
    delay: int = DB_RETRY_DELAY,
) -> None:
    """Validate database connection and schema.

    Args:
        db_credentials: Database connection credentials
        max_retries: Maximum connection attempts
        delay: Delay between retries in seconds

    Raises:
        DatabaseError: If validation fails after max retries
    """
    for attempt in range(max_retries):
        logger.info(
            "Checking database connection",
            extra={
                "attempt": attempt + 1,
                "max_retries": max_retries,
                "host": db_credentials.get("host", "unknown"),
                "database": db_credentials.get("database", "unknown"),
                "operation": "connection_check",
            },
        )
        start_time = time.time()
        try:
            db = Database.get_instance(db_credentials)
            conn = db.get_connection()

            if conn.is_connected():
                elapsed = time.time() - start_time
                logger.info(
                    "Database connection established",
                    extra={
                        "elapsed_ms": round(elapsed * 1000, 2),
                        "host": db_credentials.get("host", "unknown"),
                        "database": db_credentials.get("database", "unknown"),
                        "status": "success",
                    },
                )

                # Query for tables with timing
                query_start = time.time()
                tables = db.execute_query("SHOW TABLES", params=())
                query_elapsed = time.time() - query_start

                table_count = len(tables) if tables else 0
                logger.debug(
                    "Retrieved database tables",
                    extra={
                        "table_count": table_count,
                        "tables": [t.get("Tables_in_" + db_credentials.get("database", "db"), "unknown") for t in (tables or [])],
                        "query_time_ms": round(query_elapsed * 1000, 2),
                    },
                )
                conn.close()
                return

        except (DatabaseError, InitializationError) as e:
            elapsed = time.time() - start_time
            logger.warning(
                "Database connection attempt failed",
                extra={
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "attempt": attempt + 1,
                    "max_retries": max_retries,
                    "elapsed_ms": round(elapsed * 1000, 2),
                    "host": db_credentials.get("host", "unknown"),
                    "database": db_credentials.get("database", "unknown"),
                    "will_retry": attempt < max_retries - 1,
                },
            )
            if attempt < max_retries - 1:
                logger.info(
                    "Retrying database connection",
                    extra={"retry_delay_sec": delay, "next_attempt": attempt + 2, "max_retries": max_retries},
                )
                time.sleep(delay)
            else:
                logger.error(
                    "Database connection failed permanently after maximum retries",
                    extra={
                        "max_retries": max_retries,
                        "total_elapsed_sec": round((time.time() - start_time) + (attempt * delay), 2),
                        "error_type": type(e).__name__,
                    },
                )
                raise DatabaseError("Database validation failed after maximum retries") from e


def initialize_plant(db: Database, plant_name: str) -> int:
    """Initialize or retrieve plant record.

    Args:
        db: Database connection
        plant_name: Name of the plant to initialize

    Returns:
        ID of initialized plant

    Raises:
        DatabaseError: If database operations fail
        ValueError: If plant ID cannot be retrieved
    """
    logger.info("Initializing plant '%s'", plant_name)

    try:
        # Check for existing plant
        result = db.execute_query("SELECT plant_id FROM plants WHERE plant_name = %s", (plant_name,))
        if result:
            plant_id = int(result[0]["plant_id"])
            if plant_id < 1:
                raise ValueError(f"Invalid plant ID {plant_id} retrieved for '{plant_name}'")
            return plant_id

        db.execute_query("INSERT INTO plants (plant_name) VALUES (%s)", (plant_name,))
        result = db.execute_query("SELECT LAST_INSERT_ID() as plant_id", params=())
        if not result:
            raise ValueError("No plant ID returned after insertion")

        plant_id = int(result[0]["plant_id"])
        if plant_id < 1:
            raise ValueError(f"Invalid plant ID {plant_id} after insertion")
        return plant_id

    except Exception as e:
        raise DatabaseError(f"Failed to initialize plant: {e}") from e


def add_sensors_to_plant(db: Database, plant_id: int, sensor_types: list[str]) -> None:
    """Add sensors to a plant record with validation.

    Args:
        db: Database connection
        plant_id: ID of the target plant
        sensor_types: List of sensor types to add

    Raises:
        DatabaseError: If sensor addition fails
        ValueError: If invalid sensor type or plant_id
    """
    logger.info("Adding sensors to plant %d", plant_id)

    try:
        # Validate plant exists
        plant_result = db.execute_query("SELECT plant_id FROM plants WHERE plant_id = %s", (plant_id,))
        if not plant_result:
            raise ValueError(f"Plant with ID {plant_id} does not exist")

        # Get sensor configuration
        sensor_config = SensorConfig()

        # Check each sensor type against valid configurations
        invalid_sensors = []
        for sensor_type in sensor_types:
            if not sensor_config.validate_sensor_type(sensor_type):
                invalid_sensors.append(sensor_type)

        # Raise error if any invalid sensors were found
        if invalid_sensors:
            raise ValueError(f"Invalid sensor types: {invalid_sensors}")

        # Check existing sensors
        existing_result = db.execute_query("SELECT sensor_type FROM sensor WHERE plant_id = %s", (plant_id,))
        existing_sensors = [row["sensor_type"] for row in (existing_result or [])]

        # Add new sensors
        for sensor_type in sensor_types:
            if sensor_type not in existing_sensors:
                db.execute_query(
                    "INSERT INTO sensor (plant_id, sensor_type) VALUES (%s, %s)",
                    (plant_id, sensor_type),
                )
                logger.info("Added sensor type '%s' to plant %d", sensor_type, plant_id)
            else:
                logger.debug(
                    "Sensor type '%s' already exists for plant %d",
                    sensor_type,
                    plant_id,
                )

        logger.info("Sensor configuration completed for plant %d", plant_id)

    except ValueError as err:
        raise InitializationError("SensorConfig", f"Invalid sensor configuration: {err}") from err
    except Exception as e:
        raise DatabaseError(f"Failed to add sensors: {e}") from e


def get_config() -> list[AgentConfig]:
    """Load agent configuration.

    Returns:
        List of dictionaries containing agent configurations

    Raises:
        FileNotFoundError: If config file is missing
        InitializationError: If config file has invalid format
    """
    try:
        with open(CONFIG_DIR / "agent_config.json", encoding="utf-8") as f:
            configs = json.load(f)

        # Check if the configs are wrapped in a key like "agent_config"
        if isinstance(configs, dict) and "agent_config" in configs:
            configs = configs["agent_config"]

        # Ensure configs is now a list
        if not isinstance(configs, list):
            configs = [configs]

        # Validate each config has required fields
        result: list[AgentConfig] = []
        for i, config in enumerate(configs):
            if not isinstance(config, dict):
                raise InitializationError("Config", f"Configuration at index {i} is not a dictionary")
            result.append(config)  # Explicit casting through the typed list
        logger.info("Loaded %s agent configurations", len(result))
        return result

    except FileNotFoundError as err:
        raise FileNotFoundError("Agent configuration file not found") from err
    except json.JSONDecodeError as e:
        raise InitializationError("Config", f"Invalid JSON in agent_config.json: {e}") from e


def initialize_mqtt(database: Database, plant_id: int) -> MQTTService:
    """Initialize MQTT service.

    Args:
        database: Database connection for MQTT service

    Returns:
        Initialized MQTT service

    Raises:
        InitializationError: If MQTT initialization fails
    """
    try:
        mqtt_service = MQTTService(database, plant_id)
        logger.info("MQTT service initialized")
        return mqtt_service
    except Exception as e:
        raise InitializationError("MQTT", f"Failed to initialize MQTT service: {e}") from e


def initialize_agent_from_config(config: dict[str, Any], db: Database, emotion_pipeline: Pipeline) -> AgentInitialization:
    """Initialize agent and related components from configuration.

    Args:
        config: Agent configuration dictionary
        db: Database connection
        emotion_pipeline: Emotion classification pipeline
        plant_id: Plant ID for the agent

    Returns:
        Tuple containing:
            - Initialized agent
            - ChromaManager instance (or None if memory disabled)

    Raises:
        ValueError: If configuration is invalid
        InitializationError: If agent initialization fails
    """
    from src.agent import ToolManager

    chroma = None
    emotional_model = None

    try:
        logger.info("Initializing agent with ID: %s", config.get("agent_id"))

        # Extract configuration
        model_name = config.get("model_name")
        temperature = config.get("temperature")
        agent_id = config.get("agent_id")
        plant_type = config.get("plant_type")
        agent_type_str = config.get("agent_type")

        if not model_name:
            raise ValueError("model_name cannot be None")
        if agent_id is None:
            raise ValueError("agent_id cannot be None")
        if plant_type is None:
            raise ValueError("plant_type cannot be None")
        # Initialize LLM
        llm = ChatOpenAI(
            model=str(model_name),
            temperature=temperature,
        )

        # Parse agent type
        agent_type = AgentType(agent_type_str)

        # Create agent profile
        agent_profile = AgentProfile(
            agent_type=agent_type,
            agent_id=agent_id,
            plant_type=plant_type,
            llm=llm,
        )

        # Initialize emotional model if needed
        capabilities = AgentProfile.get_capabilities_for_type(agent_type)

        if capabilities["emodel"]:
            emotional_model = EmotionalResponse(
                llm=llm,
                classifier=emotion_pipeline,
            )
            agent_profile.emotional_model = emotional_model

        # Initialize memory if needed
        if capabilities["memory_enabled"]:
            chroma = ChromaManager(collection_name=f"agent_interactions_{agent_id}")

        # Initialize tools
        tool_manager = ToolManager(agent_profile)
        tool_manager.initialize(llm, db, emotional_model, chroma)
        agent_profile.tools = tool_manager.get_tools()
        # Create the agent
        agent = PlantAgent(agent_profile)

        logger.info(
            "Agent initialization complete",
            extra={
                "agent_id": agent_id,
                "agent_type": agent_type.value,
                "tool_count": len(agent_profile.tools) if agent_profile.tools else 0,
            },
        )

        return agent, chroma

    except Exception as e:
        raise InitializationError("Agent", f"Failed to initialize agent: {e}") from e


def setup_monitoring_system(
    db: Database,
    agent: PlantAgent,
    chroma_manager: ChromaManager | None,
    plant_id: int,
    max_history: int = 15,
    max_keep: int = 5,
) -> PlantMonitoringSystem:
    """Setup plant monitoring system for an agent.

    Args:
        db: Database connection
        agent: Initialized plant agent
        chroma_manager: ChromaManager instance (or None)
        plant_id: Plant ID for monitoring
        max_history: Maximum history to keep
        max_keep: Maximum items to keep

    Returns:
        Initialized PlantMonitoringSystem
    """
    try:
        plant_system = PlantMonitoringSystem(
            db=db,
            agent=agent,
            chroma_manager=chroma_manager,
            max_history=max_history,
            max_keep=max_keep,
            plant_id=plant_id,
        )

        logger.info("Plant monitoring system initialized for plant ID: %s", plant_id)
        return plant_system

    except Exception as e:
        raise InitializationError("Monitoring", f"Failed to setup monitoring system: {e}") from e


def initialize_app_and_services(mqtt_service: MQTTService, plant_manager: PlantSystemManager) -> AppThreads:
    """Initialize Flask app and service threads.

    Args:
        db: Database connection
        mqtt_service: Initialized MQTT service
        plant_manager: Plant system manager

    Returns:
        Tuple containing:
            - MQTT service thread
            - API thread
    """
    try:
        # Initialize Flask app
        app = Flask(__name__)

        # Import here to avoid circular imports
        from src.api.api import setup_routes

        setup_routes(plant_manager, app)

        # Start MQTT service thread
        mqtt_thread = threading.Thread(target=mqtt_service.start, daemon=True)
        mqtt_thread.start()
        logger.info("MQTT service thread started", extra={"thread_id": mqtt_thread.ident})

        # Create API thread
        api_thread = threading.Thread(target=app.run, kwargs={"host": "0.0.0.0", "port": 5000}, daemon=True)

        return mqtt_thread, api_thread

    except Exception as e:
        raise InitializationError("AppServices", f"Failed to initialize app and services: {e}") from e
