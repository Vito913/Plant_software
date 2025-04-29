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
from logging import Logger
import os
from pathlib import Path
import threading
import time
from typing import Any, Final

from flask import Flask
from langchain_openai import ChatOpenAI
from transformers.pipelines import pipeline
from transformers.pipelines.base import Pipeline

from src.agent import PlantAgent, ToolManager
from src.api.api import setup_routes
from src.database import ChromaManager, Database, MQTTService
from src.emotionality import EmotionalResponse
from src.errors import DatabaseError, InitializationError
from src.plant_monitoring import PlantSystemManager
from src.used_types import AgentProfile, AgentType, DatabaseSchemaValidator, SensorConfig

# Type definitions
type AgentConfig = dict[str, Any]
type InitializedServices = tuple[Database, Pipeline, MQTTService | None, list[AgentConfig], int]
type DbCredentials = dict[str, str]
type AppThreads = tuple[threading.Thread | None, threading.Thread]

# Constants
SECRETS_DIR: Final[Path] = Path("./.secrets")
DB_RETRY_DELAY: Final[int] = 15
MAX_DB_RETRIES: Final[int] = 5
CONFIG_DIR: Final[Path] = Path("./configs")


def get_collection_name() -> str:
    """Get the collection name from environment variables or use a default value."""
    return os.getenv("CHROMA_COLLECTION_NAME", "agent_interactions_")


def initialize_main(logger: Logger, *, dry_run: bool = False) -> InitializedServices:
    """Initialize main system components.

    Args:
        logger: Logger instance
        dry_run: Whether to skip MQTT service initialization (for simulation mode)

    Returns:
        Tuple[Database, Pipeline, MQTTService, list[AgentConfig], int]: output tuple containing:
            - Database connection
            - Emotion classification pipeline
            - MQTT service instance (or None if skip_mqtt is True)
            - List of agent configurations
            - Plant ID for the initialized plant

    Raises:
        InitializationError: If any component fails to initialize
        FileNotFoundError: If required config files are missing
        DatabaseError: If database connection fails
    """
    logger.info("Starting system initialization...")

    try:
        # Initialize API keys and LLM
        initialize_language_model(logger=logger)
        emotion_pipeline = initialize_emotion_pipeline(logger=logger)

        # Load agent configuration - returns a list of configs
        configs = get_config(logger=logger)

        if not configs:
            raise InitializationError(component="Config", message="No agent configurations found")

        # Use the first config for plant initialization
        one_config = configs[0]
        logger.debug("Using plant type '%s' from first config", one_config.get("plant_type"))
        verbose = bool(logger.level == 10)

        # Initialize database and plant configuration
        db = initialize_database(logger=logger)
        plant_id = initialize_plant(
            db=db,
            plant_name=str(one_config.get("plant_type")),
            logger=logger,
        )

        # Initialize MQTT service unless skipped (for simulation mode)
        mqtt_service = None
        if not dry_run:
            try:
                mqtt_service = MQTTService(database=db, plant_id=plant_id, verbose=verbose)
                logger.info("MQTT service initialized")
            except Exception as e:
                raise InitializationError(component="MQTT", message=f"Failed to initialize MQTT service: {e}") from e
        else:
            logger.info("MQTT service initialization skipped (simulation mode)")

    except Exception as e:
        logger.exception("System initialization failed")
        raise InitializationError(component="System", message=str(e)) from e
    else:
        return db, emotion_pipeline, mqtt_service, configs, plant_id


def initialize_language_model(logger: Logger) -> None:
    """Initialize language model API keys and environment.

    Args:
        logger: Logger instance

    Raises:
        FileNotFoundError: If key files are missing
    """
    try:
        # Load API keys
        with Path.open(SECRETS_DIR / "key2", encoding="utf-8") as f:
            langsmith_key = f.read().strip()

        with Path.open(SECRETS_DIR / "key", encoding="utf-8") as f:
            openai_key = f.read().strip()

        os.environ.update(
            {
                "LANGCHAIN_TRACING_V2": "false",
                "LANGCHAIN_API_KEY": langsmith_key,
                "LANGCHAIN_PROJECT": "plant",
                "OPENAI_API_KEY": openai_key,
            },
        )
        logger.info("Language model environment initialized")

    except FileNotFoundError as e:
        msg = f"API key file not found: {e.filename}"
        raise FileNotFoundError(msg) from e


def initialize_emotion_pipeline(logger: Logger) -> Pipeline:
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
    except Exception as e:
        raise InitializationError(component="EmotionPipeline", message=str(e)) from e
    else:
        return emotion_pipeline


def initialize_database(logger: Logger) -> Database:
    """Initialize database connection and validate schema.

    Returns:
        Initialized database connection

    Raises:
        DatabaseError: If connection or validation fails
        FileNotFoundError: If credentials file is missing
    """
    verbose = bool(logger.level == 10)
    try:
        with Path.open(SECRETS_DIR / "credentials.json", encoding="utf-8") as f:
            raw_credentials = json.load(f)
            db_credentials: dict[str, str] = {str(k): str(v) for k, v in raw_credentials.items()}
        # Validate required credentials
        required_fields = ["host", "user", "password", "database"]
        missing_fields = [field for field in required_fields if field not in db_credentials]

        if missing_fields:
            raise DatabaseError(message=f"Missing required database credentials: {missing_fields}")

        # Check database connection
        check_database(logger=logger, db_credentials=db_credentials)

        # Initialize database instance
        db = Database.get_instance(credentials=db_credentials, verbose=verbose)

        # Validate schema using the validator
        validator = DatabaseSchemaValidator.create(db=db)
        validation_errors = validator.validate_schema()

        if validation_errors:
            error_msg = "\n".join(validation_errors)
            logger.error("Database schema validation failed:\n%s", error_msg)
            raise DatabaseError(message=f"Schema validation failed:\n{error_msg}")

    except FileNotFoundError as exc:
        msg = "Database credentials file not found"
        raise FileNotFoundError(msg) from exc
    except DatabaseError as e:
        raise DatabaseError(message="Database initialization failed") from e
    else:
        logger.info("Database initialized and schema validated successfully")
        return db


def check_database(
    logger: Logger,
    db_credentials: dict[str, str],
    max_retries: int = MAX_DB_RETRIES,
    delay: int = DB_RETRY_DELAY,
) -> None:
    """Validate database connection and schema.

    Args:
        logger: Logger instance
        db_credentials: Database connection credentials
        max_retries: Maximum connection attempts
        delay: Delay between retries in seconds

    Raises:
        DatabaseError: If validation fails after max retries
    """
    for attempt in range(max_retries):
        logger.info("Checking database connection")
        try:
            verbose = bool(logger.level == 10)
            db = Database.get_instance(db_credentials, verbose=verbose)
            conn = db.get_connection()

            if conn.is_connected():
                logger.info("Database connection established")

                tables = db.execute_query("SHOW TABLES", params=())

                logger.debug("Retrieved database tables: %s", tables)
                conn.close()

        except (DatabaseError, InitializationError):
            logger.warning("Database connection attempt failed")
            if attempt < max_retries - 1:
                logger.info("Retrying database connection")
                time.sleep(delay)
            else:
                logger.exception("Database connection failed permanently after maximum retries")
        else:
            break


def initialize_plant(db: Database, plant_name: str, logger: Logger) -> int:
    """Initialize or retrieve plant record."""
    logger.info("Initializing plant '%s'", plant_name)

    try:
        # Check for existing plant
        result = db.execute_query("SELECT plant_id FROM plants WHERE plant_name = %s", (plant_name,))
        if result:
            plant_id = result[0]["plant_id"]
            logger.info("Found existing plant with ID %s", plant_id)
            return plant_id

        # Try to insert with ID=1 first (for the first plant in system)
        try:
            # This will fail if ID 1 already exists but isn't this plant
            db.execute_query("INSERT INTO plants (plant_id, plant_name) VALUES (1, %s)", (plant_name,))
            logger.info("Created new plant with explicit ID 1")
            plant_id = 1
        except DatabaseError as err:
            # Fall back to auto-increment if ID 1 is taken
            logger.info("Could not use ID 1, falling back to auto-increment")
            db.execute_query("INSERT INTO plants (plant_name) VALUES (%s)", (plant_name,))
            result = db.execute_query("SELECT LAST_INSERT_ID() as plant_id", params=())

            if not result or "plant_id" not in result[0]:
                msg = "No plant ID returned after insertion"
                raise ValueError(msg) from err

            plant_id = result[0]["plant_id"]
            logger.info("Created new plant with auto-assigned ID %s", {plant_id})

    except ValueError as e:
        raise DatabaseError(message=f"Failed to initialize plant: {e}") from e
    else:
        add_sensors_to_plant(
            db=db,
            plant_id=plant_id,
            logger=logger,
        )
        return plant_id


def add_sensors_to_plant(db: Database, plant_id: int, logger: Logger) -> None:
    """Add sensors to a plant record with validation.

    Args:
        db: Database connection
        plant_id: ID of the target plant
        logger: Logger instance
    Raises:
        DatabaseError: If sensor addition fails
        ValueError: If invalid sensor type or plant_id
    """
    logger.info("Adding sensors to plant %d", plant_id)

    try:
        # Validate plant exists
        plant_result = db.execute_query("SELECT plant_id FROM plants WHERE plant_id = %s", (plant_id,))
        if not plant_result:
            msg = f"Plant with ID {plant_id} does not exist"
            raise ValueError(msg) from None

        # Get sensor configuration
        sensor_config = SensorConfig()

        # Check each sensor type against valid configurations using list comprehension
        invalid_sensors = [sensor_type for sensor_type in sensor_config.types if not sensor_config.validate_sensor_type(sensor_type)]

        # Raise error if any invalid sensors were found
        if invalid_sensors:
            msg = f"Invalid sensor types: {invalid_sensors}"
            raise ValueError(msg)

        # Check existing sensors
        existing_result = db.execute_query(
            "SELECT sensor_type FROM sensor WHERE plant_id = %s",
            (plant_id,),
        )
        existing_sensors = [row["sensor_type"] for row in (existing_result or [])]

        # Add new sensors
        for sensor_type in sensor_config.types:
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
        raise InitializationError(component="SensorConfig", message=f"Invalid sensor configuration: {err}") from err
    except Exception as e:
        raise DatabaseError(message=f"Failed to add sensors: {e}") from e


def get_config(logger: Logger) -> list[AgentConfig]:
    """Load agent configuration.

    Args:
        logger: Logger instance
    Returns:
        List of dictionaries containing agent configurations

    Raises:
        FileNotFoundError: If config file is missing
        InitializationError: If config file has invalid format
    """
    try:
        with Path.open(CONFIG_DIR / "agent_config.json", encoding="utf-8") as f:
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
                raise InitializationError(component="Config", message=f"Configuration at index {i} is not a dictionary")
            result.append(config)

    except FileNotFoundError as err:
        raise InitializationError(component="Config", message="Agent configuration file not found") from err
    except json.JSONDecodeError as e:
        raise InitializationError(component="Config", message=f"Invalid JSON in agent_config.json: {e}") from e
    else:
        logger.info("Loaded %s agent configurations", len(result))
        return result


def initialize_agent_from_config(
    config: dict[str, Any],
    db: Database,
    emotion_pipeline: Pipeline,
    plant_id: int,
    logger: Logger,
    *,
    simulation_mode: bool = False,
) -> PlantAgent:
    """Initialize agent and related components from configuration.

    Args:
        config: Agent configuration dictionary
        db: Database connection
        emotion_pipeline: Emotion classification pipeline
        plant_id: Plant ID for the agent
        logger: Logger instance
        simulation_mode: Whether to enable simulation mode
    Returns:
        - Initialized agent

    Raises:
        ValueError: If configuration is invalid
        InitializationError: If agent initialization fails
    """
    logger.info("Initializing agent with ID: %s", config.get("agent_id"))

    # Extract configuration
    model_name = config.get("model_name")
    temperature = config.get("temperature")
    agent_id = config.get("agent_id")
    plant_type = config.get("plant_type")
    agent_type_str = config.get("agent_type")

    if not model_name:
        msg = "model_name cannot be None"
        raise ValueError(msg)
    if agent_id is None:
        msg = "agent_id cannot be None"
        raise ValueError(msg)
    if plant_type is None:
        msg = "plant_type cannot be None"
        raise ValueError(msg)
    # Initialize LLM
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
    )

    # Parse agent type
    agent_type = AgentType(value=str(agent_type_str))

    # Create agent profile
    agent_profile = AgentProfile(
        agent_type=agent_type,
        agent_id=int(agent_id),
        plant_id=plant_id,
        plant_type=str(plant_type),
        llm=llm,
    )
    verbose = bool(logger.level == 10)

    # Initialize emotional model if needed
    capabilities = agent_profile.capabilities

    if capabilities["emodel"]:
        agent_profile.emotional_model = EmotionalResponse(
            llm=llm,
            classifier=emotion_pipeline,
            verbose=verbose,
        )

    # Initialize memory if needed
    if capabilities["memory_enabled"]:
        agent_profile.chroma = ChromaManager(
            collection_name=f"{get_collection_name()}{agent_id}",
            verbose=verbose,
        )
    # Initialize tools
    tool_manager = ToolManager(
        profile=agent_profile,
        verbose=verbose,
        database=db,
        simulation_mode=simulation_mode,
    )
    agent_profile.tools = tool_manager.get_tools()
    # Create the agent
    agent = PlantAgent(profile=agent_profile, verbose=verbose)

    logger.info("Agent initialization complete")
    return agent


def initialize_app_and_services(
    mqtt_service: MQTTService | None,
    plant_manager: PlantSystemManager,
    logger: Logger,
) -> AppThreads:
    """Initialize Flask app and service threads.

    Args:
        db: Database connection
        mqtt_service: Initialized MQTT service
        plant_manager: Plant system manager
        logger: Logger instance

    Returns:
        Tuple containing:
            - MQTT service thread
            - API thread
    """
    mqtt_thread = None
    try:
        # Initialize api
        app = Flask(__name__)
        setup_routes(plant_manager, app, logger.level)
        # Create API thread
        api_thread = threading.Thread(target=app.run, kwargs={"host": "0.0.0.0", "port": 5000}, daemon=True)
        # Start API thread
        api_thread.start()
        logger.info("API thread started")
        # Start MQTT service thread
        if mqtt_service:
            mqtt_thread = threading.Thread(target=mqtt_service.start, daemon=True)
            mqtt_thread.start()
            logger.info("MQTT service thread started")
        else:
            logger.warning("MQTT service is not initialized, skipping MQTT thread start.")

    except Exception as e:
        raise InitializationError(component="AppServices", message=f"Failed to initialize app and services: {e}") from e
    else:
        return mqtt_thread, api_thread
