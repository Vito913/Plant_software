"""API module for the plant monitoring system.

This module provides HTTP endpoints for interacting with the plant system,
including chat functionality, sensor data retrieval, and system status checks.
It handles request validation, error responses, and communicates with the
plant monitoring system components.
"""

import datetime

from flask import Flask, Response, jsonify, request

from src.database import Database, get_all_chat_history, get_all_sensor_information
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import FlagList
from src.utils.logging_config import get_component_logger

type AgentValidation = tuple[PlantMonitoringSystem | None, tuple[Response, int] | None]

type ChatInputValidation = tuple[tuple[int, str, PlantMonitoringSystem] | None, tuple[Response, int] | None]


def validate_agent(plant_manager: PlantSystemManager, agent_id: int) -> AgentValidation:
    """Validates agent and returns plant system or error response."""
    try:
        plant_system = plant_manager.get_plant_system(agent_id=agent_id)
        if not plant_system:
            return None, (jsonify({"error": "No plant system found for the given Agent ID"}), 404)

    except ValueError:
        return None, (jsonify({"error": "Invalid agent ID format"}), 400)
    else:
        return plant_system, None


def chat_input_validation(data: dict, plant_manager: PlantSystemManager) -> ChatInputValidation:
    """Validates chat input data."""
    if not data or not isinstance(data, dict):
        return None, (jsonify({"error": "Invalid request format"}), 400)
    try:
        agent_id = int(data.get("agent_id", 0))
    except (ValueError, TypeError):
        return None, (jsonify({"error": "Agent ID must be an integer"}), 400)

    if not agent_id:
        return None, (jsonify({"error": "Agent ID is required"}), 400)

    message = data.get("message")
    if message is None:
        return None, (jsonify({"error": "Message is required"}), 500)

    message = str(message)
    if not message:
        return None, (jsonify({"error": "Message cannot be empty"}), 400)

    plant_system = validate_agent(plant_manager=plant_manager, agent_id=agent_id)
    if not plant_system[0]:
        return None, plant_system[1]

    return (agent_id, message, plant_system[0]), None


def setup_routes(plant_manager: PlantSystemManager, app: Flask, logger_level: int) -> None:
    """Sets up the routes for the API."""
    logger = get_component_logger(
        component="api",
        name=None,
        tqdm_compatible=False,
        level=logger_level,
    )

    @app.route("/chat", methods=["POST"])
    def chat() -> tuple[Response, int]:
        """Handles incoming chat messages."""
        message = ""
        agent_id = None
        plant_system = None
        try:
            data = request.get_json()
            validator = chat_input_validation(data=data, plant_manager=plant_manager)
            if error := validator[1]:
                return error
            if validator[0]:
                agent_id, message, plant_system = validator[0]

            # Ensure message has the correct format
            message_obj = FlagList(["hi"], message=message)

            logger.info("Processing chat message for AgentID %s: %s", agent_id, message_obj)
            if plant_system:
                # Add to shared queue
                plant_system.shared_queue.put(message_obj)
                # Process and get response
                response = plant_system.process_messages(
                    return_message=True,
                    save_to_file=True,
                    run_id=plant_system.agent.profile.agent_type,
                )
                if response:
                    return jsonify({"response": response}), 200
                return jsonify({"status": "processing"}), 202
            return jsonify({"error": "Plant system not found"}), 404

        except ValueError as e:
            logger.exception("Chat value error")
            return jsonify({"error": f"Chat value error: {e}"}), 400
        except KeyError as e:
            logger.exception("Chat key error")
            return jsonify({"error": f"Missing required field: {e}"}), 400

    @app.route("/health", methods=["GET"])
    def health_check() -> tuple[Response, int]:
        """Health check endpoint."""
        try:
            return jsonify({"status": "ok"}), 200
        except Exception:
            logger.exception("Health check error")
            return jsonify({"error": "Service unhealthy"}), 500

    @app.route("/chat/history", methods=["GET"])
    def get_chat() -> tuple[Response, int]:
        """Retrieves chat history for a specific agent."""
        try:
            agent_id_param = request.args.get("agent_id")
            try:
                agent_id = int(agent_id_param) if agent_id_param else 1
            except ValueError:
                return jsonify({"error": "Agent ID must be an integer"}), 400

            try:
                plant_system = plant_manager.get_plant_system(agent_id=agent_id)
                if not plant_system:
                    return jsonify({"error": f"No plant system found for agent_id {agent_id}"}), 404

                db: Database = plant_system.db
                chat_history = get_all_chat_history(db, agent_id)

                # Convert any datetime objects to ISO format strings for JSON serialization
                for entry in chat_history:
                    if isinstance(entry.get("timestamp"), datetime.datetime):
                        entry["timestamp"] = entry["timestamp"].isoformat()

                return jsonify({"status": "ok", "data": chat_history}), 200

            except ValueError as e:
                logger.warning("Chat history retrieval error: %s", str(e))
                return jsonify({"error": str(e)}), 404

        except Exception as e:
            logger.exception("Get chat history error:")
            return jsonify({"error": f"Failed to get chat history: {e!s}"}), 500

    @app.route("/sensor/data", methods=["GET"])
    def get_sensor_data() -> tuple[Response, int]:
        """Gets sensor data for a given agent or uses agent_id=1 by default."""
        try:
            agent_id_param = request.args.get("agent_id")

            if agent_id_param is None:
                return jsonify({"error": "Agent ID is required"}), 400
            agent_id = int(agent_id_param)
            plant_system = plant_manager.get_plant_system(agent_id=agent_id)
            if not plant_system:
                return jsonify({"error": "No agent with provided agent_id"}), 404

            sensor_data = get_all_sensor_information(plant_system.db, agent_id)
            return jsonify({"status": "ok", "data": sensor_data}), 200

        except ValueError:
            return jsonify({"error": "Agent ID must be an integer"}), 400
        except Exception:
            logger.exception("Get sensor data error")
            return jsonify({"error": "Failed to get sensor data"}), 500

    @app.route("/plant/info", methods=["GET"])
    def get_plant_info() -> tuple[Response, int]:
        """Gets information about the agents and their capabilities."""
        try:
            agent_id_param = request.args.get("agent_id")
            if agent_id_param is not None:
                try:
                    plant_system = plant_manager.get_plant_system(agent_id=int(agent_id_param))
                    if not plant_system:
                        return jsonify({"error": "No plant system found for the given Agent ID"}), 404
                    return jsonify({
                        "plant_type": plant_system.agent.plant_type,
                        "agent_type": plant_system.agent.profile.agent_type,
                    }), 200
                except ValueError:
                    return jsonify({"error": "Agent ID must be an integer"}), 400
            else:
                plant_systems = plant_manager.get_all_systems()
            if not plant_systems:
                logger.warning("No plant systems available to display")
                return jsonify({"error": "No plant systems available"}), 404
            return jsonify(plant_systems), 200

        except ValueError as e:
            logger.warning("Invalid data encountered when retrieving plant systems: %s", str(e))
            return jsonify({"error": "Invalid plant system data", "details": str(e)}), 400

        except Exception as e:
            logger.exception("Unexpected error while retrieving plant information")
            return jsonify({
                "error": "Unexpected error retrieving plant information",
                "details": str(e),
            }), 500
