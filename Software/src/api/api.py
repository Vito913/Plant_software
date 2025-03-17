"""API module for the plant monitoring system.

This module provides HTTP endpoints for interacting with the plant system,
including chat functionality, sensor data retrieval, and system status checks.
It handles request validation, error responses, and communicates with the
plant monitoring system components.
"""

import logging

from flask import Flask, Response, jsonify, request

from src.database import Database, get_all_chat_history, get_all_sensor_information
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import FlagList
from src.utils.logging_config import get_component_logger

type AgentValidation = tuple[PlantMonitoringSystem | None, tuple[Response, int] | None]


def validate_agent(plant_manager: PlantSystemManager, agent_id: int) -> AgentValidation:
    """Validates agent and returns plant system or error response."""
    try:
        plant_system = plant_manager.get_plant_system(agent_id)
        if not plant_system:
            return None, (
                jsonify({"error": "No plant system found for the given Agent ID"}),
                404,
            )
    except ValueError:
        return None, (jsonify({"error": "Invalid agent ID format"}), 400)
    else:
        return plant_system, None


def setup_routes(plant_manager: PlantSystemManager, app: Flask) -> None:
    """Sets up the routes for the API."""
    logger = get_component_logger("api", level=logging.INFO)

    @app.route("/chat", methods=["POST"])
    def chat() -> tuple[Response, int]:
        """Handles incoming chat messages."""
        try:
            data = request.get_json()
            if not data or not isinstance(data, dict):
                return jsonify({"error": "Invalid request format"}), 400

            try:
                agent_id = int(data.get("agent_id", 0))
            except (ValueError, TypeError):
                return jsonify({"error": "Agent ID must be an integer"}), 400

            if not agent_id:
                return jsonify({"error": "Agent ID is required"}), 400

            message = data.get("message")
            if not message:
                return jsonify({"error": "Message is required"}), 400

            plant_system = plant_manager.get_plant_system(agent_id=agent_id)
            if not plant_system:
                return jsonify({"error": "No plant system found for the given Agent ID"}), 404

            # Ensure message has the correct format
            if isinstance(message, str):
                message = FlagList(["hi"], message)
            elif isinstance(message, dict) and "flag" not in message:
                message = FlagList(["hi"], str(message.get("message", "")))
            else:
                message = FlagList(["hi"], str(message))

            logger.info("Processing chat message for AgentID %s: %s", agent_id, message)

            # Add to shared queue
            plant_system.shared_queue.put(message)
            # Process and get response
            response = plant_system.process_messages(return_message=True)
            if response:
                return jsonify({"response": response}), 200
            return jsonify({"status": "processing"}), 202

        except ValueError as e:
            logger.exception("Chat value error")
            return jsonify({"error": f"Chat value error: {e}"}), 400
        except KeyError as e:
            logger.exception("Chat key error")
            return jsonify({"error": f"Missing required field: {e}"}), 400
        except Exception:
            logger.exception("Unexpected error in chat endpoint")
            return jsonify({"error": "Internal server error"}), 500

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
        """Retrieves chat history for all agents."""
        try:
            agent_id_param = request.args.get("agent_id")
            try:
                agent_id = int(agent_id_param) if agent_id_param else 1
            except ValueError:
                return jsonify({"error": "Agent ID must be an integer"}), 400

            db: Database = plant_manager.get_plant_system(agent_id=agent_id).db
            chat_history = get_all_chat_history(db, agent_id)
            return jsonify({"status": "ok", "data": chat_history or []}), 200
        except Exception as e:
            logger.exception("Get chat history error: %s", e)
            return jsonify({"error": "Failed to get chat history"}), 500

    @app.route("/sensor/data", methods=["GET"])
    def get_sensor_data() -> tuple[Response, int]:
        """Gets sensor data for a given agent or uses agent_id=1 by default."""
        try:
            agent_id_param = request.args.get("agent_id")
            try:
                agent_id = int(agent_id_param) if agent_id_param else 1
            except ValueError:
                return jsonify({"error": "Agent ID must be an integer"}), 400

            plant_system = plant_manager.get_plant_system(agent_id=agent_id)
            if not plant_system:
                return jsonify({"error": "No plant system found"}), 404

            sensor_data = get_all_sensor_information(plant_system.db, agent_id)
            return jsonify({"status": "ok", "data": sensor_data or []}), 200
        except Exception:
            logger.exception("Get sensor data error")
            return jsonify({"error": "Failed to get sensor data"}), 500

    @app.route("/plant/info", methods=["GET"])
    def get_plant_info() -> tuple[Response, int]:
        """Gets information about the agents and their capabilities."""
        try:
            plant_system = plant_manager.get_all_systems()
            if not plant_system:
                return jsonify({"error": "No plant systems found"}), 404

            return jsonify({"status": "ok", "data": plant_system}), 200
        except Exception:
            logger.exception("Get plant info error")
            return jsonify({"error": "Failed to get plant information"}), 500
