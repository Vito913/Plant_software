"""API routes for the plant management system.
This module provides Flask API endpoints for managing plant systems, including chat functionality,
health checks, chat history retrieval, sensor data access, and plant information queries.
Routes:
    /chat (POST):
        Handles chat messages for agents.
        Requires agent_id and message in request body.
        Returns chat response or processing status.
    /health (GET):
        Simple health check endpoint.
        Returns service health status.
    /chat/history (GET):
        Retrieves chat history for all agents.
        Returns chronological chat messages.
    /sensor/data (GET):
        Gets sensor readings for all agents.
        Returns sensor data organized by sensor type.
    /plant/info (GET):
        Retrieves plant system information and capabilities.
        Query params: agent_id (optional)
        Returns plant details including type and capabilities.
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
        return plant_system, None
    except ValueError:
        return None, (jsonify({"error": "Invalid agent ID format"}), 400)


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
            logger.error("Chat value error: %s", e)
            return jsonify({"error": str(e)}), 400
        except KeyError as e:
            logger.error("Chat key error: %s", e)
            return jsonify({"error": f"Missing required field: {str(e)}"}), 400
        except Exception as e:
            logger.error("Unexpected error in chat endpoint: %s", e)
            return jsonify({"error": "Internal server error"}), 500

    @app.route("/health", methods=["GET"])
    def health_check() -> tuple[Response, int]:
        """Health check endpoint."""
        try:
            return jsonify({"status": "ok"}), 200
        except Exception as e:
            logger.error("Health check error: %s", e)
            return jsonify({"error": "Service unhealthy"}), 500

    @app.route("/chat/history", methods=["GET"])
    def get_chat() -> tuple[Response, int]:
        """
        Retrieves chat history for all agents.
        """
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
            logger.error("Get chat history error: %s", e)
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
        except Exception as e:
            logger.error("Get sensor data error: %s", e)
            return jsonify({"error": "Failed to get sensor data"}), 500

    @app.route("/plant/info", methods=["GET"])
    def get_plant_info() -> tuple[Response, int]:
        """Gets information about the agents and their capabilities."""
        try:
            plant_system = plant_manager.get_all_systems()
            if not plant_system:
                return jsonify({"error": "No plant systems found"}), 404

            return jsonify({"status": "ok", "data": plant_system}), 200
        except Exception as e:
            logger.error("Get plant info error: %s", e)
            return jsonify({"error": "Failed to get plant information"}), 500
