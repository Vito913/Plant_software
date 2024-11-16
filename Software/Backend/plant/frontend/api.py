"""API routes for the plant management system.
This module provides Flask API endpoints for managing plant systems, including chat functionality,
health checks, chat history retrieval, sensor data access, and plant information queries.
Routes:
    /chat (POST):
        Handles chat messages for complex agents.
        Requires agent_id and message in request body.
        Returns chat response or processing status.
    /health (GET):
        Simple health check endpoint.
        Returns service health status.
    /chat/history (GET):
        Retrieves chat history for specific agent or all agents.
        Query params: agent_id (optional)
        Returns chronological chat messages.
    /sensor/data (GET):
        Gets sensor readings for specific agent or all agents.
        Query params: agent_id (optional)
        Returns sensor data organized by sensor type.
    /plant/info (GET):
        Retrieves plant system information and capabilities.
        Query params: agent_id (optional)
        Returns plant details including type and capabilities.
"""

import json
import logging
from dataclasses import asdict
from flask import jsonify, request, Response
from agent.agent_types import AgentType
from database.database import Database
from helpers import get_current_readings, get_light_quality_readings
from plant_monitoring.plant_monitoring_system import PlantMonitoringSystem
from plant_monitoring.plant_system_manager import PlantSystemManager
from flask import Flask

from plant_monitoring.flags_types import Flags


def validate_agent(
    plant_manager: PlantSystemManager, agent_id: int
) -> tuple[PlantMonitoringSystem | None, tuple[Response, int] | None]:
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


def get_chat_history_query(agent_specific: bool) -> str:
    """Returns appropriate chat history query based on whether it's agent specific."""
    base_fields = """
        'chat_id', chat_id,
        'message_type', message_type, 
        'content', content,
        'timestamp', timestamp,
        'emotionality', emotionality
    """
    agent_fields = """, 'agent_id', agent_id""" if not agent_specific else ""

    query = f"""
    SELECT JSON_ARRAYAGG(
        JSON_OBJECT({base_fields}{agent_fields})
    ) AS chat_history
    FROM chat_history 
    WHERE {'agent_id = %s AND plant_id = %s' if agent_specific else 'plant_id = %s'}
    ORDER BY timestamp ASC
    """
    return query


def setup_routes(plant_manager: PlantSystemManager, app: Flask) -> None:
    """Sets up the routes for the API."""
    logger = logging.getLogger("API")

    @app.route("/chat", methods=["POST"])
    def chat() -> tuple[Response, int]:
        """Handles incoming chat messages."""
        try:
            data = request.get_json()
            if not data or not isinstance(data, dict):
                return jsonify({"error": "Invalid request format"}), 400
            agent_id = data.get("agent_id")
            message = data.get("message")
            if not agent_id:
                return jsonify({"error": "Agent ID is required"}), 400
            if not message:
                return jsonify({"error": "Message is required"}), 400
            plant_system = plant_manager.get_plant_system(agent_id=int(agent_id))
            if not plant_system:
                return (
                    jsonify({"error": "No plant system found for the given Agent ID"}),
                    404,
                )
            # Verify this is a complex agent
            if plant_system.capabilities.agent_type not in [
                AgentType.COMPLEX,
                AgentType.PAD_COMPLEX,
            ]:
                return jsonify({"error": "Invalid agent type"}), 400

            # Ensure message has the correct format
            if isinstance(message, str):
                message = Flags({"flag": ["hi"], "message": message})
            elif isinstance(message, dict) and "flag" not in message:
                message = Flags(
                    {"flag": ["hi"], "message": str(message.get("message", ""))}
                )
            else:
                message = Flags({"flag": ["hi"], "message": str(message)})

            logger.info("Processing chat message for AgentID %s: %s", agent_id, message)

            # Add to shared queue
            plant_system.shared_queue.put(message)
            # Process and get response
            response = plant_system.process_messages(return_message=True)
            if response:
                return jsonify({"response": response}), 200
            return (
                jsonify({"status": "processing", "error": "No response generated yet"}),
                202,
            )
        except ValueError as e:
            logger.error("Chat value error: %s", e)
            return jsonify({"error": "Invalid input"}), 400
        except KeyError as e:
            logger.error("Chat key error: %s", e)
            return jsonify({"error": "Missing required field"}), 400
        except (TypeError, AttributeError) as e:
            logger.error("Chat unexpected error: %s", e)
            return jsonify({"error": "Internal server error"}), 500

    @app.route("/health", methods=["GET"])
    def health_check() -> tuple[Response, int]:
        """Health check endpoint."""
        try:
            return jsonify({"status": "healthy"}), 200
        except RuntimeError as e:
            logger.error("Health check error: %s", e)
            return jsonify({"error": "Service unhealthy"}), 500

    @app.route("/chat/history", methods=["GET"])
    def get_chat() -> tuple[Response, int]:
        """Gets chat history with pagination support.

        Query parameters:
            agent_id: Required. The ID of the agent to get chat history for
            page: Optional. Page number (default: 1)
            limit: Optional. Items per page (default: 50)
        """
        try:
            # Input validation
            agent_id_str = request.args.get("agent_id")
            if not agent_id_str:
                return jsonify({"error": "Agent ID is required"}), 400

            try:
                agent_id = int(agent_id_str)
            except ValueError:
                return jsonify({"error": "Agent ID must be a valid integer"}), 400

            # Pagination params
            try:
                page = max(1, int(request.args.get("page", 1)))
                limit = min(100, max(1, int(request.args.get("limit", 50))))
            except ValueError:
                return jsonify({"error": "Invalid pagination parameters"}), 400

            # Validate agent
            plant_system, error = validate_agent(plant_manager, agent_id)
            if error:
                return error
            if plant_system is None:
                return jsonify({"error": "Failed to get plant system"}), 500
            # Get chat history with pagination
            try:
                db: Database = plant_system.db
                query = get_chat_history_query(agent_specific=True)
                query += f" LIMIT {limit} OFFSET {(page - 1) * limit}"

                response = db.execute_query(query, (agent_id, plant_system.plant_id))

                if response and response[0]["chat_history"]:
                    try:
                        chat_history = json.loads(response[0]["chat_history"])
                        return (
                            jsonify(
                                {
                                    "data": chat_history,
                                    "pagination": {
                                        "page": page,
                                        "limit": limit,
                                        "total": len(chat_history),
                                    },
                                }
                            ),
                            200,
                        )
                    except json.JSONDecodeError as e:
                        logger.error("JSON decode error: %s", str(e))
                        return jsonify({"error": "Failed to parse chat history"}), 500

                return (
                    jsonify(
                        {
                            "data": [],
                            "pagination": {"page": page, "limit": limit, "total": 0},
                        }
                    ),
                    200,
                )

            except Exception as e:
                logger.error("Database error: %s", str(e))
                return jsonify({"error": "Database error occurred"}), 500

        except Exception as e:
            logger.error("Get chat error: %s", str(e))
            return jsonify({"error": "Failed to get chat history"}), 500

    @app.route("/sensor/data", methods=["GET"])
    def get_sensor_data() -> tuple[Response, int]:
        """Gets sensor data with pagination and filtering options.
        
        Query parameters:
            agent_id: Optional. The ID of the agent to get sensor data for
            interval: Optional. Time interval in minutes (default: 5)
        """
        try:
            # Input validation
            agent_id = request.args.get("agent_id")
            interval = min(60, max(1, int(request.args.get("interval", 5))))
            
            if agent_id:
                try:
                    agent_id = int(agent_id)
                    plant_system, error = validate_agent(plant_manager, agent_id)
                    if error:
                        return error
                    if not plant_system:
                        return jsonify({"error": "Failed to get plant system"}), 500
                    
                    db = plant_system.db
                    plant_id = plant_system.plant_id
                except ValueError:
                    return jsonify({"error": "Invalid agent ID format"}), 400
            else:
                # Use default plant system for all agents
                db = plant_manager.plant_systems[1].db
                plant_id = 1  # Default plant_id

            try:
                # Get current readings using helper function
                readings = get_current_readings(db, plant_id, interval)
                if not readings:
                    return jsonify({"data": {}}), 200

                # Get light quality data if available
                try:
                    light_readings = get_light_quality_readings(db, plant_id)
                    if light_readings:
                        for reading in light_readings:
                            readings[reading["sensor_type"]] = reading["value"]
                except Exception as e:
                    logger.warning("Failed to get light quality readings: %s", e)

                return jsonify({
                    "data": readings,
                    "metadata": {
                        "plant_id": plant_id,
                        "interval_minutes": interval
                    }
                }), 200

            except Exception as e:
                logger.error("Database error: %s", str(e))
                return jsonify({"error": "Database error occurred"}), 500

        except Exception as e:
            logger.error("Get sensor data error: %s", str(e))
            return jsonify({"error": "Failed to get sensor data"}), 500

    @app.route("/plant/info", methods=["GET"])
    def get_plant_info() -> tuple[Response, int]:
        """Gets information about available plants and their capabilities."""
        try:
            agent_id_str: str | None = request.args.get("agent_id")
            if agent_id_str:
                try:
                    agent_id = int(agent_id_str)
                except ValueError:
                    return jsonify({"error": "Invalid agent_id"}), 400
                plant_system: PlantMonitoringSystem = plant_manager.get_plant_system(
                    agent_id=agent_id
                )
                if not plant_system:
                    return (
                        jsonify(
                            {"error": "No plant system found for the given Agent ID"}
                        ),
                        404,
                    )
                # Return the plant info
                return (
                    jsonify(
                        {
                            "agent_id": agent_id,
                            "plant_type": plant_system.agent.plant_type,
                            "agent_type": plant_system.capabilities.agent_type,
                            "capabilities": asdict(plant_system.capabilities),
                        }
                    ),
                    200,
                )

            # Return all plants if no specific ID
            plants_info = []
            for system in plant_manager.plant_systems.values():
                plant_info = {
                    "agent_id": system.agent_id,
                    "plant_type": system.agent.plant_type,
                    "agent_type": system.capabilities.agent_type.value,
                    "capabilities": asdict(system.capabilities),
                }
                plants_info.append(plant_info)
            return jsonify({"plants": plants_info}), 200
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            logger.error("Get plant info error: %s", e)
            return jsonify({"error": "Failed to get plant information"}), 500
