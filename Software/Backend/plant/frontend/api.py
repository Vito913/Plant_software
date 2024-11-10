"""This module defines the API routes for the plant management system.
Functions:
    setup_routes(plant_manager, app) -> None:
        Sets up the routes for the API.
        Routes:
            /chat (POST):
                Handles incoming chat messages.
                Request JSON:
                    - plant_id (int): The ID of the plant.
                    - message (str or dict): The chat message.
                Responses:
                    - 200: Chat message processed successfully.
                    - 202: Chat message is still processing.
                    - 400: Invalid request format or missing required fields.
                    - 404: No plant system found for the given Plant ID.
                    - 500: Internal server error.
            /health (GET):
                Health check endpoint.
                Responses:
                    - 200: Service is healthy.
                    - 500: Service is unhealthy.
            /chat/history (GET):
                Gets chat history.
                Query Parameters:
                    - plant_id (int): The ID of the plant.
                Responses:
                    - 200: Chat history retrieved successfully.
                    - 400: Missing Plant ID.
                    - 404: No plant system found for the given Plant ID.
                    - 500: Failed to get chat history.
            /sensor/data (GET):
                Gets sensor data.
                Query Parameters:
                    - plant_id (int): The ID of the plant.
                Responses:
                    - 200: Sensor data retrieved successfully.
                    - 400: Missing Plant ID.
                    - 404: No plant system found for the given Plant ID or no sensor data found.
                    - 500: Failed to get sensor data.
            /plant/info (GET):
                Gets information about available plants and their capabilities.
                Query Parameters:
                    - plant_id (int, optional): The ID of the plant.
                Responses:
                    - 200: Plant information retrieved successfully.
                    - 404: No plant system found for the given Plant ID.
                    - 500: Failed to get plant information."""
import json
import logging
from dataclasses import asdict
from flask import jsonify, request, Response
from agent.agent_customisation import AgentType  # Add this import


def setup_routes(plant_manager, app) -> None:
    """Sets up the routes for the API."""
    logger = logging.getLogger("API")

    @app.route("/chat", methods=["POST"])
    def chat() -> tuple[Response, int]:
        """Handles incoming chat messages."""
        try:
            data = request.get_json()
            if not data or not isinstance(data, dict):
                return jsonify({"error": "Invalid request format"}), 400
            plant_id = data.get("plant_id")
            message = data.get("message")
            if not plant_id:
                return jsonify({"error": "Plant ID is required"}), 400
            if not message:
                return jsonify({"error": "Message is required"}), 400
            plant_system = plant_manager.get_plant_system(int(plant_id))
            if not plant_system:
                return jsonify(
                    {"error": f"No plant system found for Plant ID {plant_id}"}
                ), 404
            # Verify this is a complex agent
            if plant_system.agent_type not in [
                AgentType.COMPLEX,
                AgentType.PAD_COMPLEX,
            ]:
                return jsonify(
                    {"error": "This endpoint only supports complex agents"}
                ), 400

            # Ensure message has the correct format
            if isinstance(message, str):
                message = {"flag": ["chat"], "message": message}
            elif isinstance(message, dict) and "flag" not in message:
                message["flag"] = ["chat"]

            logger.info(
                "Processing chat message for Plant ID %s: %s", plant_id, message
            )
            # Add to shared queue
            plant_system.shared_queue.put(message)
            # Process and get response
            response = plant_system.process_messages(return_message=True)
            if response:
                return jsonify({"status": "complete", "response": response}), 200
            return jsonify(
                {"status": "processing", "error": "No response generated yet"}
            ), 202
        except ValueError as e:
            logger.error("Chat value error: %s", str(e))
            return jsonify({"error": "Invalid input"}), 400
        except KeyError as e:
            logger.error("Chat key error: %s", str(e))
            return jsonify({"error": "Missing required field"}), 400
        except (TypeError, AttributeError) as e:
            logger.error("Chat unexpected error: %s", str(e))
            return jsonify({"error": "Internal server error"}), 500

    @app.route("/health", methods=["GET"])
    def health_check() -> tuple[Response, int]:
        """Health check endpoint."""
        try:
            return jsonify({"status": "healthy"}), 200
        except RuntimeError as e:
            logger.error("Health check error: %s", str(e))
            return jsonify({"error": "Service unhealthy"}), 500

    @app.route("/chat/history", methods=["GET"])
    def get_chat() -> tuple[Response, int]:
        """Gets chat history."""
        try:
            plant_id = request.args.get("plant_id")
            if not plant_id:
                return jsonify({"error": "Plant ID is required"}), 400
            plant_system = plant_manager.get_plant_system(int(plant_id))
            if not plant_system:
                return jsonify(
                    {"error": f"No plant system found for Plant ID {plant_id}"}
                ), 404
            db = plant_system.db
            query = """
            SELECT JSON_ARRAYAGG(
                JSON_OBJECT(
                    'chat_id', chat_id,
                    'message_type', message_type, 
                    'content', content,
                    'timestamp', timestamp,
                    'emotionality', emotionality
                )
            ) AS chat_history
            FROM chat_history 
            WHERE plant_id = %s
            ORDER BY timestamp ASC
            """
            response = db.execute_query(query, (plant_id,))
            if response and response[0]["chat_history"]:
                chat_history = json.loads(response[0]["chat_history"])
                return jsonify({"data": chat_history}), 200
            return jsonify({"data": []}), 200
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            logger.error("Get chat error: %s", str(e))
            return jsonify({"error": "Failed to get chat history"}), 500

    @app.route("/sensor/data", methods=["GET"])
    def get_sensor_data() -> tuple[Response, int]:
        """Gets sensor data."""
        try:
            plant_id = request.args.get("plant_id")
            if not plant_id:
                return jsonify({"error": "Plant ID is required"}), 400
            plant_system = plant_manager.get_plant_system(int(plant_id))
            if not plant_system:
                return jsonify(
                    {"error": f"No plant system found for Plant ID {plant_id}"}
                ), 404
            db = plant_system.db
            query = """
            SELECT 
                s.sensor_type,
                r.value,
                r.timestamp,
                r.comment
            FROM sensor s
            JOIN reading r ON s.sensor_id = r.sensor_id 
            WHERE s.plant_id = %s
            ORDER BY s.sensor_type, r.timestamp ASC
            """
            response = db.execute_query(query, (plant_id,))
            if not response:
                return jsonify({"error": "No sensor data found"}), 404
            sensor_data: dict[str, list[dict[str, str]]] = {}
            for row in response:
                sensor_type = row["sensor_type"]
                if sensor_type not in sensor_data:
                    sensor_data[sensor_type] = []
                sensor_data[sensor_type].append(
                    {
                        "value": row["value"],
                        "timestamp": row["timestamp"].isoformat(),
                        "comment": row["comment"],
                    }
                )
            return jsonify({"data": sensor_data}), 200
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            logger.error("Get sensor data error: %s",str(e))
            return jsonify({"error": "Failed to get sensor data"}), 500

    @app.route("/plant/info", methods=["GET"])
    def get_plant_info() -> tuple[Response, int]:
        """Gets information about available plants and their capabilities."""
        try:
            plant_id = request.args.get("plant_id")
            if plant_id:
                plant_system = plant_manager.get_plant_system(int(plant_id))
                if not plant_system:
                    return jsonify(
                        {"error": f"No plant system found for Plant ID {plant_id}"}
                    ), 404
                return jsonify(
                    {
                        "plant_id": plant_system.plant_id,
                        "plant_type": plant_system.plant_type,
                        "agent_type": plant_system.agent_type,
                        "capabilities": asdict(plant_system.capabilities),
                    }
                ), 200

            # Return all plants if no specific ID
            plants_info = []
            for system in plant_manager.plant_systems.values():
                plants_info.append(
                    {
                        "plant_id": system.plant_id,
                        "plant_type": system.plant_type,
                        "agent_type": system.agent_type,
                        "capabilities": asdict(system.capabilities),
                    }
                )
            return jsonify({"plants": plants_info}), 200
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            logger.error("Get plant info error: %s", str(e))
            return jsonify({"error": "Failed to get plant information"}), 500
