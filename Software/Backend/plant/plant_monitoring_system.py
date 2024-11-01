import logging
import json
import time
from datetime import datetime, timedelta
from collections import deque
import threading
from typing import Any
from flask import Flask, Response, request, jsonify
from langchain_openai import ChatOpenAI
import traceback
from chroma_manager import ChromaManager
from database import Database
from emotional_model import EmotionalResponse
from agent import PlantAgent
from server_code import MQTTService
import helper as helper
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from smaller_ai import SimpleAgent
from flagger import (
    check_immediate_conditions,
    check_environmental_status,
    check_trends,
    FlagResult,
)


class PlantMonitoringSystem:
    """PlantMonitoringSystem is a class designed to monitor plant conditions,
    interact with users, and manage an AI agent for plant care.

    Methods:
        __init__(plant_id: int, plant_type: str): Initializes the PlantMonitoringSystem with the given plant ID and type.
        initialize(): Initializes the emotional pipeline, database, and MQTT service.
        run(): Starts the main loop and threads for MQTT, message processing, flag checking, and API.
        run_api(): Runs the Flask API.
        mqtt_loop(): Handles the MQTT service loop.
        process_messages(return_message=False): Processes messages from the shared dictionary.
        check_flags(): Checks for environmental flags and prompts the agent if necessary.
        setup_routes(): Sets up the routes for the Flask API.
    """

    def __init__(
        self,
        plant_id: int,
        plant_type: str,
        agent_type: str,
        llm: ChatOpenAI,
        db: Database,
        emotional_model: EmotionalResponse,
        mqtt_service: MQTTService,
        chroma_manager: ChromaManager,
    ):
        self.logger = logging.getLogger(f"PlantMonitoringSystem-{plant_id}")

        self.running = False  # see if system is running

        # plant information
        self.plant_id = plant_id
        self.plant_type = plant_type

        # services
        self.db = db
        self.llm = llm

        # type of agent, used to configure the system runtime
        self.agent_type = agent_type
        self.logger.info(
            "Starting PlantMonitoringSystem with agent type: {self.agent_type}"
        )
        self.shared_dict: deque[FlagResult] = deque()
        self.chat_history: list[BaseMessage] = []
        self.mqtt_service = mqtt_service
        self.chroma_manager = chroma_manager

        self.last_run_mins_five = datetime.now() - timedelta(
            minutes=5
        )  # check if there are any flags every 5 minutes
        self.nothing_for_thirty = (
            datetime.now()
        )  # prompt the agent every 30 minutes to do something
        self.every_ten = (
            datetime.now()
        )  # check if drastic changes have been made in humidity
        self.last_watered = datetime.now() - timedelta(
            hours=1
        )  # check if the plant has been watered, init for 1h ago so check is valid

        match self.agent_type:
            case "simple":
                self.agent = SimpleAgent(
                    plant_id=self.plant_id, plant_type=self.plant_type, llm=self.llm
                )
            case "complex":
                self.emotional_model = emotional_model

                # chat history and summarized history
                self.summarized_history = SystemMessage(
                    content="You have just awoken from a slumber"
                )
                self.app = Flask(__name__)
                self.setup_routes()
                self.agent = PlantAgent(
                    plant_type=self.plant_type,
                    llm=self.llm,
                    emotional_model=self.emotional_model,
                    plant_id=self.plant_id,
                )
                self.recent_flags = []

    def run(self):
        self.running = True
        match self.agent_type:
            case "complex":
                mqtt_thread = threading.Thread(target=self.mqtt_loop)
                process_thread = threading.Thread(target=self.process_messages)
                flag_thread = threading.Thread(target=self.check_flags)
                api_thread = threading.Thread(target=self.run_api)
                # cleanup_thread = threading.Thread(target=self.db.schedule_hourly_cleanup, daemon=True)
                # starts the threads
                mqtt_thread.start()
                process_thread.start()
                flag_thread.start()
                api_thread.start()
                # cleanup_thread.start()

        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt received. Exiting.")
        except Exception as e:
            self.logger.error(f"Error in main loop: {str(e)}")
        finally:
            match self.agent_type:
                case "complex":
                    self.running = False
                    mqtt_thread.join()
                    process_thread.join()
                    flag_thread.join()
                    api_thread.join()
                    #    cleanup_thread.join()

                    if self.mqtt_service:
                        self.mqtt_service.stop()
                    # Save final state to Chroma
                    final_state = {
                        "chat_history": self.chat_history,
                        "summarized_history": self.summarized_history,
                    }

                    pad_values = self.emotional_model.get_highest_severity_pad()
                    self.chroma_manager.add_interaction(
                        time=helper.get_time().strftime("%Y-%m-%d %H:%M:%S"),
                        emotionality=pad_values,
                        summary=f"Final state: {json.dumps(final_state)}",
                    )
                    self.logger.info("Final state saved to Chroma")

    def run_api(self):
        self.app.run(host="0.0.0.0", port=5000)

    def mqtt_loop(self):
        self.logger.info("Starting MQTT loop")
        while self.running:
            if self.mqtt_service and not self.mqtt_service.is_connected():
                self.logger.warning("MQTT service is disconnected. Reconnecting...")
                try:
                    if self.mqtt_service:
                        self.mqtt_service.start()
                    else:
                        self.logger.error("MQTT service is not initialized")
                    self.logger.info("Reconnected to MQTT service")
                except Exception as e:
                    self.logger.error(f"Error starting MQTT service: {str(e)}")
                    time.sleep(5)
            time.sleep(1)
        self.logger.info("Exiting MQTT loop")

    def process_messages(self, return_message: bool = False) -> str | None:
        self.logger.info("Starting message processing")
        while self.running:
            if self.shared_dict:
                one_dict = self.shared_dict.popleft()
                self.logger.debug(f"Popped message from shared_dict: {one_dict}")
                if self.agent_type == "complex":
                    self.logger.info(f"Processing message: {one_dict}")
                    try:
                        out = self.process_complex_agent(one_dict, return_message)
                        if return_message:
                            return out
                    except Exception as e:
                        self.logger.error(f"Error processing message: {str(e)}")
            else:
                time.sleep(1)
        self.logger.info("Exiting message processing")

    def process_complex_agent(
        self, one_dict: FlagResult, return_message: bool = False
    ) -> str | None:
        if self.agent.__class__.__name__ != "PlantAgent":
            raise ValueError("Agent type is not compatible")

        if self.summarized_history and self.summarized_history not in self.chat_history:
            self.chat_history.insert(0, self.summarized_history)

        if "flag" in one_dict:
            content, sender = helper.process_flags(one_dict, llm=self.llm)
            new_message = (
                HumanMessage(content=content)
                if sender == "human"
                else AIMessage(content=content)
            )
        else:
            self.logger.warning("No Flags to process")
            raise ValueError("No flags found in the message")

        self.chat_history.append(new_message)
        try:
            agent_output = self.agent.run(chat_history=self.chat_history)
        except Exception as e:
            self.logger.error(f"Error running agent: {str(e)}")
            raise ValueError("Error running agent")
        if agent_output["final_message"]:  # type: ignore
            ai_message = AIMessage(content=agent_output["final_message"])  # type: ignore
        else:
            raise RuntimeError("Agent did not return a final message")

        self.chat_history.append(ai_message)

        if return_message:
            return agent_output["final_message"]  # type: ignore
        else:
            raise ValueError("No message to return")

    def check_flags(self) -> None:
        """Monitor plant conditions by checking various sensor flags."""
        self.logger.info("Starting flag checking")

        while self.running:
            current_time = datetime.now()

            # Process immediate conditions (checked every 10 seconds)
            if (current_time - self.every_ten).seconds > 10:
                self._process_immediate_flags(current_time)

            # Check environmental status (every 5 minutes)
            if (current_time - self.last_run_mins_five).seconds >= 300:
                self._process_environmental_flags(current_time)

            # Check trends (every hour)
            if (current_time - self.every_ten).seconds > 3600:
                self._process_trend_flags(current_time)

            # Check for inactivity (every 30 minutes)
            self._check_inactivity(current_time)

            # Clean up old flags (older than 1 hour)
            self._cleanup_flags(current_time)

            time.sleep(1)

        self.logger.info("Exiting flag checking")

    def _process_immediate_flags(self, current_time: datetime) -> None:
        """Process immediate condition flags."""
        immediate_flags = check_immediate_conditions(self.db, self.plant_id)
        if immediate_flags != []:
            if len(immediate_flags) == 1:
                self._add_flag(immediate_flags[0], current_time)
            else:
                self._add_flags(immediate_flags, current_time)
            self.every_ten = current_time
        else:
            self.logger.debug("No immediate flags to process")
            
    def _process_environmental_flags(self, current_time: datetime) -> None:
        """Process environmental status flags."""
        env_flags = check_environmental_status(
            self.db, self.plant_id, self.recent_flags, self.last_watered
        )
        if env_flags != []:
            if isinstance(env_flags, list):
                if len(env_flags) == 1:
                    self._add_flag(env_flags[0], current_time)
                else:
                    self._add_flags(env_flags, current_time)
                for flag in env_flags:
                    if "flag" in flag and flag["flag"] and "wat" in flag["flag"]:
                        self.last_watered = current_time
                self.last_run_mins_five = current_time

    def _process_trend_flags(self, current_time: datetime) -> None:
        """Process trend analysis flags."""
        trend_flags = check_trends(self.db, self.plant_id)
        if trend_flags:
            if len(trend_flags) == 1:
                self._add_flag(trend_flags[0], current_time)
            elif len(trend_flags) > 1:
                self._add_flags(trend_flags, current_time)
            else:
                self.logger.debug("No trend flags to process")
            self.every_ten = current_time

    def _check_inactivity(self, current_time: datetime) -> None:
        """Check for inactivity and add boredom flag if needed."""
        if (current_time - self.nothing_for_thirty).seconds >= 1800:
            self.logger.info("Nothing to do for 30 minutes")
            self._add_flag(
                {
                    "flag": ["huh"],
                },
                current_time,
            )

    def _cleanup_flags(self, current_time: datetime) -> None:
        """Remove flags older than 1 hour."""
        if self.recent_flags:
            self.recent_flags = [
                (flag, time)
                for flag, time in self.recent_flags
                if (current_time - time).seconds <= 3600
            ]

    def _add_flag(self, flag: FlagResult, current_time: datetime) -> None:
        """Add a single flag to shared dict and recent flags."""
        if "flag" in flag:
            self.shared_dict.append(flag)
            self.recent_flags.append((flag["flag"], current_time))
            self.nothing_for_thirty = current_time
        else:
            self.logger.warning("FlagResult does not contain 'flag' key")

    def _add_flags(self, flags: list[FlagResult], current_time: datetime) -> None:
        """Add multiple flags as a single message to shared dict.

        Args:
            flags: List of FlagResult objects to process
            current_time: Current timestamp for flag recording
        """
        if not flags:
            self.logger.warning("No flags to add")
            return

        combined_flags: list[str] = []
        for flag in flags:
            if not isinstance(flag, dict) or "flag" not in flag:
                self.logger.warning(f"Invalid flag format: {flag}")
                continue

            # Handle both string and list flag formats
            flag_value = flag["flag"]
            if isinstance(flag_value, str):
                combined_flags.append(flag_value)
            elif isinstance(flag_value, list):
                combined_flags.extend(flag_value)
            else:
                self.logger.warning(f"Invalid flag value type: {type(flag_value)}")

        # Only add if we collected any flags
        if combined_flags != []:
            # Add the combined flags to the shared queue for processing
            self.shared_dict.append({"flag": combined_flags})

            # Add to recent flags history
            self.recent_flags.append((combined_flags, current_time))

            # Reset inactivity timer since we processed flags
            self.nothing_for_thirty = current_time

    def setup_routes(self) -> None:
        """Sets up the routes for the API.

        Returns:
            json: the response that the API should return
        """

        # Route for sending
        @self.app.route("/chat", methods=["POST"])
        def chat() -> tuple[Response, int]:
            """Handle incoming chat messages and return responses."""
            # Validate request data
            data = request.json
            if not data:
                return jsonify({"error": "No data in request provided"}), 400
        
            message = data.get("message")
            if not message:
                return jsonify({"error": "No message provided"}), 400
        
            # Validate and standardize message format
            if not isinstance(message, dict):
                self.logger.error("Invalid message format - expected dictionary")
                return jsonify({"error": "Invalid message format"}), 400
        
            # Ensure message has required structure
            if "message" not in message:
                self.logger.error("Missing 'message' field in request")
                return jsonify({"error": "Missing message content"}), 400
        
            # Standardize flag format
            if "flag" not in message or not isinstance(message["flag"], list):
                message["flag"] = ["hi"]  # Default flag if none provided
        
            self.logger.info(f"Processing message: {message}")
            
            # Create flag result and process message
            flag_result = FlagResult(flag=message["flag"], message=message["message"])
            self.shared_dict.append(flag_result)
            
            response = self.process_messages(return_message=True)
            
            if response:
                self.logger.info(f"Sending response: {response}")
                return jsonify({
                    "status": "complete",
                    "response": response
                }), 200
            else:
                self.logger.warning("No response generated")
                return jsonify({
                    "status": "processing",
                    "message": "No response generated. Please try again."
                }), 202

        # Route for health check
        @self.app.route("/health", methods=["GET"])
        def health_check() -> tuple[Response, Any]:
            return jsonify({"status": "healthy"}), 200

        # Route for getting chat history
        @self.app.route("/get_chat", methods=["GET"])
        def get_chat() -> tuple[Response, Any]:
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
            try:
                response = self.db.execute_query(query, (self.plant_id,))

                if response and response[0]["chat_history"]:
                    chat_history = json.loads(response[0]["chat_history"])
                    self.logger.info(
                        f"Retrieved {len(chat_history)} chat history entries"
                    )
                    return jsonify({"data": chat_history}), 200
                else:
                    self.logger.info("No chat history found")
                    return jsonify({"data": []}), 200
            except Exception as e:
                self.logger.error(f"Error retrieving chat history: {str(e)}")
                self.logger.error(traceback.format_exc())
                return jsonify(
                    {
                        "error": "An error occurred retrieving chat history",
                        "details": str(e),
                    }
                ), 500

        @self.app.route("/get_sensor_data", methods=["GET"])
        def get_sensor_data() -> tuple[Response, Any]:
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
            try:
                response = self.db.execute_query(query, (self.plant_id,))
                if not response:
                    return jsonify(
                        {"status": "error", "message": "No sensor data found"}
                    ), 404

                sensor_data = {}
                total_readings = 0
                earliest_timestamp = None
                latest_timestamp = None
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
                    total_readings += 1
                    if (
                        earliest_timestamp is None
                        or row["timestamp"] < earliest_timestamp
                    ):
                        earliest_timestamp = row["timestamp"]
                    if latest_timestamp is None or row["timestamp"] > latest_timestamp:
                        latest_timestamp = row["timestamp"]

                formatted_data = {
                    "sensor_data": sensor_data,
                    "metadata": {
                        "total_readings": total_readings,
                        "earliest_timestamp": earliest_timestamp.isoformat()
                        if earliest_timestamp
                        else None,
                        "latest_timestamp": latest_timestamp.isoformat()
                        if latest_timestamp
                        else None,
                        "sensor_types": list(sensor_data.keys()),
                    },
                }

                return jsonify(formatted_data), 200

            except Exception as e:
                self.logger.error(f"Error retrieving sensor data: {str(e)}")
                self.logger.error(traceback.format_exc())
                return jsonify(
                    {
                        "status": "error",
                        "message": "An error occurred retrieving sensor data",
                        "details": str(e),
                    }
                ), 500
