import logging
import json
import time
from datetime import datetime, timedelta
import threading
from flask import Flask, Response, request, jsonify
from langchain_openai import ChatOpenAI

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
)
from queue import Queue, Empty


class PlantMonitoringSystem:
    """PlantMonitoringSystem monitors plant conditions,
    interacts with users, and manages an AI agent for plant care.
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

        self.running = False  # Indicates if the system is running

        # Plant information
        self.plant_id = plant_id
        self.plant_type = plant_type

        # Services
        self.db = db
        self.llm = llm

        # Agent type
        self.agent_type = agent_type
        self.logger.info(f"Starting PlantMonitoringSystem with agent type: {self.agent_type}")

        # Shared data structures
        self.shared_queue: Queue = Queue()
        self.chat_history: list[BaseMessage] = []
        self.recent_flags: list[tuple[list[str], datetime]] = []
        self.mqtt_service = mqtt_service
        self.chroma_manager = chroma_manager

        # Timing variables
        self.last_run_mins_five = datetime.now() - timedelta(minutes=5)
        self.nothing_for_thirty = datetime.now()
        self.every_ten = datetime.now()
        self.last_watered = datetime.now() - timedelta(hours=1)

        if self.agent_type == "simple":
            self.agent = SimpleAgent(
                plant_id=self.plant_id, plant_type=self.plant_type, llm=self.llm
            )
        elif self.agent_type == "complex":
            self.emotional_model = emotional_model

            # Chat history and summarized history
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
        else:
            self.logger.error(f"Unknown agent type: {self.agent_type}")
            raise ValueError(f"Unsupported agent type: {self.agent_type}")

    def run(self):
        """Starts the main loop and threads for MQTT, message processing, flag checking, and API."""
        self.running = True

        if self.agent_type == "complex":
            mqtt_thread = threading.Thread(target=self.mqtt_loop, daemon=True)
            process_thread = threading.Thread(target=self.process_messages, daemon=True)
            flag_thread = threading.Thread(target=self.check_flags, daemon=True)
            api_thread = threading.Thread(target=self.run_api, daemon=True)

            # Start the threads
            mqtt_thread.start()
            process_thread.start()
            flag_thread.start()
            api_thread.start()

        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt received. Exiting.")
        except Exception as e:
            self.logger.error(f"Error in main loop: {str(e)}")
        finally:
            self.running = False
            if self.agent_type == "complex":
                if mqtt_thread.is_alive():
                    mqtt_thread.join()
                if process_thread.is_alive():
                    process_thread.join()
                if flag_thread.is_alive():
                    flag_thread.join()
                if api_thread.is_alive():
                    api_thread.join()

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
        """Runs the Flask API."""
        self.app.run(host="0.0.0.0", port=5000)

    def mqtt_loop(self):
        """Handles the MQTT service loop."""
        self.logger.info("Starting MQTT loop")
        while self.running:
            if self.mqtt_service and not self.mqtt_service.is_connected():
                self.logger.warning("MQTT service is disconnected. Reconnecting...")
                try:
                    self.mqtt_service.start()
                    self.logger.info("Reconnected to MQTT service")
                except Exception as e:
                    self.logger.error(f"Error starting MQTT service: {str(e)}")
                    time.sleep(5)
            time.sleep(1)
        self.logger.info("Exiting MQTT loop")

    def process_messages(self, return_message: bool = False) -> str | None:
        """Processes messages from the shared queue.

        Args:
            return_message: Whether to return the processed message.

        Returns:
            Processed message string if return_message is True, None otherwise.
        """
        self.logger.info("Starting message processing")

        if return_message:
            # For API calls, process one message and return immediately
            try:
                one_dict = self.shared_queue.get_nowait()
                if self.agent_type == "complex":
                    self.logger.info(f"Processing message: {one_dict}")
                    return self.process_complex_agent(one_dict)
            except Empty:
                return None
            except Exception as e:
                self.logger.error(f"Error processing message: {str(e)}")
                raise ValueError("Failed to process message") from e

        # Normal message processing loop
        while self.running:
            try:
                one_dict = self.shared_queue.get(timeout=1)
                self.logger.debug(f"Popped message from shared_queue: {one_dict}")
                if self.agent_type == "complex":
                    self.logger.info(f"Processing message: {one_dict}")
                    self.process_complex_agent(one_dict)
            except Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error processing message: {str(e)}")
        self.logger.info("Exiting message processing")
        return None

    def process_complex_agent(self, one_dict: dict[str, list[str]]) -> str:
        """Processes a message using the complex agent."""
        if not one_dict:
            raise ValueError("No message to process")
        if "flag" not in one_dict:
            self.logger.warning("No flags to process")
            raise ValueError("No flags found in the message")

        if self.summarized_history and self.summarized_history not in self.chat_history:
            self.chat_history.insert(0, self.summarized_history)


        result = helper.process_flags(one_dict, llm=self.llm)
        if result is None:
            return "No flags to process"

        content, sender = result
        new_message = (
            HumanMessage(content=content)
            if sender == "human"
            else AIMessage(content=content)
        )

        # Add human/system message to chat history and DB
        self.chat_history.append(new_message)
        if sender == "environment":
            sender = "system"
        try:
            helper.add_message_to_db(
                db=self.db,
                plant_id=self.plant_id, 
                content=content,
                sender=sender,
                pad_values=self.emotional_model.get_highest_severity_pad()
            )
        except Exception as e:
            self.logger.error(f"Database error while adding message: {str(e)}")

        # Get agent response
        try:
            agent_output = self.agent.run(chat_history=self.chat_history)
        except Exception as e:
            self.logger.error(f"Agent processing error: {str(e)}")
            raise ValueError("Agent processing failed") from e

        if not agent_output or "final_message" not in agent_output:
            self.logger.warning("Agent output is empty")
            raise ValueError("Agent output is empty")

        string_message = str(agent_output["final_message"])
        # Add AI response to chat history and DB 
        ai_message = AIMessage(content=string_message)
        self.chat_history.append(ai_message)

        # Update emotional state and add to DB
        try:
            helper.add_message_to_db(
                db=self.db,
                plant_id=self.plant_id,
                content=string_message,
                sender="ai",
                pad_values=self.emotional_model.get_highest_severity_pad()
            )
        except Exception as e:
            self.logger.error(f"Database error while adding AI response: {str(e)}")
                # Manage memory
        current_summary = self.summarized_history
        self.chat_history, self.summarized_history = helper.manage_memory(
            chat_history=self.chat_history,
            chroma_manager=self.chroma_manager,
            summarized_history=self.summarized_history,
            emodel=self.emotional_model,
            llm=self.llm
        )

        # Save new summary if changed
        if current_summary != self.summarized_history:
            self.logger.info("Summary changed, saving to database") 
            if isinstance(self.summarized_history.content, str):
                helper.add_message_to_db(
                    db=self.db,
                    plant_id=self.plant_id,
                    content=self.summarized_history.content,
                    sender="ai",
                    pad_values=self.emotional_model.get_highest_severity_pad(),
                    summary=True
                )
            else:
                self.logger.warning("Summary content is not a string")
        return string_message

    def check_flags(self) -> None:
        """Monitors plant conditions by checking various sensor flags."""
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
        """Processes immediate condition flags.

        Args:
            current_time: The current datetime.
        """
        immediate_flags = check_immediate_conditions(self.db, self.plant_id)
        if immediate_flags:
            self._add_flags(immediate_flags, current_time)
            self.every_ten = current_time
        else:
            self.logger.debug("No immediate flags to process")

    def _process_environmental_flags(self, current_time: datetime) -> None:
        """Processes environmental status flags.

        Args:
            current_time: The current datetime.
        """
        env_flags = check_environmental_status(
            self.db, self.plant_id, self.recent_flags, self.last_watered
        )
        if env_flags:
            self._add_flags(env_flags, current_time)
            for flag in env_flags:
                if "flag" in flag and flag["flag"] and "wat" in flag["flag"]:
                    self.last_watered = current_time
            self.last_run_mins_five = current_time
        else:
            self.logger.debug("No environmental flags to process")

    def _process_trend_flags(self, current_time: datetime) -> None:
        """Processes trend analysis flags.

        Args:
            current_time: The current datetime.
        """
        trend_flags = check_trends(self.db, self.plant_id)
        if trend_flags:
            self._add_flags(trend_flags, current_time)
            self.every_ten = current_time
        else:
            self.logger.debug("No trend flags to process")

    def _check_inactivity(self, current_time: datetime) -> None:
        """Checks for inactivity and adds boredom flag if needed.

        Args:
            current_time: The current datetime.
        """
        if (current_time - self.nothing_for_thirty).seconds >= 1800:
            self.logger.info("Nothing to do for 30 minutes")
            self._add_flag({"flag": ["huh"]}, current_time)

    def _cleanup_flags(self, current_time: datetime) -> None:
        """Removes flags older than 1 hour.

        Args:
            current_time: The current datetime.
        """
        self.recent_flags = [
            (flag, flag_time)
            for flag, flag_time in self.recent_flags
            if (current_time - flag_time).seconds <= 3600
        ]

    def _add_flag(self, flag: dict[str, list[str]], current_time: datetime) -> None:
        """Adds a single flag to the shared queue and recent flags.

        Args:
            flag: The flag to add.
            current_time: The current datetime.
        """
        if "flag" in flag:
            self.shared_queue.put({"flag": flag["flag"]})
            if flag["flag"]:
                self.recent_flags.append((flag["flag"], current_time))
            self.nothing_for_thirty = current_time
        else:
            self.logger.warning("Flag does not contain 'flag' key")

    def _add_flags(
        self, flags: list[dict[str, list[str]]], current_time: datetime
    ) -> None:
        """Adds multiple flags as a single message to the shared queue.

        Args:
            flags: list of flags to process.
            current_time: The current datetime.
        """
        if not flags:
            self.logger.warning("No flags to add")
            return

        combined_flags: list[str] = []
        for flag in flags:
            if not isinstance(flag, dict) or "flag" not in flag:
                self.logger.warning(f"Invalid flag format: {flag}")
                continue
            flag_value = flag["flag"]
            if isinstance(flag_value, list):
                combined_flags.extend(flag_value)
            else:
                self.logger.warning(f"Invalid flag value type: {type(flag_value)}")

        if combined_flags:
            self.shared_queue.put({"flag": combined_flags})
            self.recent_flags.append((combined_flags, current_time))
            self.nothing_for_thirty = current_time

    def setup_routes(self) -> None:
        """Sets up the routes for the API."""

        @self.app.route("/chat", methods=["POST"])
        def chat() -> tuple[Response, int]:
            """Handles incoming chat messages."""
            try:
                data = request.get_json()
                if not data or not isinstance(data, dict):
                    return jsonify({"error": "Invalid request format"}), 400

                message = data.get("message")
                if not message:
                    return jsonify({"error": "Message is required"}), 400

                # Add default flag if not present
                if "flag" not in message:
                    message["flag"] = ["hi"]

                self.logger.info(f"Processing chat message: {message}")

                # Add to shared queue
                self.shared_queue.put(
                    {"flag": message["flag"], "message": message.get("message", "")}
                )

                # Process and get response
                response = self.process_messages(return_message=True)

                if response:
                    return jsonify({"response": response}), 200
                return jsonify({"error": "No response generated"}), 500

            except Exception as e:
                self.logger.error(f"Chat error: {str(e)}")
                return jsonify({"error": "Internal server error"}), 500

        @self.app.route("/health", methods=["GET"])
        def health_check() -> tuple[Response, int]:
            """Health check endpoint."""
            try:
                return jsonify({"status": "healthy"}), 200
            except Exception as e:
                self.logger.error(f"Health check error: {str(e)}")
                return jsonify({"error": "Service unhealthy"}), 500

        @self.app.route("/chat/history", methods=["GET"])
        def get_chat() -> tuple[Response, int]:
            """Gets chat history."""
            try:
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

                response = self.db.execute_query(query, (self.plant_id,))

                if response and response[0]["chat_history"]:
                    chat_history = json.loads(response[0]["chat_history"])
                    return jsonify({"data": chat_history}), 200

                return jsonify({"data": []}), 200

            except Exception as e:
                self.logger.error(f"Get chat error: {str(e)}")
                return jsonify({"error": "Failed to get chat history"}), 500

        @self.app.route("/sensor/data", methods=["GET"])
        def get_sensor_data() -> tuple[Response, int]:
            """Gets sensor data."""
            try:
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

                response = self.db.execute_query(query, (self.plant_id,))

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

            except Exception as e:
                self.logger.error(f"Get sensor data error: {str(e)}")
                return jsonify({"error": "Failed to get sensor data"}), 500
