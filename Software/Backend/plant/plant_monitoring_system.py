import logging
import json
import time
from datetime import datetime, timedelta
from collections import deque
import threading
from flask import Flask, request, jsonify
from langchain_openai import ChatOpenAI
import traceback

from numpy import pad
from database import Database
from transformers import Pipeline
from emotional_model import EmotionalResponse, PadValues
from flagger import environ_flagger, humidity_spike
from agent import PlantAgent
from server_code import MQTTService
import helper as helper
from chroma_manager import chroma_manager
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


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
        emotional_classifier: Pipeline,
        mqtt_service: MQTTService,
    ):
        # Removed internal logging configuration
        self.logger = logging.getLogger(f"PlantMonitoringSystem-{plant_id}")

        self.running = False  # see if system is running

        self.plant_id = plant_id
        self.plant_type = plant_type

        self.db = db
        self.llm = llm
        self.agent_type = agent_type
        self.logger.info(
            "Starting PlantMonitoringSystem with agent type: {self.agent_type}"
        )
        self.shared_dict = deque()

        self.last_run_mins_five = datetime.now() - timedelta(minutes=5)  # check flags
        self.nothing_for_thirty = (
            datetime.now()
        )  # prompt the agent every 30 minutes to do something
        self.has_been_watered = (
            datetime.now()
        )  # used to remind the sensor that the water is not too high
        self.every_ten = (
            datetime.now()
        )  # check if drastic changes have been made in humidity
        self.last_watered = datetime.now() - timedelta(
            hours=1
        )  # check if the plant has been watered, init for 1h ago so check is valid

        self.classifier = emotional_classifier
        self.mqtt_service = None

        match self.agent_type:
            case "simple":
                pass
            case "complex":
                self.emotional_model = EmotionalResponse(
                    llm=self.llm, classifier=self.classifier
                )
                self.mqtt_service = mqtt_service

                # chat history and summarized history
                self.chat_history = []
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
                    chroma_manager.add_interaction(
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

    def process_messages(self, return_message: bool = False):
        self.logger.info("Starting message processing")
        while self.running:
            if self.shared_dict:
                one_dict = self.shared_dict.popleft()
                self.logger.debug(f"Popped message from shared_dict: {one_dict}")
                match self.agent_type:
                    case "complex":
                        self.logger.info(f"Processing message: {one_dict}")
                        try:
                            out = self.process_complex_agent(one_dict, return_message)
                            if return_message:
                                return out

                        except Exception as e:
                            self.logger.error(f"Error processing message: {str(e)}")
                            self.logger.error(traceback.format_exc())

            else:
                time.sleep(1)
        self.logger.info("Exiting message processing")

    def process_complex_agent(self, one_dict: deque, return_message: bool = False):
        if self.summarized_history and self.summarized_history not in self.chat_history:
            self.chat_history.insert(0, self.summarized_history)
        # Process flags and create message
        if "flag" in one_dict:
            content, sender = helper.process_flags(dict(one_dict), llm=self.llm)
            new_message = (
                HumanMessage(content=content)
                if sender == "human"
                else AIMessage(content=content)
            )
        else:
            self.logger.warning("No Flags to process")

        # Add new message and get agent response
        self.chat_history.append(new_message)
        agent_output = self.agent.run(chat_history=self.chat_history)
        # Add AI response to chat history
        if agent_output["final_message"] is None:
            self.logger.error("Agent output is None")
        else:
            ai_message = AIMessage(content=str(agent_output["final_message"]))
        self.chat_history.append(ai_message)
        # Save messages to database
        if sender == "environment":
            sender = "system"
        if type(agent_output["pad_before"]) is PadValues:
            pad_values = agent_output["pad_before"]
        else:
            self.logger.warning("PAD values not returned from agent, using default ones instead")
            pad_values = PadValues(pleasure=0.0, arousal=0.0, dominance= 0.0)

            
        helper.add_message_to_db(
            db=self.db,
            plant_id=self.plant_id,
            content=str(new_message.content),
            sender=sender,
            pad_values=pad_values,
        )
        helper.add_message_to_db(
            db=self.db,
            plant_id=self.plant_id,
            content=str(ai_message.content),
            sender="ai",
            pad_values=self.emotional_model.get_pad(),
        )

        # Manage memory
        current_summary = self.summarized_history
        self.chat_history, self.summarized_history = helper.manage_memory(
            chat_history=self.chat_history,
            summarized_history=self.summarized_history,
            emodel=self.emotional_model,
            llm=self.llm,
            max_recent=15,  # Explicitly set max_recent
            max_keep=5,  # Explicitly how many messages to keep in the summarized history
        )
        # Save new summary if it changed
        if current_summary != self.summarized_history:
            self.logger.info("Summary changed, saving to database")
            helper.add_message_to_db(
                db=self.db,
                plant_id=self.plant_id,
                content=str(self.summarized_history.content),
                sender="ai",
                pad_values=self.emotional_model.get_pad(),
                summary=True,
            )
        if return_message:
            return agent_output["final_message"]

    def check_flags(self):
        self.logger.info("Starting flag checking")
        while self.running:
            current_time = datetime.now()
            # every 5 minutes check if there is anything out of bounds in the optimal environment
            if (current_time - self.last_run_mins_five).seconds >= 300:
                # reset the time as new flag has been checked
                self.last_run_mins_five = current_time
                addition = environ_flagger(
                    self.db, self.plant_id, self.recent_flags, self.last_watered
                )
                if addition:
                    self.shared_dict.append(addition)
                    self.recent_flags.append((addition["flag"], current_time))
                    if addition["flag"] == ["wat"]:
                        self.has_been_watered = current_time

                    self.nothing_for_thirty = current_time
            # check if there has been no activity for 30 minutes
            if (current_time - self.nothing_for_thirty).seconds >= 1800:
                self.logger.info("Nothing to do for 30 minutes")
                self.shared_dict.append({"flag": ["huh"]})
                self.nothing_for_thirty = current_time

            if (current_time - self.every_ten).seconds > 30:
                self.every_ten = current_time
                flag = humidity_spike(self.db, self.plant_id, treshold=10)
                if flag:
                    self.shared_dict.append(flag)
                    self.recent_flags.append((flag["flag"], current_time))
                    self.nothing_for_thirty = current_time

            # check if any of the flags expired
            if self.recent_flags:
                self.recent_flags = [
                    # remove the flag if it has been more than an hour
                    (flag, time)
                    for flag, time in self.recent_flags
                    if (current_time - time).seconds <= 3600
                ]

            time.sleep(1)
        self.logger.info("Exiting flag checking")

    def setup_routes(self):
        """Sets up the routes for the API.

        Returns:
            json: the response that the API should return
        """

        # Route for sending
        @self.app.route("/chat", methods=["POST"])
        def chat():
            data = request.json
            if data:
                message = data.get("message")
            else:
                return jsonify({"error": "No data in request provided"}), 400
            if not message:
                return jsonify({"error": "No message provided"}), 400
            try:
                self.logger.info(f"Received message: {message}")
                self.shared_dict.append({"flag": ["hi"], "message": message})
                # Process the message and get the response
                response = self.process_messages(return_message=True)
                if response:
                    self.logger.info(f"Sending response to frontend: {response}")
                    return jsonify({"status": "complete", "response": response}), 200
                else:
                    self.logger.warning("No response generated")
                    return jsonify(
                        {
                            "status": "processing",
                            "message": "No response generated. Please try again.",
                        }
                    ), 202
            except Exception as e:
                self.logger.error(f"Error processing message: {str(e)}")
                return jsonify(
                    {"error": "An error occurred processing your message"}
                ), 500

        # Route for health check
        @self.app.route("/health", methods=["GET"])
        def health_check():
            return jsonify({"status": "healthy"}), 200

        # Route for getting chat history
        @self.app.route("/get_chat", methods=["GET"])
        def get_chat():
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
        def get_sensor_data():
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
