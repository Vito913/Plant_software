import logging
import json
import time
import sys
from datetime import datetime, timedelta
from collections import deque
import threading
from flask import Flask, request, jsonify

from langchain_openai import ChatOpenAI
import traceback
from database import Database
from emotional_model import EmotionalResponse
from flagger import environ_flagger, message_flagger
from agent import run_agent
from server_code import MQTTService
import helper as help
from chroma_manager import chroma_manager
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

logger = logging.getLogger(__name__)


class PlantMonitoringSystem:
    def __init__(self, plant_id: int, plant_type: str):
        self.plant_id = plant_id
        self.plant_type = plant_type
        self.db: Database = None
        self.mqtt_service = None
        self.shared_dict = deque()
        self.last_run_second = datetime.now()
        self.last_run_mins_five = datetime.now()
        self.nothing_for_thirty = datetime.now()
        self.call_count = 0
        self.recent_interactions = []
        self.summarized_history = [AIMessage(content="Initial state")]
        self.running = False
        self.emotional_response = None
        self.app = Flask(__name__)
        self.setup_routes()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)

    def setup_routes(self):
        @self.app.route("/chat", methods=["POST"])
        def chat():
            data = request.json
            message = data.get("message")
            if not message:
                return jsonify({"error": "No message provided"}), 400

            try:
                logger.info(f"Received message: {message}")
                self.add_message_to_db(message, "human")
                self.shared_dict.append({"flag": ["hi"], "message": message})

                # Process the message and get the response
                response = self.process_messages()

                if response:
                    logger.info(f"Sending response to frontend: {response}")
                    return jsonify({"status": "complete", "response": response}), 200
                else:
                    logger.warning("No response generated")
                    return jsonify(
                        {
                            "status": "processing",
                            "message": "No response generated. Please try again.",
                        }
                    ), 202
            except Exception as e:
                logger.error(f"Error processing message: {str(e)}")
                return jsonify(
                    {"error": "An error occurred processing your message"}
                ), 500

        @self.app.route("/health", methods=["GET"])
        def health_check():
            return jsonify({"status": "healthy"}), 200

    def get_last_ai_message(self):
        query = """
        SELECT content FROM chat_history 
        WHERE message_type = 'ai' AND plant_id = %s 
        ORDER BY timestamp DESC LIMIT 1
        """
        result = self.db.execute_query(query, (self.plant_id,))
        if result and result[0]["content"]:
            logger.info(f"Retrieved AI message: {result[0]['content']}")
            return result[0]["content"]
        else:
            logger.warning("No AI message found in the database")
            return None

    def initialize(self):
        try:
            logger.info("Checking database...")
            Database.check_db()
        except Exception as e:
            logger.error(f"Error checking database: {str(e)}")
            sys.exit(1)
        logger.info("Database check successful")
        with open("./.secrets/credentials.json", "r") as f:
            credentials = json.load(f)
        self.db = Database.get_instance(credentials)
        self.mqtt_service = MQTTService(host="mqtt", database=self.db)
        self.mqtt_service.start()
        logger.info("MQTT service started successfully")

        logger.info("Initializing emotional pipeline...")
        self.emotional_response = EmotionalResponse(
            initial_pad={"pleasure": 0, "arousal": 0, "dominance": 0},
            decay_rate=0.1,
            emotional_stability=0.5,
            max_episode_duration= timedelta(hours=12),
            llm=self.llm,
        )
        logger.info("Emotional pipeline initialized successfully")

    def run(self):
        self.running = True
        mqtt_thread = threading.Thread(target=self.mqtt_loop)
        process_thread = threading.Thread(target=self.process_messages)
        flag_thread = threading.Thread(target=self.check_flags)
        api_thread = threading.Thread(target=self.run_api)

        mqtt_thread.start()
        process_thread.start()
        flag_thread.start()
        api_thread.start()

        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received. Exiting.")
        except Exception as e:
            logger.error(f"Error in main loop: {str(e)}")
        finally:
            self.running = False
            mqtt_thread.join()
            process_thread.join()
            flag_thread.join()
            api_thread.join()
            if self.mqtt_service:
                self.mqtt_service.stop()

            # Save final state to Chroma
            final_state = {
                "recent_interactions": self.recent_interactions,
                "summarized_history": self.summarized_history,
                "emotionality": help.get_emotionality(self.db, self.plant_id),
            }
            pad_values = final_state["emotionality"]["current_pad"]
            chroma_manager.add_interaction(
                time=help.get_time(),
                emotionality=pad_values,
                summary=f"Final state: {json.dumps(final_state)}",
            )
            logger.info("Final state saved to Chroma")

    def run_api(self):
        self.app.run(host="0.0.0.0", port=5000)

    def mqtt_loop(self):
        while self.running:
            if not self.mqtt_service.is_connected():
                logger.warning("MQTT service is disconnected. Reconnecting...")
                try:
                    self.mqtt_service.start()
                except Exception as e:
                    logger.error(f"Error starting MQTT service: {str(e)}")
                    time.sleep(5)
            time.sleep(1)

    def process_messages(self):
        while self.running:
            if self.shared_dict:
                one_dict = self.shared_dict.popleft()
                logger.info(f"Processing message: {one_dict}")
                try:
                    # Process flags if present
                    if "flag" in one_dict:
                        content, sender = help.process_flags(
                            one_dict,
                            llm=self.llm,
                        )
                        
                        if sender == "human":
                            new_message = HumanMessage(content=content)
                        else:
                            new_message = SystemMessage(content=content)
                    else:
                        # can fail here as there can be no message
                        new_message = SystemMessage(content=one_dict["message"])
                        

                    chat_history = self.recent_interactions + self.summarized_history
                    current_message = new_message
                    agent_output = run_agent(
                        chat_history=chat_history,
                        current_message=current_message,
                        call_count=self.call_count,
                        emotional_model=self.emotional_response,
                    )
                    logger.info("Agent done processing message")
                    logger.info(f"Agent output: {agent_output}")
                    self.call_count += 1
                    
                    self.recent_interactions.append(new_message)
                
                    # add the interaction to the recent interactions list
                    # Save the AI response to the database
                    self.add_message_to_db(
                        new_message.content,
                        sender,
                        agent_output["intermediate_steps"]["emotionality"],
                    )
                    
                    self.add_message_to_db(
                        agent_output["output"],
                        "ai",
                        agent_output["emotionality"]["current_pad"],
                    )
                    
                    return agent_output["output"]  # Return the final output
                except Exception as e:
                    logger.error(f"Error processing message: {str(e)}")
                    logger.error(traceback.format_exc())
                    return "An error occurred while processing your message."

            else:
                time.sleep(0.1)
        return None  # Return None if the loop is exited

    def get_latest_sensor_data(self):
        query = """
        SELECT sensor_type, value
        FROM reading
        JOIN sensor ON reading.sensor_id = sensor.sensor_id
        WHERE sensor.plant_id = %s
        AND reading.timestamp = (
            SELECT MAX(timestamp)
            FROM reading r2
            JOIN sensor s2 ON r2.sensor_id = s2.sensor_id
            WHERE s2.sensor_type = sensor.sensor_type
            AND s2.plant_id = sensor.plant_id
        )
        """
        result = self.db.execute_query(query, (self.plant_id,))
        return {row["sensor_type"]: row["value"] for row in result}

    def check_flags(self):
        while self.running:
            current_time = datetime.now()

            if (current_time - self.last_run_mins_five).seconds >= 120:
                self.last_run_mins_five = current_time
                addition = environ_flagger(self.db, self.plant_id)
                if addition:
                    self.shared_dict.append(addition)
                    logger.info(f"Flagged: {addition}")
                    self.nothing_for_thirty = current_time

            if (current_time - self.last_run_second).seconds >= 1:
                self.last_run_second = current_time
                addition = message_flagger(self.db, self.plant_id)
                if addition:
                    self.shared_dict.append(addition)
                    logger.info(f"Flagged: {addition}")
                    self.nothing_for_thirty = current_time

            if (current_time - self.nothing_for_thirty).seconds >= 1800:
                logger.info("Nothing to do for 30 minutes")
                self.shared_dict.append({"flag": ["huh"]})
                self.nothing_for_thirty = current_time

            time.sleep(0.1)

    def add_message_to_db(self, message, message_type, pad_values=None,):
        
        query = """
        INSERT INTO chat_history (content, message_type, processed, plant_id, emotionality)
        VALUES (%s, %s, True, %s, %s)
        """
        emotionality_json = json.dumps(pad_values) if (pad_values) else None
        logger.info(
            f"Adding message to database: {message}, type: {message_type}, emotionality: {pad_values}"
        )
        self.db.execute_query(
            query, (message, message_type, self.plant_id, emotionality_json)
        )
