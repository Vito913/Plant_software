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
from emotional_model import EmotionalResponse, PadValues
from flagger import environ_flagger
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
        self.chat_history = []
        self.summarized_history = SystemMessage(content="You have just awoken from a slumber")
        self.running = False
        self.emotional_response = None
        self.app = Flask(__name__)
        self.setup_routes()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)
        self.recent_flags = []


    def initialize(self):
        logger.info("Initializing emotional pipeline...")
        self.emotional_response = EmotionalResponse(
            initial_pad={"pleasure": 0, "arousal": 0, "dominance": 0},
            decay_rate=0.1,
            emotional_stability=0.5,
            max_episode_duration=timedelta(hours=12),
            llm=self.llm,
        )
        logger.info("Emotional pipeline initialized successfully")
        try:
            config_file = open("./.secrets/credentials.json", "r")
        except FileNotFoundError:
            logger.error("Config file not found. Exiting.")
            sys.exit(1)
        try:
            logger.info("Checking database...")
            Database.check_db(db_credentials=config_file)
        except Exception as e:
            logger.error(f"Error checking database: {str(e)}")
            sys.exit(1)
        logger.info("Database check successful")

        self.db = Database.get_instance(config_file)
        self.mqtt_service = MQTTService(host="mqtt", database=self.db)
        self.mqtt_service.start()
        logger.info("MQTT service started successfully")

        # Restart the count for flags
        self.nothing_for_thirty = datetime.now()
        self.last_run_mins_five = datetime.now()
        self.last_run_second = datetime.now()
        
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
                "chat_history": self.chat_history,
                "summarized_history": self.summarized_history,
            }
            
            pad_values = self.emotional_response.get_highest_severity_pad()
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
                    # Start assessing the message
                    # check if the summarized history is in the chat history
                    if self.summarized_history and self.summarized_history not in self.chat_history:
                        # if not add it to the chat history
                        self.chat_history.append(self.summarized_history)
                        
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
                        logger.warning("No Flags to process")
                    # add the message to the chat history
                    self.chat_history = self.chat_history + [new_message]
                    
                    # run the agent and get the output
                    agent_output = run_agent(
                        plant_type=self.plant_type,
                        chat_history=self.chat_history,
                        call_count=self.call_count,
                        emotional_model=self.emotional_response,
                    )
                    
                    logger.info("Agent done processing message")
                    logger.info(f"Agent output: {agent_output}")
                    
                    # increment the call count
                    self.call_count += 1

                    # add the AI response to the chat history
                    self.chat_history.append(AIMessage(agent_output["final_message"]))
                    # add the interaction to the recent interactions list
                    if sender == "environment":
                        sender = "system"
                    
                    # Save the human message to the database
                    self.add_message_to_db(
                        new_message.content,
                        sender,
                        agent_output["pad_before"],
                    )
                    # Save the AI response to the database
                    self.add_message_to_db(
                        agent_output["final_message"],
                        "ai",
                        self.emotional_response.get_pad(),
                    )
                    
                    current_summary = self.summarized_history
                    # Manage memory based on the number of interactions and their length
                    self.chat_history, self.summarized_history = (
                        help.manage_memory(
                            chat_history=self.chat_history,
                            summarized_history=self.summarized_history,
                            emodel=self.emotional_response,
                            llm = self.llm,
                        )
                    )
                    if current_summary != self.summarized_history:
                        self.add_message_to_db(
                            content=self.summarized_history.content,
                            sender="ai",
                            pad_values = self.emotional_response.get_pad(),
                            summary=True,
                        )
                    return agent_output["final_message"]  # Return the final output
                except Exception as e:
                    logger.error(f"Error processing message: {str(e)}")
                    logger.error(traceback.format_exc())
                    return "An error occurred while processing your message."
            else:
                time.sleep(1)
        return None  # Return None if the loop is exited

    def check_flags(self):
        while self.running:
            current_time = datetime.now()
            # every 5 minutes check if there is anything out of bounds in the optimal environment
            if (current_time - self.last_run_mins_five).seconds >= 300:
                # reset the time as new flag has been checked
                self.last_run_mins_five = current_time
                addition = environ_flagger(self.db, self.plant_id,self.recent_flags)
                if addition:
                    self.shared_dict.append(addition)
                    self.recent_flags.append((addition["flag"], current_time))
                    # reset the time as new flag has been added
                    self.nothing_for_thirty = current_time
            # check if there has been no activity for 30 minutes
            if (current_time - self.nothing_for_thirty).seconds >= 1800:
                logger.info("Nothing to do for 30 minutes")
                self.shared_dict.append({"flag": ["huh"]})
                self.nothing_for_thirty = current_time

            
            # check if any of the flags expired
            if self.recent_flags:
                self.recent_flags = [
                    # remove the flag if it has been more than an hour
                    (flag, time) for flag, time in self.recent_flags if (current_time - time).seconds <= 3600
                ]
            
            time.sleep(1)
        
    def setup_routes(self):
        """Sets up the routes for the API.

        Returns:
            json: the response that the API should return
        """
        # Route for sending 
        @self.app.route("/chat", methods=["POST"])
        def chat():
            data = request.json
            message = data.get("message")
            if not message:
                return jsonify({"error": "No message provided"}), 400
            try:
                logger.info(f"Received message: {message}")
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
                
                if response and response[0]['chat_history']:
                    chat_history = json.loads(response[0]['chat_history'])
                    logger.info(f"Retrieved {len(chat_history)} chat history entries")
                    return jsonify({"data": chat_history}), 200
                else:
                    logger.info("No chat history found")
                    return jsonify({"data": []}), 200
            except Exception as e:
                logger.error(f"Error retrieving chat history: {str(e)}")
                logger.error(traceback.format_exc())
                return jsonify({"error": "An error occurred retrieving chat history", "details": str(e)}), 500
            
    def add_message_to_db(self, content: str, sender: str, pad_values:PadValues,summary:bool= False) -> None:
        """
        Add a message to the database.

        Args:
        content (str): The content of the message.
        sender (str): The sender of the message ('human', 'ai', or 'system').
        pad_values (Dict[str, float]): The PAD (Pleasure, Arousal, Dominance) values.
        summary (bool): Whether the message is a summary of the chat history.

        """
        try:
            query = """
            INSERT INTO chat_history (plant_id, message_type, content, emotionality, processed, summary)
            VALUES (%s, %s, %s, %s, TRUE, %s)
            """
            emotionality_json = json.dumps(pad_values)
            params = (self.plant_id, sender, content, emotionality_json, summary)
            self.db.execute_query(query, params)
            logger.info(f"Added message to database: sender={sender}, content={content[:50]}...")
        except Exception as e:
            logger.error(f"Error adding message to database: {str(e)}")
