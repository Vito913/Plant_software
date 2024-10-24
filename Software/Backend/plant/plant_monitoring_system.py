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
from flagger import environ_flagger, humidity_spike
from agent import run_agent
from server_code import MQTTService
import helper as help
from chroma_manager import chroma_manager
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

logger = logging.getLogger(__name__)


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
        add_message_to_db(content: str, sender: str, pad_values: PadValues, summary: bool = False): Adds a message to the database."""
        
    def __init__(self, plant_id: int, plant_type: str):
        self.running = False #see if system is running
        
        self.plant_id = plant_id
        self.plant_type = plant_type
        
        self.db: Database = None
        self.mqtt_service = None
        
        self.shared_dict = deque()

        self.last_run_mins_five = datetime.now() - timedelta(minutes=5) # check flags
        self.nothing_for_thirty = datetime.now() # prompt the agent every 30 minutes to do something
        self.has_been_watered = datetime.now() # used to remind the sensor that the water is not too high 
        self.every_ten = datetime.now() # check if drastic changes have been made in humidity
        self.last_watered = datetime.now() - timedelta(hours=1) # check if the plant has been watered, init for 1h ago so check is valid
        self.call_count = 0 
        
        # chat history and summarized history
        self.chat_history = []
        self.summarized_history = SystemMessage(content="You have just awoken from a slumber")

        self.emotional_response = None

        self.app = Flask(__name__)
        self.setup_routes()

        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)

        self.recent_flags = []


    def initialize(self):
        logger.info("Initializing emotional pipeline...")
        # initializes the emotional model pipeline, might take up to a couple of minutes to load.
        self.emotional_response = EmotionalResponse(
            initial_pad={"pleasure": 0, "arousal": 0, "dominance": 0},
            decay_rate=0.01,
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

        # connect to that database
        self.db = Database.get_instance(config_file)
        
        # connect to the MQTT service
        self.mqtt_service = MQTTService(host="mqtt", database=self.db)
        # start the service 
        self.mqtt_service.start()
        logger.info("MQTT service started successfully")

        # Restart the count for flags
        self.nothing_for_thirty = datetime.now()
        self.last_run_mins_five = datetime.now()
        
    def run(self):
        self.running = True
        mqtt_thread = threading.Thread(target=self.mqtt_loop)
        process_thread = threading.Thread(target=self.process_messages)
        flag_thread = threading.Thread(target=self.check_flags)
        api_thread = threading.Thread(target=self.run_api)
        cleanup_thread = threading.Thread(target=self.db.schedule_hourly_cleanup, daemon=True)
        
        # starts the threads
        mqtt_thread.start()
        process_thread.start()
        flag_thread.start()
        api_thread.start()
        cleanup_thread.start()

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
            cleanup_thread.join()

            if self.mqtt_service:
                self.mqtt_service.stop()
            # Save final state to Chroma
            final_state = {
                "chat_history": self.chat_history,
                "summarized_history": self.summarized_history,
            }
            
            pad_values = self.emotional_response.get_highest_severity_pad()
            chroma_manager.add_interaction(
                time=help.get_time().strftime("%Y-%m-%d %H:%M:%S"),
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
            

    def process_messages(self, return_message=False):
        while self.running:
            if self.shared_dict:
                one_dict = self.shared_dict.popleft()
                logger.info(f"Processing message: {one_dict}")
                try:
                    # Ensure the summarized history is in chat history
                    if self.summarized_history and self.summarized_history not in self.chat_history:
                        self.chat_history.insert(0,self.summarized_history)
                    
                    # Process flags and create message
                    if "flag" in one_dict:
                        content, sender = help.process_flags(one_dict, llm=self.llm)
                        new_message = (
                            HumanMessage(content=content) if sender == "human" 
                            else SystemMessage(content=content)
                        )
                    else:
                        logger.warning("No Flags to process")
                        continue
                    
                    # Add new message and get agent response
                    self.chat_history.append(new_message)
                    agent_output = run_agent(
                        plant_type=self.plant_type,
                        chat_history=self.chat_history,
                        call_count=self.call_count,
                        emotional_model=self.emotional_response,
                    )
                    self.call_count += 1
    
                    # Add AI response to chat history
                    ai_message = AIMessage(content=agent_output["final_message"])
                    self.chat_history.append(ai_message)
    
                    # Save messages to database
                    if sender == "environment":
                        sender = "system"
                    self.add_message_to_db(
                        new_message.content,
                        sender,
                        agent_output["pad_before"]
                    )
                    self.add_message_to_db(
                        ai_message.content,
                        "ai",
                        self.emotional_response.get_pad()
                    )
    
                    # Manage memory
                    tokens_in_chat = sum(len(msg.content.split()) for msg in self.chat_history)
                    logger.info(f"Current token count: {tokens_in_chat}")
                    
                    current_summary = self.summarized_history
                    self.chat_history, self.summarized_history = help.manage_memory(
                        chat_history=self.chat_history,
                        summarized_history=self.summarized_history,
                        emodel=self.emotional_response,
                        llm=self.llm,
                        max_recent=8,  # Explicitly set max_recent
                        max_memory_tokens=2048  # Explicitly set max_tokens
                    )
    
                    # Save new summary if it changed
                    if current_summary != self.summarized_history:
                        logger.info("Summary changed, saving to database")
                        self.add_message_to_db(
                            content=self.summarized_history.content,
                            sender="ai",
                            pad_values=self.emotional_response.get_pad(),
                            summary=True
                        )
    
                    if return_message:
                        return agent_output["final_message"]
    
                except Exception as e:
                    logger.error(f"Error processing message: {str(e)}")
                    logger.error(traceback.format_exc())
    
            else:
                time.sleep(1)
        return None

    def check_flags(self):
        while self.running:
            current_time = datetime.now()
            # every 5 minutes check if there is anything out of bounds in the optimal environment
            if (current_time - self.last_run_mins_five).seconds >= 300:
                # reset the time as new flag has been checked
                self.last_run_mins_five = current_time
                addition = environ_flagger(self.db, self.plant_id, self.recent_flags,self.last_watered)
                if addition:
                    self.shared_dict.append(addition)
                    self.recent_flags.append((addition["flag"], current_time))
                    # reset the time as new flag has been added
                    self.nothing_for_thirty = current_time
                    if addition["flag"] == ["wat"]:
                        self.has_been_watered = current_time
            # check if there has been no activity for 30 minutes
            if (current_time - self.nothing_for_thirty).seconds >= 1800:
                logger.info("Nothing to do for 30 minutes")
                self.shared_dict.append({"flag": ["huh"]})
                self.nothing_for_thirty = current_time

            if (current_time -self.every_ten).seconds > 30:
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
                response = self.process_messages(return_message=True)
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
            
