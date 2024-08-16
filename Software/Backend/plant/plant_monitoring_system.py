import logging
import json
import time
import sys
from datetime import datetime
from collections import deque
import threading

from langchain_openai import ChatOpenAI

from emotional_model import EmotionalResponse
from flagger import environ_flagger, message_flagger
from agent import run_agent  # Updated import
from server_code import MQTTService
from database import Database
import helper as help
from chroma_manager import chroma_manager  # New import

logger = logging.getLogger(__name__)

class PlantMonitoringSystem:
    def __init__(self):
        self.db: Database
        self.mqtt_service: MQTTService
        self.shared_dict = deque()
        self.last_run_second = datetime.now()
        self.last_run_mins_five = datetime.now()
        self.nothing_for_thirty = datetime.now()
        self.call_count = 0
        self.recent_interactions = []
        self.summarized_history = ""
        
        self.running = False

    def initialize(self):
        try:
            logger.info("Checking database...")
            Database.check_db()
        except Exception as e:
            logger.error(f"Error checking database: {str(e)}")
            sys.exit(1)
        logger.info("Database check successful")
        with open("./.secrets/credentials.json", 'r') as f:
            credentials = json.load(f)
        self.db = Database.get_instance(credentials)
        self.mqtt_service = MQTTService(host="mqtt", database=self.db)
        self.mqtt_service.start()
        logger.info("MQTT service started successfully")
        
        logger.info("Initializing emotional pipeline...")
        # Initialize the EmotionalResponse
        self.emotional_response = EmotionalResponse()
        logger.info("Emotional pipeline initialized successfully")
        self.last_run_mins_five = datetime.now()
        self.last_run_second = datetime.now()
        self.nothing_for_thirty = datetime.now()
        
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
                agent_output = run_agent(shared_dict=one_dict, db=self.db, call_count=self.call_count)
                logger.info("Agent done processing message")
                logger.info(f"Agent output: {agent_output}")
                self.call_count += 1
                # Update recent interactions and summarized history
                logger.info("Managing memory")
                self.recent_interactions, self.summarized_history = help.manage_memory(
                    self.recent_interactions,
                    self.summarized_history,
                    {"time": help.get_time(), "emotionality": agent_output['emotionality'], "summary": agent_output['output']},
                    llm= ChatOpenAI(model="gpt-4o-mini",temperature=0.8)
                )
                # Log the output
                logger.info(f"Agent output: {agent_output['output']}")
                logger.info(f"Updated emotionality: {agent_output['emotionality']}")

                # Update Chroma after the agent creates a final response
                pad_values = agent_output['emotionality']['current_pad']
                chroma_manager.add_interaction(
                    time=help.get_time(),
                    emotionality=pad_values,  # Only use PAD values
                    summary=agent_output['output']
                )

            else:
                time.sleep(0.1)


    def check_flags(self):
        while self.running:
            current_time = datetime.now()
            
            if (current_time - self.last_run_mins_five).seconds >= 120: 
                self.last_run_mins_five = current_time
                addition = environ_flagger(self.db, 1)
                if addition:
                    self.shared_dict.append(addition)
                    logger.info(f"Flagged: {addition}")  
                    self.nothing_for_thirty = current_time

            if (current_time - self.last_run_second).seconds >= 1:
                self.last_run_second = current_time
                addition = message_flagger(self.db, 1)
                if addition:
                    self.shared_dict.append(addition)
                    logger.info(f"Flagged: {addition}")
                    self.nothing_for_thirty = current_time

            if (current_time - self.nothing_for_thirty).seconds >= 1800:
                logger.info("Nothing to do for 30 minutes")
                self.shared_dict.append({"flag": ["huh"]})
                self.nothing_for_thirty = current_time

            time.sleep(0.1)

    def run(self):
        # Check if the system is running
        self.running = True
        # Create threads for MQTT, processing messages, and checking flags
        mqtt_thread = threading.Thread(target=self.mqtt_loop)
        process_thread = threading.Thread(target=self.process_messages)
        flag_thread = threading.Thread(target=self.check_flags)

        # Start the threads
        mqtt_thread.start()
        process_thread.start()
        flag_thread.start()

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
            if self.mqtt_service:
                self.mqtt_service.stop()
                logger.info("MQTT service stopped successfully")
            
            # Save final state to Chroma
            final_state = {
                "recent_interactions": self.recent_interactions,
                "summarized_history": self.summarized_history,
                "emotionality": help.get_emotionality(self.db, 1)  # Assuming plant_id is 1
            }
            pad_values = final_state['emotionality']['current_pad']
            chroma_manager.add_interaction(
                time=help.get_time(),
                emotionality=pad_values,  # Only use PAD values
                summary=f"Final state: {json.dumps(final_state)}"
            )
            logger.info("Final state saved to Chroma")