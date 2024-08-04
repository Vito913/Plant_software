import logging
import json
import time
import sys
from datetime import datetime
from collections import deque
import threading

from flagger import environ_flagger, message_flagger
from remade_ai import run_agent_2
from server_code import MQTTService
from database import Database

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
        
        self.running = False

    def initialize(self):
        try:
            Database.check_db()
        except Exception as e:
            logger.error(f"Error checking database: {str(e)}")
            sys.exit(1)

        with open("./.secrets/credentials.json", 'r') as f:
            credentials = json.load(f)
        self.db = Database.get_instance(credentials)
        self.mqtt_service = MQTTService(host="mqtt", database=self.db)
        self.mqtt_service.start()
        logger.info("MQTT service started successfully")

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
                run_agent_2(shared_dict=one_dict,call_count= self.call_count,db=self.db)
                self.call_count += 1
            else:
                time.sleep(0.1)

    def check_flags(self):
        while self.running:
            current_time = datetime.now()
            
            if (current_time - self.last_run_mins_five).seconds >=120: ## change here to 5 mins later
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
                self.shared_dict.append({"huh": None})
                self.nothing_for_thirty = current_time

            time.sleep(0.1)

    def run(self):
        self.running = True
        mqtt_thread = threading.Thread(target=self.mqtt_loop)
        process_thread = threading.Thread(target=self.process_messages)
        flag_thread = threading.Thread(target=self.check_flags)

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
