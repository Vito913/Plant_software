# My files
from flagger import environ_flagger, message_flagger
#from ai import run_agent
from remade_ai import run_agent_2
from server_code import MQTTService#, CustomMQTTClient
from database import Database


# External files
from datetime import datetime
from collections import deque
import logging
import json
import argparse
import time
import sys

# start logging for the main file
logger = logging.getLogger(__name__)

# gets credentials for the database from a file --- fix later
with open("./.secrets/credentials.json", 'r') as f:
    credentials = json.load(f)


def main():
    """Main loop of the agent. Checks the database for new messages and flags them for processing.
    After flagging the messages, the agent processes them and saves the results back to the database."""
    
    # Initialize the database and check if it is working
    try:
        Database.check_db()
        db = Database.get_instance(credentials)
    except Exception as e:
        logger.error(f"Error connecting to database: {str(e)}")
        sys.exit(1)
    shared_dict = deque()
    last_run_second = datetime.now()
    last_run_mins_five = datetime.now()
    nothing_for_thirty = datetime.now()
    call_count = 0
    max_retries = 3
    mqtt_service = None

    # Attempt to start the MQTT service with retries
    for attempt in range(max_retries):
        try:
            mqtt_service = MQTTService(host="mqtt",database=db)
            mqtt_service.start()
            logger.info("MQTT service started successfully")
            break
        except Exception as e:
            logger.error(f"MQTT service failed to start on attempt {attempt + 1}")
            logger.error(f"Error: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(5)
            else:
                logger.critical("MQTT service failed to start after maximum retries. Exiting.")
                return

    # If the MQTT service failed to start, exit the program
    if mqtt_service is None:
        logger.critical("Failed to initialize MQTT service. Exiting.")
        return
    
    # Main loop of the plant
    # shared dict used to pass data between the flagger for the agent
    try:
        while True:    
            if shared_dict:
                one_dict = shared_dict.popleft()
                run_agent_2(one_dict, call_count, db)
                call_count += 1
            else:
                if (datetime.now() - last_run_mins_five).seconds >= 300:
                    last_run_mins_five = datetime.now()
                    addition = environ_flagger(db, 1)
                    if addition:
                        shared_dict.append(addition)
                        logger.info(f"Flagged: {addition}")  
                        nothing_for_thirty = datetime.now()      
                if (datetime.now() - last_run_second).seconds >= 1:
                    last_run_second = datetime.now()
                    addition = message_flagger(db, 1)
                    if addition:
                        shared_dict.append(addition)
                        logger.info(f"Flagged: {addition}")
                        nothing_for_thirty = datetime.now()
                if (datetime.now() - nothing_for_thirty).seconds >= 1800:
                    logger.info("Nothing to do for 30 minutes")
                    shared_dict.append({"huh": None})
                    nothing_for_thirty = datetime.now()

            mqtt_service.client.loop(timeout=1.0)  # Process MQTT messages with a timeout
            time.sleep(0.1)  # Add a small delay to prevent tight looping
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Exiting.")
    except Exception as e:
        logger.error(f"Error in main loop: {str(e)}")
    finally:
        if mqtt_service:
            mqtt_service.stop()
            logger.info("MQTT service stopped successfully")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="main file for plant project",
                                     description="Runs the agent, and the interactions with the server")
    parser.add_argument("--verbose", "-v", help="enable debug logging", action="store_true")
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("Starting main")
    main()