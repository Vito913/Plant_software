# My files
from flagger import environ_flagger, message_flagger
from ai import run_agent
from server_code import MQTTService
from database import Database
# External files
from datetime import datetime
from collections import deque
import asyncio
import logging
import json

# start logging for the main file
logger = logging.getLogger(__name__)


# Mysql connection
with open('plant/credentials.json', 'r') as f:
    credentials = json.load(f)


db = Database(credentials).get_connection()
shared_dict = deque()

def main():
    last_run_second = datetime.now()
    last_run_mins_five = datetime.now()
    call_count = 0
    mqtt = MQTTService(db)
    mqtt.start()
    while True:    
        if shared_dict:
            one_dict = shared_dict.popleft()
            run_agent(one_dict,call_count,db)
            call_count += 1
        else:
            if (datetime.now() - last_run_second).seconds >= 1:
                last_run_second = datetime.now()
                addition = message_flagger(db)
                # check if the map is empty
                if addition:
                    shared_dict.append(addition)
                    logger.info(f"Flagged: {addition}")
            if (datetime.now() - last_run_mins_five).seconds >= 300:
                last_run_mins_five = datetime.now()
                addition = environ_flagger(db)
                if addition:
                    shared_dict.append(addition)
                    logger.info(f"Flagged: {addition}")        


        
    
    
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    logger.info("Starting main")
    asyncio.run(main())
