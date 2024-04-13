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
call_count = 0
last_run_second = datetime.now()
last_run_mins_five = datetime.now()

async def run_agent_async(shared_dict):
    logger.info("Starting agent")
    global call_count
    while True:
        if shared_dict:
            current_dict = shared_dict.popleft()
            run_agent(current_dict,call_count)
            call_count += 1
        await asyncio.sleep(1)

async def await_flags(shared_dict, db):
    logger.info("Awaiting flags")
    global last_run_second, last_run_mins_five  
    while True:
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

async def run_server_async():
    logger.info("Starting server")
    mqtt_service = MQTTService()
    await mqtt_service.start()


async def main():
    task1 = asyncio.create_task(run_agent_async(shared_dict ,db))
    task2 = asyncio.create_task(await_flags(shared_dict, db))
    task3 = asyncio.create_task(run_server_async())
    try:
        logger.info("Running tasks")
        await asyncio.gather(task1, task2, task3)
    except KeyboardInterrupt:
        logger.warning("KeyboardInterrupt on the main function")
        task1.cancel()
        task2.cancel()
        task3.cancel()
        await asyncio.gather(task1, task2, task3, return_exceptions=True)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting main")
    asyncio.run(main())
