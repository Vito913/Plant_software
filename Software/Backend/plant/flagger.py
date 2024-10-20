import json
import logging
from database import Database as db
import datetime

logger = logging.getLogger(__name__)

with open('./json/plant.json', 'r') as f:
    optimal_stats = json.load(f)

def environ_flagger(db:db, plant_id: int, recent_flags:list) -> dict:
    logger.info(f"Starting environ_flagger for plant_id: {plant_id}")

    flags = []
    sensor_types = ['light', 'humidity', 'temperature', 'soil_moisture', 'shock']
    try:
        for sensor_type in sensor_types:
            query = """
                SELECT AVG(value) as avg_value, MAX(reading.timestamp) as last_reading
                FROM reading
                JOIN sensor ON reading.sensor_id = sensor.sensor_id
                WHERE sensor.sensor_type = %s AND sensor.plant_id = %s AND reading.timestamp >= NOW() - INTERVAL 5 MINUTE
            """
            logger.info(f"Executing query for {sensor_type}: {query}")
            result = db.execute_query(query, (sensor_type, plant_id))
            logger.info(f"Query result for {sensor_type}: {result}")
            
            if result and result[0]['avg_value'] is not None:
                avg = result[0]['avg_value']
                last_reading = result[0]['last_reading']
                logger.info(f"Sensor type: {sensor_type}, avg: {avg}, last reading: {last_reading}")

                if sensor_type == 'light':
                    if datetime.datetime.now().hour < 6 or datetime.datetime.now().hour > 18:
                        if avg < 1:
                            flags.append("ll")

                elif sensor_type == 'humidity':
                    if avg < optimal_stats['humidity_min']:
                        flags.append("hl")
                    if avg > optimal_stats['humidity_max']:
                        flags.append("hh")
                elif sensor_type == 'temperature':
                    if avg < optimal_stats['min_temp']:
                        flags.append("tl")
                    if avg > optimal_stats['max_temp']:
                        flags.append("th")
                elif sensor_type == 'soil_moisture':
                    if avg < optimal_stats['soil_moisture_min']:
                        flags.append("wl")
                    if avg > optimal_stats['soil_moisture_max']:
                        flags.append("wh")
            else:
                logger.warning(f"No data found for {sensor_type} sensor in the last 5 minutes")


        shock_query = """
            SELECT COUNT(*) as shock_count
            FROM reading
            JOIN sensor ON reading.sensor_id = sensor.sensor_id
            WHERE sensor.sensor_type = 'shock' AND reading.value = 1 AND sensor.plant_id = %s
            AND reading.timestamp >= NOW() - INTERVAL 5 MINUTE
        """
        shock_result = db.execute_query(shock_query, (plant_id,))
        logger.info(f"Shock query result: {shock_result}")
        shock_count = shock_result[0]['shock_count'] if shock_result else 0

        if shock_count > 0:
            flags.append("mv")
            # Reset shock values
            update_query = """
                UPDATE reading
                JOIN sensor ON reading.sensor_id = sensor.sensor_id
                SET reading.value = 0
                WHERE sensor.sensor_type = 'shock' AND sensor.plant_id = %s
                AND reading.timestamp >= NOW() - INTERVAL 5 MINUTE
            """
            db.execute_query(update_query, (plant_id,))

        if flags != []:

            # add flags to map
            returned_map = {"flag": flags}

            # Count occurrences of current flags in recent_flags
            flag_count = sum(1 for recent_flag, _ in recent_flags if set(recent_flag) == set(flags))

            if flag_count > 0:
                if flag_count == 1:
                    returned_map["message"] = "This has happened recently"
                elif flag_count == 2:
                    returned_map["message"] = "This is the second time this has happened this hour"
                elif flag_count >= 3:
                    returned_map["message"] = "This is the third time this has happened this hour"

            return returned_map
        else:
            logger.info("No flags found")
            return None
    except Exception as e:
        logger.error(f"Error in environ_flagger: {str(e)}")
        return None

def message_flagger(db, plant_id):
    logger.info("Checking for messages")
    try:
        query = """
            SELECT * FROM chat_history 
            WHERE processed = FALSE AND plant_id = %s 
            LIMIT 1
        """
        message = db.execute_query(query, (plant_id,))
        
        if message:
            logger.info(f"Message: {message[0]['content']}")
            update_query = """
                UPDATE chat_history 
                SET processed = TRUE 
                WHERE chat_id = %s AND plant_id = %s
            """
            db.execute_query(update_query, (message[0]['chat_id'], plant_id))
            return {"flag": "hi", "message": message[0]['content']}
        else:
            logger.info("No messages")
            return None
    except Exception as e:
        logger.error(f"Failed to query or update chat_history table: {e}")
        return None