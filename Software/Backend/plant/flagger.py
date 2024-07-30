import json
import logging

logger = logging.getLogger(__name__)

def environ_flagger(db,plant_id):
    logger.info("Checking for environmental flags")        
    with open('./json/plant.json', 'r') as f:
        optimal_stats = json.load(f)

    flag = []
    cursor = db.cursor()
    sensor_types = ['light', 'humidity', 'temperature', 'soil_moisture']
    for sensor_type in sensor_types:
        cursor.execute(f"""
                        SELECT AVG(value)
                        FROM reading
                        JOIN sensor ON reading.sensor_id = sensor.sensor_id
                        WHERE sensor.sensor_type = '{sensor_type}' AND sensor.plant_id ={plant_id} AND reading.timestamp >= NOW() - INTERVAL 2 MINUTE
                    """)
        avg = cursor.fetchone()[0]
        if avg != None:

            if sensor_type == 'light':
                # todo: replace sensor for lux
                continue
                # if avg < optimal_stats['lux_min']:
                #     flag = "ll"
                # if avg > optimal_stats['lux_max']:
                #     flag = "lh"
            elif sensor_type == 'humidity':
                if avg < optimal_stats['humidity_min']:
                    flag.append("hl")
                if avg > optimal_stats['humidity_max']:
                    flag.append("hh")
            elif sensor_type == 'temperature':
                if avg < optimal_stats['temperature_min']:
                    flag.append("tl")
                if avg > optimal_stats['temperature_max']:
                    flag.append("th")
            elif sensor_type == 'soil_moisture':
                if avg < optimal_stats['soil_moisture_min']:
                    flag.append("wl")
                if avg > optimal_stats['soil_moisture_max']:
                    flag.append("wh")      
            elif sensor_type == 'shock':
                # check if there is a shock at any point
                # if so return the shock flag
                cursor.execute(f"""
                       SELECT COUNT(*)
                       FROM reading
                       JOIN sensor ON reading.sensor_id = sensor.sensor_id
                       WHERE sensor.sensor_type = 'shock' AND reading.value = 1 AND sensor.plant_id = {plant_id}
                       """)
                shock = cursor.fetchone()[0]
                if shock > 0:
                    flag.append("mv")
                # set the shock values in the server
                    cursor.execute(f"""
                           UPDATE reading
                           JOIN sensor ON reading.sensor_id = sensor.sensor_id
                           SET reading.value = 0
                           WHERE sensor.sensor_type = 'shock' AND sensor.plant_id = {plant_id}
                           """)
        else:
            logger.info(f"No data in sensors")
            return None
            
    if flag != []:
        logger.info(f"Flagged: {flag}")
        return {"flag": flag}
    else:
        logger.info("No flags")
        return None
        
    
        
def message_flagger(db,plant_id):
    logger.info("Checking for messages")
    cursor = db.cursor()
    try:
        cursor.execute(f"SELECT * FROM chat_history WHERE processed = FALSE AND plant_id = {plant_id} LIMIT 1")
        message = cursor.fetchone()
    except Exception as e:
        print(f"Failed to query chat_history table: {e}")    
    # check if there is a message, and if so send it to the agent
    if message:
        logger.info(f"Message: {message[2]}")
        cursor.execute(f"UPDATE message SET processed = TRUE WHERE id = {message[0]} AND plant_id = {plant_id}")
        db.commit()
        return {"flag": "hi", "message": message[2]}
    else:
        logger.info("No messages")
        return None
    