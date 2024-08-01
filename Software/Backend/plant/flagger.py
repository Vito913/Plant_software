import json
import logging

logger = logging.getLogger(__name__)

def environ_flagger(db,plant_id):
    logger.info("Checking for environmental flags")        
    with open('./json/plant.json', 'r') as f:
        optimal_stats = json.load(f)

    flag = []
    sensor_types = ['light', 'humidity', 'temperature', 'soil_moisture', 'shock']
    for sensor_type in sensor_types:
        if sensor_type != 'shock':
            query = f"""
                SELECT AVG(value)
                FROM reading
                JOIN sensor ON reading.sensor_id = sensor.sensor_id
                WHERE sensor.sensor_type = %s AND sensor.plant_id = %s AND reading.timestamp >= NOW() - INTERVAL 2 MINUTE
            """
        result = db.execute_query(query, (sensor_type, plant_id))
        avg = result[0]["AVG(value)"] if result else None
    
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
        else:
            # check if there is a shock at any point
            # if so return the shock flag

            shock_query = """
                SELECT COUNT(*)
                FROM reading
                JOIN sensor ON reading.sensor_id = sensor.sensor_id
                WHERE sensor.sensor_type = 'shock' AND reading.value = 1 AND sensor.plant_id = %s
            """
            shock_result = db.execute_query(shock_query, (plant_id,))
            shock = shock_result[0]['COUNT(*)'] if shock_result else 0

            if shock > 0:
                flag.append("mv")
                # Reset shock values
                update_query = """
                    UPDATE reading
                    JOIN sensor ON reading.sensor_id = sensor.sensor_id
                    SET reading.value = 0
                    WHERE sensor.sensor_type = 'shock' AND sensor.plant_id = %s
                """
                db.execute_query(update_query, (plant_id,))

    if not flag:
        logger.info("No flags")
        return None
    
    logger.info(f"Flags: {flag}")
    return {"flag": flag}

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