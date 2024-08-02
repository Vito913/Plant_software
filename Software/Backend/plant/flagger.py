import json
import logging


logger = logging.getLogger(__name__)

with open('./json/plant.json', 'r') as f:
    optimal_stats = json.load(f)

def environ_flagger(db, plant_id):
    logger.info(f"Starting environ_flagger for plant_id: {plant_id}")

    flag = []
    sensor_types = ['light', 'humidity', 'temperature', 'soil_moisture', 'shock']

    try:
        # Diagnostic: Check for any data in the reading table
        any_data_query = """
        SELECT COUNT(*) as count FROM reading
        """
        any_data_result = db.execute_query(any_data_query)
        logger.info(f"Total rows in reading table: {any_data_result[0]['count']}")

        # Diagnostic: Check for recent data (last 10 minutes)
        recent_data_query = """
            SELECT sensor.sensor_type, reading.value, reading.timestamp
            FROM reading
            JOIN sensor ON reading.sensor_id = sensor.sensor_id
            WHERE sensor.plant_id = %s AND reading.timestamp >= NOW() - INTERVAL 10 MINUTE
            ORDER BY reading.timestamp DESC
            LIMIT 10
        """
        recent_data_result = db.execute_query(recent_data_query, (plant_id,))
        logger.info(f"Recent data check result (last 10 minutes): {recent_data_result}")

        # Diagnostic: Check sensor table
        sensor_query = """
        SELECT * FROM sensor WHERE plant_id = %s
        """
        sensor_result = db.execute_query(sensor_query, (plant_id,))
        logger.info(f"Sensors for plant_id {plant_id}: {sensor_result}")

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
                    # TODO: replace sensor for lux
                    continue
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
                logger.warning(f"No data found for {sensor_type} sensor in the last 5 minutes")

        # Diagnostic: Check for any shock events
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
            flag.append("mv")
            # Reset shock values
            update_query = """
                UPDATE reading
                JOIN sensor ON reading.sensor_id = sensor.sensor_id
                SET reading.value = 0
                WHERE sensor.sensor_type = 'shock' AND sensor.plant_id = %s
                AND reading.timestamp >= NOW() - INTERVAL 5 MINUTE
            """
            db.execute_query(update_query, (plant_id,))

        if not flag:
            logger.info("No flags")
        else:
            logger.info(f"Flags: {flag}")

        return {"flag": flag} if flag else None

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