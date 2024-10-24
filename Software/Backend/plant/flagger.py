import json
import logging

from database import Database as db
from datetime import datetime
import helper as help
from typing import Optional, Dict

logger = logging.getLogger(__name__)

with open('./json/plant.json', 'r') as f:
    optimal_stats = json.load(f)

def environ_flagger(db:db, plant_id: int, recent_flags:list, watered_time:datetime) -> dict:
    logger.info(f"Starting environ_flagger for plant_id: {plant_id}")
    is_night = help.check_if_night()
    
    has_been_watered = False
    if watered_time:
        time_diff = datetime.now() - watered_time
        if time_diff.total_seconds() < 3600:
            has_been_watered = True
    
    flags = []
    sensor_types = ['light', 'humidity', 'temperature', 'soil_moisture', 'shock']
    try:
        for sensor_type in sensor_types:
            # Modify the SQL query to include standard deviation calculation
            query = """
                SELECT AVG(reading.value) as avg_value, 
                       STDDEV(reading.value) as std_dev, 
                       MAX(reading.timestamp) as last_reading
                FROM sensor_readings reading
                JOIN sensors sensor ON reading.sensor_id = sensor.id
                WHERE sensor.sensor_type = %s AND sensor.plant_id = %s AND reading.timestamp >= NOW() - INTERVAL 5 MINUTE
            """
            logger.debug(f"Executing query for {sensor_type}: {query}")
            result = db.execute_query(query, (sensor_type, plant_id))
            logger.debug(f"Query result for {sensor_type}: {result}")

            if result and result[0]['avg_value'] is not None:
                avg = result[0]['avg_value']
                std_dev = result[0]['std_dev']
                last_reading = result[0]['last_reading']
                logger.info(f"Sensor type: {sensor_type}, avg: {avg}, std_dev: {std_dev}, last reading: {last_reading}")
    
                match sensor_type:
                    # check the reading for the light sensor
                    case 'light':
                        # if its night time return no worries flag
                        if is_night:
                            if avg < 1:
                                flags.append("nll")
                            else:
                                flags.append("nlh")
                        else:
                            if avg < 2:
                                flags.append("ll")
                            else:
                                flags.append("lh")

                    case 'humidity':
                        if avg < optimal_stats['humidity_min']:
                            flags.append("hl")
                        if avg > optimal_stats['humidity_max']:
                            flags.append("hh")
                        # Detect draft conditions
                        if std_dev > 2.0 and result[0]['humidity'] < 40:
                            flags.append("dr")  # Draft detected

                    case 'temperature':
                        if avg < optimal_stats['min_temp']:
                            flags.append("tl")
                        if avg > optimal_stats['max_temp']:
                            flags.append("th")

                    case 'soil_moisture':
                        if has_been_watered:
                            continue
                        else:
                            if avg < optimal_stats['soil_moisture_min']:
                                flags.append("wl")
                            if avg > optimal_stats['soil_moisture_max']:
                                if any(flag == "hl" for flag, _ in recent_flags):
                                    flags.append("wat")
                                else:
                                    flags.append("wh")
                                
            else:
                logger.debug(f"No data found for {sensor_type} sensor in the last 5 minutes")


        shock_query = """
            SELECT COUNT(*) as shock_count
            FROM reading
            JOIN sensor ON reading.sensor_id = sensor.sensor_id
            WHERE sensor.sensor_type = 'shock' AND reading.value = 1 AND sensor.plant_id = %s
            AND reading.timestamp >= NOW() - INTERVAL 5 MINUTE
        """
        
        shock_result = db.execute_query(shock_query, (plant_id,))
        logger.debug(f"Shock query result: {shock_result}")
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

def humidity_spike(db, plant_id: int, treshold: int) -> Optional[Dict]:
    """
    Detects sudden changes in humidity by comparing the latest reading to the 5-minute average.
    
    Args:
        db: Database instance
        plant_id: ID of the plant being monitored
        
    Returns:
        Dict with flag indicating humidity change, or None if no significant change
    """
    logger.info(f"Checking for humidity spike for plant_id: {plant_id}")
    try:
        # Get the latest humidity reading
        latest_query = """
            SELECT r.value as latest_value
            FROM reading r
            JOIN sensor s ON r.sensor_id = s.sensor_id
            WHERE s.sensor_type = 'humidity' 
            AND s.plant_id = %s
            ORDER BY r.timestamp DESC
            LIMIT 1
        """
        
        # Get the 5-minute average excluding the latest reading
        avg_query = """
            SELECT AVG(r.value) as avg_value
            FROM reading r
            JOIN sensor s ON r.sensor_id = s.sensor_id
            WHERE s.sensor_type = 'humidity' 
            AND s.plant_id = %s
            AND r.timestamp >= NOW() - INTERVAL 5 MINUTE
            AND r.timestamp < (
                SELECT MAX(timestamp) 
                FROM reading r2 
                JOIN sensor s2 ON r2.sensor_id = s2.sensor_id 
                WHERE s2.sensor_type = 'humidity' AND s2.plant_id = %s
            )
        """
        
        with db.cursor() as cursor:
            cursor.execute(latest_query, (plant_id,))
            latest_result = cursor.fetchone()
            
            cursor.execute(avg_query, (plant_id, plant_id))
            avg_result = cursor.fetchone()
        
        logger.debug(f"Latest reading: {latest_result}")
        logger.debug(f"Average reading: {avg_result}")
        
        if latest_result and avg_result:
            latest_value = latest_result['latest_value']
            avg_value = avg_result['avg_value']
            
            if latest_value is not None and avg_value is not None:
                # Calculate the percentage difference
                difference_percent = ((latest_value - avg_value) / avg_value) * 100 if avg_value != 0 else 0
                
                logger.info(f"Latest humidity: {latest_value}, Average: {avg_value}, Difference: {difference_percent}%")
                
                # Check for significant changes (>10% difference)
                if abs(difference_percent) > treshold:
                    if difference_percent > 0:
                        return {"flag": ["hs"]}  # humidity spike
                    else:
                        return {"flag": ["hd"]}  # humidity drop
            else:
                logger.debug("No valid data found for humidity sensor in the last 5 minutes")
                return None
        else:
            logger.debug("No data found for humidity sensor in the last 5 minutes")
            return None
            
    except Exception as e:
        logger.error(f"Error in humidity_spike: {str(e)}")
        return None
