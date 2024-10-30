import json
import logging

from database import Database as db
from datetime import datetime
import helper as helper
from typing import Optional, Dict

logger = logging.getLogger(__name__)

with open('./json/plant.json', 'r') as f:
    optimal_stats = json.load(f)

def environ_flagger(db: db, plant_id: int, recent_flags: list, watered_time: datetime) -> dict:
    logger.info(f"Starting environ_flagger for plant_id: {plant_id}")
    is_night = helper.check_if_night()
    
    has_been_watered = False
    if watered_time:
        time_diff = datetime.now() - watered_time
        if time_diff.total_seconds() < 3600:
            has_been_watered = True
    
    flags = []
    # Add new light-related sensor types
    sensor_types = [
        'light', 'humidity', 'temperature', 'soil_moisture', 'shock',
        'light_red', 'light_green', 'light_blue', 'light_clear', 'color_temperature'
    ]
    
    try:
        for sensor_type in sensor_types:
            # Modify the SQL query to include standard deviation calculation
            query = """
                SELECT AVG(r.value) as avg_value, 
                       STDDEV(r.value) as std_dev,
                       MAX(r.timestamp) as last_reading,
                       MAX(r.comment) as latest_comment
                FROM reading r
                JOIN sensor s ON r.sensor_id = s.sensor_id
                WHERE s.sensor_type = %s AND s.plant_id = %s AND r.timestamp >= NOW() - INTERVAL 5 MINUTE
            """
            logger.debug(f"Executing query for {sensor_type}: {query}")
            result = db.execute_query(query, (sensor_type, plant_id))
            logger.debug(f"Query result for {sensor_type}: {result}")
            
            if result and result[0]['avg_value'] is not None:
                avg = result[0]['avg_value']
                std_dev = result[0]['std_dev']
                last_reading = result[0]['last_reading']
                comment = result[0]['latest_comment']
                logger.info(f"Sensor type: {sensor_type}, avg: {avg}, std_dev: {std_dev}, last reading: {last_reading}, comment: {comment}")
    
                match sensor_type:
                    case 'light':
                        if is_night:
                            if avg > 1:
                                flags.append("nlh")  # Night Light High
                        else:
                            if avg < 2:
                                flags.append("ll")   # Light Low
                            elif avg > optimal_stats.get('light_max', 100):
                                flags.append("lh")   # Light High
                            
                            # Check RGB balance
                            rgb_query = """
                                SELECT 
                                    MAX(CASE WHEN s.sensor_type = 'light_red' THEN r.value END) as red,
                                    MAX(CASE WHEN s.sensor_type = 'light_green' THEN r.value END) as green,
                                    MAX(CASE WHEN s.sensor_type = 'light_blue' THEN r.value END) as blue
                                FROM reading r
                                JOIN sensor s ON r.sensor_id = s.sensor_id
                                WHERE s.sensor_type IN ('light_red', 'light_green', 'light_blue')
                                AND s.plant_id = %s
                                AND r.timestamp >= NOW() - INTERVAL 3 MINUTE
                            """
                            rgb_result = db.execute_query(rgb_query, (plant_id,))
                            if rgb_result and rgb_result[0]['red'] is not None:
                                red = rgb_result[0]['red']
                                green = rgb_result[0]['green']
                                blue = rgb_result[0]['blue']
                                
                                # Check if the light is too red/blue (might indicate wrong light type)
                                if red > (green * 2) and red > (blue * 2):
                                    flags.append("rl")  # Red Light dominant
                                elif blue > (red * 2) and blue > (green * 2):
                                    flags.append("bl")  # Blue Light dominant
                    
                    case 'color_temperature':
                        # Check if color temperature is in optimal range
                        if avg < optimal_stats.get('color_temp_min', 2700):
                            flags.append("ctl")  # Color Temperature Low
                        elif avg > optimal_stats.get('color_temp_max', 6500):
                            flags.append("cth")  # Color Temperature High
                    
                    # Keep existing sensor type checks
                    case 'humidity':
                        if avg < optimal_stats['humidity_min']:
                            flags.append("hl")
                        if avg > optimal_stats['humidity_max']:
                            flags.append("hh")
                        if std_dev > 2.0 and avg < 40:
                            flags.append("dr")
                    
                    case 'temperature':
                        if avg < optimal_stats['min_temp']:
                            flags.append("tl")
                        if avg > optimal_stats['max_temp']:
                            flags.append("th")
                    
                    case 'soil_moisture':
                        if not has_been_watered:
                            if avg < optimal_stats['soil_moisture_min']:
                                flags.append("wl")
                            if avg > optimal_stats['soil_moisture_max']:
                                if any(flag == "hl" for flag, _ in recent_flags):
                                    flags.append("wat")
                                    
                    
                    case 'shock':
                        shock_query = """
                            SELECT COUNT(*) as shock_count
                            FROM reading r
                            JOIN sensor s ON r.sensor_id = s.sensor_id
                            WHERE s.sensor_type = 'shock' AND r.value = 1 AND s.plant_id = %s
                            AND r.timestamp >= NOW() - INTERVAL 5 MINUTE
                        """
                        shock_result = db.execute_query(shock_query, (plant_id,))
                        shock_count = shock_result[0]['shock_count'] if shock_result else 0
                        if shock_count > 0:
                            flags.append("mv")
                            update_query = """
                                UPDATE reading
                                JOIN sensor ON reading.sensor_id = sensor.sensor_id
                                SET reading.value = 0
                                WHERE sensor.sensor_type = 'shock' AND sensor.plant_id = %s
                                AND reading.timestamp >= NOW() - INTERVAL 5 MINUTE
                            """
                            db.execute_query(update_query, (plant_id,))

        # Rest of the function remains the same...
        if flags:
            returned_map = {"flag": flags}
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

def humidity_spike(db:db, plant_id: int, treshold: int) -> Optional[Dict]:
    """
    Detects sudden changes in humidity by comparing the latest reading to the 5-minute average.
    """
    logger.info(f"Checking for humidity spike for plant_id: {plant_id}")
    try:
        # Get the latest humidity reading using execute_query
        latest_query = """
            SELECT r.value as latest_value
            FROM reading r
            JOIN sensor s ON r.sensor_id = s.sensor_id
            WHERE s.sensor_type = 'humidity' 
            AND s.plant_id = %s
            ORDER BY r.timestamp DESC
            LIMIT 1
        """
        latest_result = db.execute_query(latest_query, (plant_id,))
        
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
                FROM reading
                WHERE sensor_id = s.sensor_id
            )
        """
        avg_result = db.execute_query(avg_query, (plant_id,))
        # Further processing of results...
        logger.debug(f"Latest reading: {latest_result}")
        logger.debug(f"Average reading: {avg_result}")
        
        if latest_result and avg_result:
            latest_value = latest_result[0]['latest_value'] if latest_result else None
            avg_value = avg_result[0]['avg_value'] if avg_result else None
            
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
        logger.error(f"Error executing query: {e}")
        return None
