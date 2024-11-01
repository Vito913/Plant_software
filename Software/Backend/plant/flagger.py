from enum import Enum
import json
import logging
from typing import Any, TypedDict
import math

from database import Database as db
from datetime import datetime
import helper as helper

logger = logging.getLogger(__name__)

# Load config
with open("./json/plant.json", "r") as f:
    OPTIMAL_STATS = json.load(f)

class Priority(str, Enum):
    IMMEDIATE = "immediate"
    NORMAL = "normal" 
    MONITORING = "monitoring"

class FlagResult(TypedDict, total=False):
    flag: list[str] | str | None
    priority: Priority | None
    message: list[str] | None

def check_immediate_conditions(db: db, plant_id: int) -> list[FlagResult] | None:
    """Check shock events and sudden changes requiring immediate attention"""
    flags = []
    if _check_shock_events(db, plant_id):
        flags.append({"flag": ["mv"], "priority": Priority.IMMEDIATE})
    if humidity_flags := _check_humidity_shock(db, plant_id):
        flags.extend(humidity_flags)
    if flags != []:
        return flags    
    

def check_environmental_status(
    db: db,
    plant_id: int, 
    recent_flags: list[tuple[list[str], datetime]],
    watered_time: datetime
) -> list[FlagResult] | None:
    """Monitor current environmental conditions"""
    flags = []
    readings = get_current_readings(db, plant_id)
    if readings:
        
        if temp_flags := _check_temperature(readings.get("temperature")):
            flags.append(temp_flags)
        if humidity_flags := _check_humidity(readings.get("humidity")):
            flags.append(humidity_flags)
        if soil_moisture_flags := _check_soil_moisture(readings, recent_flags, watered_time):
            flags.extend(soil_moisture_flags)
        if light_flags := _check_light_levels(readings.get("light"), helper.check_if_night()):
            flags.append(light_flags)
        if light_quality_flags := check_light_quality(db, plant_id):
            flags.extend(light_quality_flags)
        if compound_flags := check_compound_conditions(db, plant_id):
            flags.extend(compound_flags)
    if flags != []:
        return flags
    

def _check_temperature(temp: float | None) -> FlagResult | None:

    if temp is None:
        raise ValueError("Temperature reading is missing")
    if temp < OPTIMAL_STATS["min_temp"]:
        return {"flag": ["tl"]}
    elif temp > OPTIMAL_STATS["max_temp"]:
        return {"flag": ["th"]}

# Similar pattern for other check functions...
# Keep core logic but remove message/priority assignments
# Only return flag identifiers

def check_light_quality(db: db, plant_id: int) -> list[FlagResult] | None:
    flags = []
    readings = _get_light_quality_readings(db, plant_id)
    if readings:
        color_temp_flags = _check_color_temperature(readings)
        if color_temp_flags:
            flags.extend(color_temp_flags)
        rgb_balance_flags = _check_rgb_balance(readings)
        if rgb_balance_flags:
            flags.extend(rgb_balance_flags)
        if flags != []:
            return flags

def check_compound_conditions(db: db, plant_id: int) -> list[FlagResult] | None:
    flags = []
    readings = get_current_readings(db, plant_id)
    if not readings:
        return flags

    temp = readings.get("temperature")
    humidity = readings.get("humidity")
    if temp and humidity:
        if temp > 20 and humidity > 80:
            flags.append({"flag": ["fungal_risk"]})
        vpd = calculate_vpd(temp, humidity)
        if vpd < 0.8:
            flags.append({"flag": ["low_vpd"]})
        elif vpd > 1.5:
            flags.append({"flag": ["high_vpd"]})

    soil_moisture = readings.get("soil_moisture")
    if soil_moisture and humidity:
        if soil_moisture > 80 and humidity > 85:
            flags.append({"flag": ["overwatering_risk"]})
    return flags


def check_trends(
    db: db,
    plant_id: int,
    hours: int = 1
) -> list[FlagResult]:
    """Analyze sensor patterns over time"""
    flags = []
    
    # Get statistical data for sensors
    query = """
        SELECT 
            s.sensor_type,
            AVG(r.value) as avg_value,
            STDDEV(r.value) as std_dev
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s 
        AND r.timestamp >= NOW() - INTERVAL %s HOUR
        GROUP BY s.sensor_type
    """
    
    result = db.execute_query(query, (plant_id, hours))
    if not result:
        return flags

    for row in result:
        if row["sensor_type"] == "humidity" and row["std_dev"] > 2.0:
            flags.append({
                "flag": ["dr"],
                "priority": "monitoring",
            })
            
    return flags

# Helper functions
def get_latest_sensor_reading(db: db, plant_id: int, sensor_type: str, minutes: int = 5) -> float | None:
    query = """
        SELECT r.value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
        ORDER BY r.timestamp DESC
        LIMIT 1
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["value"] if result else None

def get_average_sensor_reading(db: db, plant_id: int, sensor_type: str, minutes: int = 5) -> float | None:
    query = """
        SELECT AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = %s AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL %s MINUTE
    """
    result = db.execute_query(query, (sensor_type, plant_id, minutes))
    return result[0]["avg_value"] if result else None

def get_current_readings(db: db, plant_id: int) -> dict[str, float]:
    query = """
        SELECT s.sensor_type, AVG(r.value) as avg_value
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL 5 MINUTE
        GROUP BY s.sensor_type
    """
    result = db.execute_query(query, (plant_id,))
    return {row["sensor_type"]: row["avg_value"] for row in result} if result else {}

def check_light_conditions(light_value: float, is_night: bool) -> FlagResult | None:
    if is_night:
        if light_value > 500:
            return {"flag": ["nlh"], "priority": Priority.NORMAL}
    else:
        if light_value < 5:
            return {"flag": ["ll"], "priority": Priority.NORMAL}
        elif light_value < 50:
            return {"flag": ["lml"], "priority": Priority.NORMAL}
        elif light_value < 200:
            return {"flag": ["lmh"], "priority": Priority.NORMAL}
        elif light_value > 500:
            return {"flag": ["hl"], "priority": Priority.NORMAL}




def calculate_vpd(temperature: float, relative_humidity: float) -> float:
    """Calculate Vapor Pressure Deficit (VPD) in kPa"""
    # SVP = 0.61078 * exp(17.27 * T / (T + 237.3))
    # VPD = SVP * (1 - RH/100)
    svp = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3))
    vpd = svp * (1 - relative_humidity / 100)
    return vpd

# Additional helper functions for flagger.py

def _check_shock_events(db: db, plant_id: int) -> bool:
    """Check for sudden movements or vibrations"""
    # Get shock count in last 5 minutes
    shock_query = """
        SELECT COUNT(*) as shock_count
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.sensor_type = 'shock' 
        AND r.value = 1 
        AND s.plant_id = %s
        AND r.timestamp >= NOW() - INTERVAL 1 MINUTE
    """
    shock_result = db.execute_query(shock_query, (plant_id,))
    shock_count = shock_result[0]["shock_count"] if shock_result else 0
    
    if shock_count > 0:
        # Reset shock values to 0
        update_query = """
            UPDATE reading
            JOIN sensor ON reading.sensor_id = sensor.sensor_id  
            SET reading.value = 0
            WHERE sensor.sensor_type = 'shock' 
            AND sensor.plant_id = %s
            AND reading.timestamp >= NOW() - INTERVAL 2 MINUTE
        """
        db.execute_query(update_query, (plant_id,))
        return True
    return False

def _check_humidity_shock(db: db, plant_id: int) -> FlagResult | None:
    """Check for sudden humidity changes"""
    current = get_latest_sensor_reading(db, plant_id, "humidity") 
    previous = get_average_sensor_reading(db, plant_id, "humidity", minutes=5)
    
    if current and previous:
        delta = abs(current - previous)
        if delta > 15:  # Significant change threshold
            flag_type = "hs" if current > previous else "hd"
            return{"flag": [flag_type], "priority": Priority.IMMEDIATE}


def _check_humidity(humidity: float | None) -> FlagResult | None:
    """Check humidity levels"""

    if humidity is None:
        raise ValueError("Humidity reading is missing")        
    if humidity < OPTIMAL_STATS["humidity_min"]:
        return{"flag": ["hl"], "priority": Priority.NORMAL}
    elif humidity > OPTIMAL_STATS["humidity_max"]:
        return{"flag": ["hh"], "priority": Priority.NORMAL}
    
def _check_soil_moisture(
    readings: dict[str, float],
    recent_flags: list[tuple[list[str], datetime]], 
    watered_time: datetime
) -> list[FlagResult] | None:
    """Check soil moisture conditions"""
    flags = []
    moisture = readings.get("soil_moisture")
    if not moisture:
        raise ValueError("Soil moisture reading is missing")
        
    has_been_watered = (datetime.now() - watered_time).seconds < 3600
    
    if moisture < OPTIMAL_STATS["soil_moisture_min"]:
        flags.append({"flag": ["wl"], "priority": Priority.NORMAL})
    elif moisture > OPTIMAL_STATS["soil_moisture_max"]:
        if has_been_watered:
            flags.append({"flag": ["wh"], "priority": Priority.NORMAL})
        else:
            if any(flag == "hl" for flag, _ in recent_flags):
                flags.append({"flag": ["wat"], "priority": Priority.NORMAL})
    if flags != []:
        return flags


def _check_light_levels(light: float | None, is_night: bool) ->FlagResult | None:
    """Check light level conditions"""

    if light is None:
        raise ValueError("Light reading is missing")
            
    if is_night:
        if light > 500:
            return {
                "flag": ["nlh"],
                "priority": Priority.NORMAL,
            }
    else:
        if light < 5:
            return{"flag": ["ll"], "priority": Priority.NORMAL}
        elif light < 50:
            return{"flag": ["lml"], "priority": Priority.NORMAL}
        elif light < 200:
           return({"flag": ["lmh"], "priority": Priority.NORMAL})
        elif light > 500:
            return{"flag": ["hl"], "priority": Priority.NORMAL}
            

def _get_light_quality_readings(db: db, plant_id: int) -> dict[str,Any] | None:
    """Get light quality sensor readings"""
    query = """
        SELECT r.value, r.metadata
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s 
        AND s.sensor_type IN ('light_lux', 'color_temperature', 'light_rgb')
        AND r.timestamp >= NOW() - INTERVAL 5 MINUTE
        ORDER BY r.timestamp DESC
        LIMIT 1
    """
    result = db.execute_query(query, (plant_id,))
    if not result:
        return None
    return result[0]

def _check_color_temperature(readings: dict) -> FlagResult | None:
    """Analyze color temperature of light"""

    try:
        metadata = json.loads(readings.get("metadata", "{}"))
        color_temp = metadata.get("color_temperature")
        if color_temp:
            if color_temp < 2700:
                return{
                    "flag": ["ct_low"],
                }
            elif color_temp > 6500:
                return{
                    "flag": ["ct_high"],
                }
    except (json.JSONDecodeError, AttributeError) as e:
        logger.error(f"Error processing color temperature: {e}")


def _check_rgb_balance(readings: dict) -> list[FlagResult] | None:
    """Analyze RGB light balance"""
    flags = []
    try:
        metadata = json.loads(readings.get("metadata", "{}"))
        rgb_data = metadata.get("light_rgb", {})
        if rgb_data:
            red = rgb_data.get("red", 0)
            green = rgb_data.get("green", 0)
            blue = rgb_data.get("blue", 0)
            clear = rgb_data.get("clear", 0)
            
            total = red + green + blue
            if total > 0:
                red_ratio = red / total
                blue_ratio = blue / total
                green_ratio = green / total
                
                if red_ratio > 0.6:
                    flags.append({
                        "flag": ["red_heavy"],
                        "priority": Priority.NORMAL,
                        "message": ["Light source is too red-heavy"]
                    })
                elif blue_ratio > 0.5:
                    flags.append({
                        "flag": ["blue_heavy"],
                        "priority": Priority.NORMAL,
                        "message": ["Light source is too blue-heavy"]
                    })
                elif green_ratio > 0.6:
                    flags.append({
                        "flag": ["green_heavy"],
                        "priority": Priority.NORMAL,
                        "message": ["Unusual green light dominance"]
                    })
                    
            if clear > 0:
                rgb_clear_ratio = (red + green + blue) / clear
                if rgb_clear_ratio < 0.3:
                    flags.append({
                        "flag": ["poor_light_qual"],
                        "priority": Priority.NORMAL,
                        "message": ["Poor light quality detected"]
                    })
                    
    except (json.JSONDecodeError, AttributeError) as e:
        logger.error(f"Error processing RGB balance: {e}")
        return None
        
    return flags if flags else None
