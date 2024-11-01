from enum import Enum
import json
import logging
from typing import  TypedDict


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
    message: list[str] | str | None

def check_immediate_conditions(db: db, plant_id: int) -> list[FlagResult]:
    """Check shock events and sudden changes requiring immediate attention"""
    
    flags = []
    current_readings = helper.get_current_readings(db, plant_id)
    if current_readings and (moisture := current_readings.get("soil_moisture")):
        previous_moisture = helper.get_average_sensor_reading(db, plant_id, "soil_moisture", minutes=5)
        if previous_moisture and (moisture - previous_moisture) > 15:
            flags.append({"flag":["wat"]})
    if helper.check_shock_events(db, plant_id):
        flags.append({"flag": ["mv"], "priority": Priority.IMMEDIATE})
    if humidity_flags := helper.check_humidity_shock(db, plant_id):
        flags.extend(humidity_flags)
    if draft := helper.check_draft(db, plant_id):
        flags.append(draft)
    return flags
    

def check_environmental_status(
    db: db,
    plant_id: int, 
    recent_flags: list[tuple[list[str], datetime]],
    watered_time: datetime
) -> list[FlagResult]:
    """Monitor current environmental conditions"""
    flags = []
    readings = helper.get_current_readings(db, plant_id)
    
    if readings:
        if temp_flags := helper.check_temperature(readings.get("temperature"), OPTIMAL_STATS):
            flags.append(temp_flags)
            
        if humidity_flags := helper.check_humidity(readings.get("humidity"), OPTIMAL_STATS):
            flags.append(humidity_flags)
            
        if soil_moisture_flags := helper.check_soil_moisture(readings, recent_flags, watered_time, OPTIMAL_STATS):
            flags.extend(soil_moisture_flags)
            
        if light_flags := helper.check_light_levels(readings.get("light"), helper.check_if_night()):
            flags.append(light_flags)
            
        if light_quality_flags := helper.check_light_quality(db, plant_id):
            flags.extend(light_quality_flags)
            
        if compound_flags := helper.check_compound_conditions(db, plant_id):
            flags.extend(compound_flags)
            
    return flags
    

def check_trends(db: db, plant_id: int, hours: int = 1) -> list[FlagResult]:
    """Analyze sensor patterns over time"""
    flags = []
    
    # Get statistical data for sensors
    query = """
        SELECT 
            s.sensor_type,
            AVG(r.value) as avg_value,
            STDDEV(r.value) as std_dev,
            MIN(r.value) as min_value,
            MAX(r.value) as max_value,
            COUNT(*) as reading_count
        FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE s.plant_id = %s 
        AND r.timestamp >= NOW() - INTERVAL %s HOUR
        GROUP BY s.sensor_type
    """
    
    result = db.execute_query(query, (plant_id, hours))

    if result:
        for row in result:
            sensor_type = row["sensor_type"]
            std_dev = row["std_dev"] if row["std_dev"] else 0
            avg_value = row["avg_value"] if row["avg_value"] else 0
            
            # Check humidity fluctuations (draft detection)
            if sensor_type == "humidity" and std_dev > 2.0:
                flags.append({
                    "flag": ["dr"],
                    "priority": Priority.MONITORING,
                    "message": ["Detected consistent draft patterns"]
                })
            
            # Check temperature stability
            if sensor_type == "temperature" and std_dev > 1.5:
                flags.append({
                    "flag": ["temp_unstable"],
                })
            
            # Check light pattern consistency
            if sensor_type == "light" and not helper.check_if_night():
                if std_dev > (avg_value * 0.3):  # 30% variation
                    flags.append({
                        "flag": ["light_unstable"],
                    })
            
            # Check soil moisture trends
            if sensor_type == "soil_moisture":
                if std_dev < 0.5 and row["reading_count"] > 10:
                    flags.append({
                        "flag": ["moisture_stagnant"],
                })
                    
        # Check compound trends
        temp_row = next((r for r in result if r["sensor_type"] == "temperature"), None)
        humidity_row = next((r for r in result if r["sensor_type"] == "humidity"), None)
        
        if temp_row and humidity_row:
            avg_temp = temp_row["avg_value"]
            avg_humidity = humidity_row["avg_value"]
            
            vpd = helper.calculate_vpd(avg_temp, avg_humidity)
            if vpd < 0.5:
                flags.append({
                    "flag": ["vpd_low"],
                })
            elif vpd > 2.0:
                flags.append({
                    "flag": ["vpd_high"],
                })

    return flags
