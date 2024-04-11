import schedule
import time
import mysql.connector
import json


def job():
    with open('credentials.json', 'r') as f:
        credentials = json.load(f)
        
    with open('plant.json', 'r') as f:
        optimal_stats = json.load(f)
        
    db = mysql.connector.connect(
        host=credentials['host'],
        user=credentials['user'],
        password=credentials['password'],
        database=credentials['database']
    )
    cursor = db.cursor()
    sensor_types = ['light', 'humidity', 'temperature', 'soil_moisture']
    for sensor_type in sensor_types:
        cursor.execute(f"""
                       SELECT AVG(value)
                       FROM reading
                       WHERE sensor_id = '{sensor_type}' AND timestamp >= NOW() - INTERVAL 5 MINUTE
                       """)
        avg = cursor.fetchone()[0]
        if sensor_type == 'light':
            if avg < optimal_stats['lux_min']:
                print(f"Light is too low:")
            if avg > optimal_stats['lux_max']:
                print(f"Light is too high:")
        elif sensor_type == 'humidity':
            if avg < optimal_stats['humidity_min']:
                print(f"Humidity is too low:")
            if avg > optimal_stats['humidity_max']:
                print(f"Humidity is too high:")
        elif sensor_type == 'temperature':
            if avg < optimal_stats['temperature_min']:
                print(f"Temperature is too low:")
            if avg > optimal_stats['temperature_max']:
                print(f"Temperature is too high:")
        elif sensor_type == 'soil_moisture':
            if avg < optimal_stats['soil_moisture_min']:
                print(f"Soil moisture is too low:")
            if avg > optimal_stats['soil_moisture_max']:
                print(f"Soil moisture is too high:")
        db.close()
        

schedule.every(5).minutes.do(job) 

while True:
    schedule.run_pending()
    time.sleep(1)