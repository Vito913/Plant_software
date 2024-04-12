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
            # todo: replace sensor for lux
            continue
            # if avg < optimal_stats['lux_min']:
            #     flag = "ll"
            # if avg > optimal_stats['lux_max']:
            #     flag = "lh"
        elif sensor_type == 'humidity':
            if avg < optimal_stats['humidity_min']:
                flag = "hl"
            if avg > optimal_stats['humidity_max']:
                flag = "hh"
        elif sensor_type == 'temperature':
            if avg < optimal_stats['temperature_min']:
                flag = "tl"
            if avg > optimal_stats['temperature_max']:
                flag = "th"
        elif sensor_type == 'soil_moisture':
            if avg < optimal_stats['soil_moisture_min']:
                flag = "wl"
            if avg > optimal_stats['soil_moisture_max']:
                flag = "wh"
        # send the flag to the ai.py script
        
        db.close()
        

schedule.every(5).minutes.do(job) 

while True:
    schedule.run_pending()
    time.sleep(1)