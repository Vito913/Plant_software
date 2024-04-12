import time
import mysql.connector
import json


def environ_flagger(shared_dict):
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
    flag = []
    cursor = db.cursor()
    sensor_types = ['light', 'humidity', 'temperature', 'soil_moisture']
    for sensor_type in sensor_types:
        cursor.execute(f"""
                       SELECT AVG(value)
                       FROM reading
                       WHERE sensor_id = '{sensor_type}' AND timestamp >= NOW() - INTERVAL 2 MINUTE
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
        # send the flag to the ai.py script
        shared_dict[sensor_type] = flag
        db.close()
        
def message_flagger(shared_dict):
    with open('credentials.json', 'r') as f:
        credentials = json.load(f)
        
    db = mysql.connector.connect(
        host=credentials['host'],
        user=credentials['user'],
        password=credentials['password'],
        database=credentials['database']
    )
    cursor = db.cursor()
    cursor.execute("SELECT * FROM message WHERE processed = FALSE")
    messages = cursor.fetchall()
    # check if there is a message, and if so send it to the agent
    # if there is multiple messages send them one by one
    for message in messages:
        shared_dict['flag'] = message
        # send ping to agent and wait for response

        cursor.execute(f"UPDATE message SET processed = TRUE WHERE id = {message[0]}")
        db.commit()