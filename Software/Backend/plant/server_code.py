import paho.mqtt.client as mqtt
import json
import logging
from database import Database


# Mysql connection
with open('./credentials.json', 'r') as f:
    credentials = json.load(f)


database = Database(credentials)


lg = logging.getLogger(__name__)

credentials = {
    "plant_id": 1,
    "plant_name": "RoBERTa Thyme",
    "plant_species": "Thymus vulgaris"
}

def on_connect(client, userdata, flags, rc, properties=None):
    lg.info("Connected with result code " + str(rc))
    client.subscribe("sensors")
    client.subscribe("start")
    lg.info("Subscribed to sensors and start topics")

def on_message(client, userdata, msg):
    db = database.get_connection()
    cursor = db.cursor()
    lg.info(msg.topic + " " + str(msg.payload))
    if msg.topic == "sensors":    
        # If it gets the information from the sensors, it will insert data into database
        sensor_data = json.loads(msg.payload)
        light_status = sensor_data['lightData'][0]
        lux = sensor_data['lightData'][1]
        humidity = sensor_data['humidity']
        temperature = sensor_data['temperature']
        soil_moisture = sensor_data['capacitive_moisture']
        plant_id = sensor_data['plant_id']

        cursor.execute("INSERT INTO reading (sensor_id, value, comment) SELECT sensor_id, %s, %s FROM sensor WHERE sensor_type = 'light'", (lux, light_status))
        cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'humidity'", (humidity,))
        cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'temperature'", (temperature,))
        cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'soil_moisture'", (soil_moisture,))
        db.commit()
        lg.info("Inserted sensor data into database")
        database.close()
    elif msg.topic == "start":
        # If it gets anything at the start topic it sends the plant its credentials
        credentials_json = json.dumps(credentials)
        client.publish("init", credentials_json)
        lg.info("Sent plant credentials to start topic")
        database.close()
    elif msg.topic == "shock":
        lg.info("Shock detected")
        cursor.execute("INSERT INTO reading (sensor_id, value, plant_id) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'shock'", (1, plant_id))
        database.close()
    else:
        database.close()
        # If it gets anything else it will log an error
        lg.error("Unknown topic sent information: " + msg.topic)
        
class MQTTService:
    def __init__(self, host="mosquitto", port=1883, keepAlive =60):
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = on_connect
        self.client.on_message = on_message
        self.client.connect(host, port, keepAlive)
    
    def start(self):
        self.client.loop_start()
        
    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()