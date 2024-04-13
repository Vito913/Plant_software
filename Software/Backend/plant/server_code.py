import asyncio
import paho.mqtt.client as mqtt
import mysql.connector
import json
import logging


lg = logging.getLogger(__name__)

credentials = {
    "plant_id": "1",
    "plant_name": "RoBERTa Thyme",
    "plant_species": "Thymus vulgaris"
}

# Mysql connection
with open('plant/credentials.json', 'r') as f:
    credentials = json.load(f)

db = mysql.connector.connect(
    host=credentials['host'],
    user=credentials['user'],
    password=credentials['password'],
    database=credentials['database']
)

cursor = db.cursor()
def on_connect(client, userdata, flags, rc):
    lg.info("Connected with result code " + str(rc))
    client.subscribe("sensors")
    client.subscribe("start")
    lg.info("Subscribed to sensors and start topics")

def on_message(client, userdata, msg):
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
        cursor.execute("INSERT INTO reading (sensor_id, value, comment, plant_id) SELECT sensor_id, %s, %s, %s FROM sensor WHERE sensor_type = 'light' AND plant_id = %s", (lux, light_status, plant_id, plant_id))
        cursor.execute("INSERT INTO reading (sensor_id, value, plant_id) SELECT sensor_id, %s, %s FROM sensor WHERE sensor_type = 'humidity' AND plant_id = %s", (humidity, plant_id, plant_id))
        cursor.execute("INSERT INTO reading (sensor_id, value, plant_id) SELECT sensor_id, %s, %s FROM sensor WHERE sensor_type = 'temperature' AND plant_id = %s", (temperature, plant_id, plant_id))
        cursor.execute("INSERT INTO reading (sensor_id, value, plant_id) SELECT sensor_id, %s, %s FROM sensor WHERE sensor_type = 'soil_moisture' AND plant_id = %s", (soil_moisture, plant_id, plant_id))
        db.commit()
        lg.info("Inserted sensor data into database")
    elif msg.topic == "start":
        # If it gets anything at the start topic it sends the plant its credentials
        credentials_json = json.dumps(credentials)
        client.publish("init", credentials_json)
        lg.info("Sent plant credentials to start topic")
    else:
        # If it gets anything else it will log an error
        lg.error("Unknown topic sent information: " + msg.topic)
        
class MQTTService:
    def __init__(self, host="localhost", port=1884, keepalive =60):
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.cluent.on_connect = on_connect
        self.client.on_message = on_message
        self.client.connect(host, port, keepalive)
    
    async def start(self):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.client.loop_forever)
    
    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()