import paho.mqtt.client as mqtt
import json
import logging
from database import Database
import socket

# Mysql connection
with open('./.secrets/credentials.json', 'r') as f:
    credentials = json.load(f)

database = Database(credentials)

lg = logging.getLogger(__name__)

plant_information = {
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
    lg.info(f"Received message on topic {msg.topic}: {msg.payload}")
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
        credentials_json = json.dumps(plant_information)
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
    def __init__(self, host="mqtt", mqtt_port=1883, websocket_port=9001, keepalive=60):
        self.host = host
        self.mqtt_port = mqtt_port
        self.websocket_port = websocket_port
        self.keepalive = keepalive

        lg.info(f"Initializing MQTT Service with host: {host}, MQTT port: {mqtt_port}, WebSocket port: {websocket_port}")

        self.mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.mqtt_client.on_connect = self.on_connect
        self.mqtt_client.on_message = on_message

        self.websocket_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
        self.websocket_client.on_connect = self.on_connect
        self.websocket_client.on_message = on_message

    def start(self):
        try:
            lg.info(f"attempting to resolve hostname {self.host}")
            ip_address = socket.gethostbyname(self.host)
            lg.info(f"Resolved hostname {self.host} to ip address {ip_address}")
            
            lg.info("Connecting MQTT client....")
            self.mqtt_client.connect(self.host, self.mqtt_port, self.keepalive)   
            self.mqtt_client.loop_start()
            
            lg.info("Connecting WebSocket client....")
            self.websocket_client.connect(self.host, self.websocket_port, self.keepalive)
            self.websocket_client.loop_start()
            lg.info("MQTT and Websocket loop started")
        except Exception as e:
            lg.error(f"Failed to connect to MQTT and WebSocket broker")
            lg.error(f"Error: {e}")
            raise
    
    def on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0:
            lg.info("Connected to MQTT broker")
        else:
            lg.error(f"Failed to connect to MQTT broker, return code: {rc}")
    
        
    def stop(self):
        self.mqtt_client.loop_stop()
        self.mqtt_client.disconnect()
        self.websocket_client.loop_stop()
        self.websocket_client.disconnect()
        lg.info("MQTT and WebSocket connection closed")

    def publish(self, topic, payload):
        self.mqtt_client.publish(topic, payload)
        self.websocket_client.publish(topic, payload)
        lg.info(f"Published to {topic} with payload {payload}")