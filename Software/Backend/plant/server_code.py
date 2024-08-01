import paho.mqtt.client as mqtt
import json
import logging
from database import Database
import socket
from mysql.connector import Error
import time
# Mysql connection
with open('./.secrets/credentials.json', 'r') as f:
    credentials = json.load(f)

# Database connection
database = Database(credentials)

# Start Logging for the MQTT Service
lg = logging.getLogger(__name__)

# Plant Information needs to be sent to the microcontroller
plant_information = {
    "plant_id": 1,
    "plant_name": "RoBERTa Thyme",
    "plant_species": "Thymus vulgaris"
}
# MQTT Class used for connection with the MQTT Broker and handling messages
class MQTTService:
    def __init__(self, host="mqtt", mqtt_port=1883, keepalive=60):
        self.host = host
        self.mqtt_port = mqtt_port
        self.keepalive = keepalive

        lg.info(f"Initializing MQTT Service with host: {host}, MQTT port: {mqtt_port}")
        # Create a new MQTT client instance
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    # Callback function for when the client receives a CONNACK response from the server
    def on_connect(self, client, userdata, flags, rc, properties=None):
        lg.info(f"Connected with result code {rc}")
        client.subscribe("sensors")
        client.subscribe("start")
        lg.info("Subscribed to sensors and start topics")

    # Callback function for when a PUBLISH message is received from the server
    def on_message(self, client, userdata, msg):
        lg.info(f"Received message on topic {msg.topic}: {msg.payload}")
        max_retries = 3
        retry_delay = 5  # seconds

        # Attempt to process the message multiple times in case of database connection issues
        for attempt in range(max_retries):
            try:
                database.ensure_connection()
                db = database.get_connection()
                cursor = db.cursor()

                if msg.topic == "start":
                    self.handle_start_message(client)
                elif msg.topic == "sensors":
                    self.handle_sensor_message(cursor, msg.payload)
                elif msg.topic == "shock":
                    self.handle_shock_message(cursor)
                else:
                    lg.error(f"Unknown topic sent information: {msg.topic}")

                db.commit()
                break  # If successful, break out of the retry loop
            except Error as e:
                lg.error(f"Database error on attempt {attempt + 1}: {str(e)}")
                if attempt < max_retries - 1:
                    lg.info(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    lg.error("Max retries reached. Unable to process message.")
            finally:
                if 'cursor' in locals():
                    cursor.close()

    def handle_start_message(self, client):
        lg.info("Received start message. Preparing to send init message.")
        credentials_json = json.dumps(plant_information)
        lg.info(f"Sending init message: {credentials_json}")
        result = client.publish("init", credentials_json)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            lg.info("Successfully published init message")
        else:
            lg.error(f"Failed to publish init message. Result code: {result.rc}")

    def handle_sensor_message(self, cursor, payload):
        sensor_data = json.loads(payload)
        light_status = sensor_data['light_status']
        lux = sensor_data['light_intensity']
        humidity = sensor_data['humidity']
        temperature = sensor_data['temperature']
        soil_moisture = sensor_data['soil_moisture']

        cursor.execute("INSERT INTO reading (sensor_id, value, comment) SELECT sensor_id, %s, %s FROM sensor WHERE sensor_type = 'light'", (lux, light_status))
        cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'humidity'", (humidity,))
        cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'temperature'", (temperature,))
        cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'soil_moisture'", (soil_moisture,))
        lg.info("Inserted sensor data into database")

    def handle_shock_message(self, cursor):
        lg.info("Shock detected")
        cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'shock'", (1,))

    def start(self):
        try:
            lg.info(f"Attempting to resolve hostname {self.host}")
            ip_address = socket.gethostbyname(self.host)
            lg.info(f"Resolved hostname {self.host} to IP address {ip_address}")
            
            lg.info("Connecting MQTT client....")
            self.client.connect(self.host, self.mqtt_port, self.keepalive)   
            self.client.loop_start()
            
            lg.info("MQTT client connected and loop started")
        except Exception as e:
            lg.error(f"Failed to connect to MQTT broker: {str(e)}")
            raise

    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()
        lg.info("MQTT connection closed")

    def publish(self, topic, payload):
        result = self.client.publish(topic, payload)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            lg.info(f"Published to {topic} with payload {payload}")
        else:
            lg.error(f"Failed to publish to {topic}. Result code: {result.rc}")