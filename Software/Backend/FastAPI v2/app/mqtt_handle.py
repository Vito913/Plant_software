import paho.mqtt.client as mqtt
from .settings import settings
from fastapi import FastAPI
app = FastAPI()

# MQTT settings
MQTT_BROKER = settings.MQTT_BROKER_URL # Replace with your MQTT broker address
MQTT_PORT = 1883  # Default MQTT port
MQTT_TOPIC = "your/topic"  # Replace with your topic

# The callback for when the client receives a CONNACK response from the server
def on_connect(client, userdata, flags, rc):
    print("Connected with result code " + str(rc))
    client.subscribe(MQTT_TOPIC)

# The callback for when a PUBLISH message is received from the server
def on_message(client, userdata, msg):
    print(f"Received message '{msg.payload.decode()}' on topic '{msg.topic}'")
    app.state.last_mqtt_message = msg.payload.decode()

# Setup MQTT client and callbacks
client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

# Connect to MQTT broker
client.connect(MQTT_BROKER, MQTT_PORT, 60)

# Start a background loop to process MQTT messages
client.loop_start()

# You can add functions here to interact with your FastAPI app, 
# or trigger actions based on MQTT messages
