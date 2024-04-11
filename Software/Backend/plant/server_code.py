import paho.mqtt.client as mqtt
import mysql.connector
import json


# Mysql connection
with open('credentials.json', 'r') as f:
    credentials = json.load(f)

db = mysql.connector.connect(
    host=credentials['host'],
    user=credentials['user'],
    password=credentials['password'],
    database=credentials['database']
)

cursor = db.cursor()
def on_connect(client, userdata, flags, rc):
    print("Connected with result code " + str(rc))
    client.subscribe("test")

def on_message(client, userdata, msg):
    print(msg.topic + " " + str(msg.payload))    
    sensor_data = json.loads(msg.payload)
    light_status = sensor_data['lightData'][0]
    lux = sensor_data['lightData'][1]
    humidity = sensor_data['humidity']
    temperature = sensor_data['temperature']
    soil_moisture = sensor_data['capacitive_moisture']

    cursor.execute("INSERT INTO reading (sensor_id, value, comment) SELECT sensor_id, %s, %s FROM sensor WHERE sensor_type = 'light'", (lux, light_status))
    cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'humidity'", (humidity,))
    cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'temperature'", (temperature,))
    cursor.execute("INSERT INTO reading (sensor_id, value) SELECT sensor_id, %s FROM sensor WHERE sensor_type = 'soil_moisture'", (soil_moisture,))
    
    
    db.commit()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
client.on_connect = on_connect
client.on_message = on_message

client.connect("localhost", 1884, 60)

client.loop_forever()
