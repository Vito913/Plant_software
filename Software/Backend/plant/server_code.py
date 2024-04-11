import paho.mqtt.client as mqtt
import mysql.connector
import json

# Mysql connection
db = mysql.connector.connect(
    host="localhost",
    user="Vito",
    password="Ayylmao69!",
    database="plant"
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
    print(light_status, " ", lux)
    query = "INSERT INTO sensorReadings (lightPercent, lightCondition, humidity, temperature, capacitiveMoisture) VALUES (%s, %s, %s, %s, %s)"
    cursor.execute(query, (lux,light_status,humidity,temperature,soil_moisture))
    db.commit()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
client.on_connect = on_connect
client.on_message = on_message

client.connect("localhost", 1884,60)

client.loop_forever()
