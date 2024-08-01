import time
import paho.mqtt.client as mqtt
import json
import logging
from database import Database
import socket
import struct
from collections import deque
from mysql.connector import Error
# Mysql connection
with open('./.secrets/credentials.json', 'r') as f:
    credentials = json.load(f)


# Start Logging for the MQTT Service
lg = logging.getLogger(__name__)

# Plant Information needs to be sent to the microcontroller
plant_information = {
    "plant_id": 1,
    "plant_name": "RoBERTa Thyme",
    "plant_species": "Thymus vulgaris"
}

class CustomMQTTClient(mqtt.Client):
    def _handle_suback(self):
        lg.debug("Entering custom _handle_suback method")
        self._easy_log(mqtt.MQTT_LOG_DEBUG, "Received SUBACK")
        try:
            packet_length = len(self._in_packet['packet'])
            lg.debug(f"SUBACK packet length: {packet_length}")
            
            if packet_length < 2:
                lg.warning(f"SUBACK packet too short: {packet_length} bytes")
                return mqtt.MQTT_ERR_PROTOCOL
            
            pack_format = f"!H{packet_length - 2}s"
            lg.debug(f"Unpacking with format: {pack_format}")
            
            (mid, packet) = struct.unpack(pack_format, self._in_packet['packet'])
            lg.debug(f"Unpacked SUBACK - MID: {mid}, Packet: {packet}")
            
            pack_format = f"!{len(packet)}B"
            granted_qos = struct.unpack(pack_format, packet)
            
            lg.info(f"SUBACK received. MID: {mid}, Granted QoS: {granted_qos}")
            
            with self._callback_mutex:
                on_subscribe = self.on_subscribe

            if on_subscribe:
                with self._in_callback_mutex:
                    try:
                        on_subscribe(self, self._userdata, mid, granted_qos)
                    except Exception as err:
                        self._easy_log(mqtt.MQTT_LOG_ERROR, f'Caught exception in on_subscribe: {err}')
            
            return mqtt.MQTT_ERR_SUCCESS
        except struct.error as se:
            lg.error(f"Struct error in _handle_suback: {se}")
            lg.error(f"Packet: {self._in_packet['packet']}")
            return mqtt.MQTT_ERR_PROTOCOL
        except Exception as e:
            lg.error(f"Unexpected error in _handle_suback: {e}")
            return mqtt.MQTT_ERR_PROTOCOL

    def _handle_publish(self):
        lg.debug("Entering custom _handle_publish method")
        rc = 0
        
        try:
            header = self._in_packet['command']
            message = mqtt.MQTTMessage()
            message.dup = (header & 0x08) >> 3
            message.qos = (header & 0x06) >> 1
            message.retain = header & 0x01

            pack_format = "!H" + str(len(self._in_packet['packet']) - 2) + 's'
            lg.debug(f"Unpacking with format: {pack_format}")
            (slen, packet) = struct.unpack(pack_format, self._in_packet['packet'])
            lg.debug(f"Unpacked publish - slen: {slen}, packet length: {len(packet)}")

            pack_format = '!' + str(slen) + 's' + str(len(packet) - slen) + 's'
            lg.debug(f"Unpacking topic and payload with format: {pack_format}")
            (topic, packet) = struct.unpack(pack_format, packet)

            if isinstance(topic, bytes):
                message.topic = topic.decode('utf-8')
            else:
                message.topic = topic
            lg.debug(f"Decoded topic: {message.topic}")

            if len(packet) > 0:
                if message.qos > 0:
                    pack_format = "!H" + str(len(packet) - 2) + 's'
                    (message.mid, packet) = struct.unpack(pack_format, packet)
                message.payload = packet

            lg.info(f"Received PUBLISH (d{message.dup}, q{message.qos}, r{message.retain}, m{message.mid}, '{message.topic}', ...({len(message.payload)} bytes))")

            self._handle_on_message(message)
            if message.qos == 1:
                self._send_puback(message.mid)
            elif message.qos == 2:
                self._send_pubrec(message.mid)
            return rc
        except struct.error as se:
            lg.error(f"Struct error in _handle_publish: {se}")
            lg.error(f"Packet: {self._in_packet['packet']}")
            return mqtt.MQTT_ERR_PROTOCOL
        except Exception as e:
            lg.error(f"Unexpected error in _handle_publish: {e}")
            lg.error(f"Packet: {self._in_packet['packet']}")
            return mqtt.MQTT_ERR_PROTOCOL
class MQTTService:
    def __init__(self, host="mqtt", mqtt_port=1883, keepalive=60,client_class=CustomMQTTClient):
        self.host = host
        self.mqtt_port = mqtt_port
        self.keepalive = keepalive

        lg.info(f"Initializing MQTT Service with host: {host}, MQTT port: {mqtt_port}")
        self.client = client_class(mqtt.CallbackAPIVersion.VERSION2, protocol=mqtt.MQTTv311)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_subscribe = self.on_subscribe
        self.client.enable_logger(lg)
        self.database = Database.get_instance(credentials)
        self.processed_messages = deque(maxlen=100)

    def on_connect(self, client, userdata, flags, rc, properties=None):
        lg.info(f"Connected with result code {rc}")
        client.subscribe("sensors")
        client.subscribe("start")
        client.subscribe("shock")
        lg.info("Subscribed to sensors, start, and shock topics")

    def on_subscribe(self, client, userdata, mid, granted_qos, properties=None):
        lg.info(f"Subscribed successfully. MID: {mid}, Granted QoS: {granted_qos}")

    def on_message(self, client, userdata, msg):
        lg.info(f"Received message on topic {msg.topic}: {msg.payload}")
        try:
            if msg.topic == "start":
                self.handle_start_message(client)
            elif msg.topic == "sensors":
                self.handle_sensor_message(msg.payload)
            elif msg.topic == "shock":
                self.handle_shock_message()
            else:
                lg.warning(f"Received message on unknown topic: {msg.topic}")
        except json.JSONDecodeError as e:
            lg.error(f"JSON decode error: {str(e)}")
            lg.error(f"Payload: {msg.payload}")
        except Exception as e:
            lg.error(f"Error processing message: {str(e)}")
            lg.error(f"Topic: {msg.topic}, Payload: {msg.payload}")

    def handle_start_message(self, client):
        lg.info("Received start message. Preparing to send init message.")
        credentials_json = json.dumps(plant_information)
        lg.info(f"Sending init message: {credentials_json}")
        result = client.publish("init", credentials_json)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            lg.info("Successfully published init message")
        else:
            lg.error(f"Failed to publish init message. Result code: {result.rc}")

    def handle_sensor_message(self, payload):
        try:
            sensor_data = json.loads(payload)
            lg.info(f"Processing sensor data: {sensor_data}")

            message_id = f"{time()}_{hash(payload)}"
            if message_id in self.processed_messages:
                lg.info(f"Duplicate message detected. Skipping processing for message ID: {message_id}")
                return

            self.processed_messages.append(message_id)

            self.database.insert_data("reading", {
                "sensor_id": self.get_sensor_id("light"),
                "value": sensor_data["light_intensity"],
                "comment": sensor_data["light_status"]
            })
            self.database.insert_data('reading', {
                'sensor_id': self.get_sensor_id('humidity'),
                'value': sensor_data['humidity']
            })
            self.database.insert_data('reading', {
                'sensor_id': self.get_sensor_id('temperature'),
                'value': sensor_data['temperature']
            })
            self.database.insert_data('reading', {
                'sensor_id': self.get_sensor_id('soil_moisture'),
                'value': sensor_data['soil_moisture']
            })
            lg.info(f"Inserted sensor data into database for message ID: {message_id}")
        except Exception as e:
            lg.error(f"Error inserting sensor data: {str(e)}")
            lg.error(f"Payload: {payload}")
            
    def handle_shock_message(self):
        lg.info("Shock detected")
        try:
            self.database.insert_data('reading', {
                'sensor_id': self.get_sensor_id('shock'),
                'value': 1
            })
        except Exception as e:
            lg.error(f"Error inserting shock data: {str(e)}")
    
    def publish(self, topic, payload):
        result = self.client.publish(topic, payload)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            lg.info(f"Published to {topic} with payload {payload}")
        else:
            lg.error(f"Failed to publish to {topic}. Result code: {result.rc}")

    def get_sensor_id(self, sensor_type):
        try:
            result = self.database.execute_query(
                "SELECT sensor_id FROM sensor WHERE sensor_type = %s",
                (sensor_type,)
            )
            return result[0]['sensor_id'] if result else None
        except Exception as e:
            self.logger.error(f"Error getting sensor ID for {sensor_type}: {str(e)}")
            return None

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
            