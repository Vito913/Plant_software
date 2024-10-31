import json
import logging
import socket
import time
from collections import deque
from threading import Lock
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion
from database import Database

# Start Logging for the MQTT Service
lg = logging.getLogger(__name__)

# Plant Information needs to be sent to the microcontroller
plant_information = {
    "plant_id": 1,
    "plant_name": "RoBERTa Thyme",
    "plant_species": "Thymus vulgaris",
}


class MQTTService:
    def __init__(
        self,
        database: Database,
        host: str = "mqtt",
        mqtt_port: int = 1883,
        keepalive: int = 60,
        client_class=mqtt.Client(
            protocol=mqtt.MQTTv311,
            callback_api_version=CallbackAPIVersion(2),
        ),
    ) -> None:
        self.host = host
        self.mqtt_port = mqtt_port
        self.keepalive = keepalive
        self.database = database
        self.client = client_class
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_disconnect = self.on_disconnect
        self.client.enable_logger(lg)
        self.processed_messages = deque(maxlen=20)
        self.connected = False
        self.lock = Lock()

    def on_connect(self, client, userdata, flags, rc, properties=None) -> None:
        if rc == 0:
            lg.info("Connected to MQTT broker")
            self.connected = True
            client.subscribe([("sensors", 1), ("start", 1), ("shock", 1)])
            lg.info("Subscribed to sensors, start, and shock topics")
        else:
            lg.error(f"Failed to connect to MQTT broker with result code {rc}")

    def on_disconnect(self, client, userdata, rc) -> None:
        lg.warning(f"Disconnected from MQTT broker with result code {rc}")
        self.connected = False

    def on_message(self, client, userdata, msg) -> None:
        lg.debug(f"Received message on topic {msg.topic}: {msg.payload}")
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

    def handle_start_message(self, client)-> None:
        lg.info("Received start message. Preparing to send init message.")
        credentials_json = json.dumps(plant_information)
        lg.info(f"Sending init message: {credentials_json}")
        result = client.publish("init", credentials_json, qos=1)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            lg.info("Successfully published init message")
        else:
            lg.error(f"Failed to publish init message. Result code: {result.rc}")

    def handle_sensor_message(self, payload) -> dict[str, Any] | None:
        try:
            sensor_data = json.loads(payload)
            lg.info(f"Processing sensor data: {sensor_data}")

            message_id = f"{time.time()}_{hash(payload)}"
            with self.lock:
                if message_id in self.processed_messages:
                    lg.info(
                        f"Duplicate message detected. Skipping processing for message ID: {message_id}"
                    )
                    return
                self.processed_messages.append(message_id)

            # Handle light sensor data
            try:
                light_sensor_id = self.get_sensor_id(
                    sensor_type="light",
                    plant_id=plant_information["plant_id"],
                )
                if light_sensor_id is not None:
                    self.database.insert_data(
                        table="reading",
                        data={
                            "sensor_id": light_sensor_id,
                            "value": sensor_data["light_lux"],
                            "comment": sensor_data.get("light_status", ""),
                        },
                    )

                # Handle RGB values
                rgb_data = sensor_data.get("light_rgb", {})
                for color in ["red", "green", "blue", "clear"]:
                    rgb_sensor_id = self.get_sensor_id(
                        sensor_type=f"light_{color}",
                        plant_id=plant_information["plant_id"],
                    )
                    if rgb_sensor_id is not None:
                        self.database.insert_data(
                            table="reading",
                            data={
                                "sensor_id": rgb_sensor_id,
                                "value": rgb_data.get(color, 0),
                            },
                        )

                # Handle color temperature
                color_temp_sensor_id = self.get_sensor_id(
                    sensor_type="color_temperature",
                    plant_id=plant_information["plant_id"],
                )
                if color_temp_sensor_id is not None:
                    self.database.insert_data(
                        table="reading",
                        data={
                            "sensor_id": color_temp_sensor_id,
                            "value": sensor_data.get("color_temperature", 0),
                            "comment": sensor_data.get("dominant_color", ""),
                        },
                    )
            except Exception as e:
                lg.error(f"Error processing light sensor data: {str(e)}")

            # Handle other sensors
            for sensor_type in ["humidity", "temperature", "soil_moisture"]:
                try:
                    sensor_id = self.get_sensor_id(
                        sensor_type=sensor_type,
                        plant_id=plant_information["plant_id"],
                    )
                    if sensor_id is None:
                        lg.error(
                            f"Failed to get sensor_id for {sensor_type}. Skipping data insertion."
                        )
                        continue

                    value = sensor_data[sensor_type]
                    insert_result = self.database.insert_data(
                        table="reading",
                        data={
                            "sensor_id": sensor_id,
                            "value": value,
                        },
                    )
                    lg.debug(
                        f"Inserted {sensor_type} data: sensor_id={sensor_id}, value={value}, result={insert_result}"
                    )
                except Exception as e:
                    lg.error(f"Error inserting {sensor_type} data: {str(e)}")

            lg.debug(f"Completed processing sensor data for message ID: {message_id}")
        except Exception as e:
            lg.error(f"Error handling sensor message: {str(e)}")
            lg.error(f"Payload: {payload}")

    def handle_shock_message(self) -> None:
        lg.info("Shock detected")
        if self.database:
            try:
                self.database.insert_data(
                    table="reading",
                    data={
                        "sensor_id": self.get_sensor_id(
                            sensor_type="shock",
                            plant_id=plant_information["plant_id"],
                        ),
                        "value": 1,
                    },
                )
            except Exception as e:
                lg.error(f"Error inserting shock data: {str(e)}")
        else:
            lg.warning("Database not available. Skipping shock data insertion.")

    def get_sensor_id(self, sensor_type, plant_id) -> int | None:
        try:
            result = self.database.execute_query(
                query="SELECT sensor_id FROM sensor WHERE sensor_type = %s AND plant_id = %s",
                params=(sensor_type, plant_id),
            )
            if result and len(result) > 0:
                return result[0]["sensor_id"]
            else:
                lg.warning(
                    f"No sensor found for type {sensor_type} and plant_id {plant_id}"
                )
                return None
        except Exception as e:
            lg.error(
                f"Error getting sensor ID for {sensor_type} and plant_id {plant_id}: {str(e)}"
            )
            return None

    def start(self) -> None:
        try:
            lg.info(f"Attempting to resolve hostname {self.host}")
            ip_address = socket.gethostbyname(self.host)
            lg.info(f"Resolved hostname {self.host} to IP address {ip_address}")

            lg.info("Connecting MQTT client...")
            self.client.connect(self.host, self.mqtt_port, self.keepalive)
            self.client.loop_start()

            # Wait for connection to be established
            timeout = 10
            start_time = time.time()
            while not self.connected and time.time() - start_time < timeout:
                time.sleep(0.1)

            if not self.connected:
                raise Exception(
                    "Failed to connect to MQTT broker within timeout period"
                )

            lg.info("MQTT client connected and loop started")
        except Exception as e:
            lg.error(f"Failed to connect to MQTT broker: {str(e)}")
            raise

    def stop(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()
        lg.info("MQTT connection closed")

    def is_connected(self) -> bool:
        return self.connected
