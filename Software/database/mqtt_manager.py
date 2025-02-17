import json
import logging
import socket
import time
from collections import deque
from threading import Lock

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion
from helpers.logging_config import get_component_logger  # Direct import

from errors import MQTTError
from used_types import SensorConfig
from .database_instance import Database
from .database_getters import get_sensor_id


class MQTTService:
    """
    A service class to manage MQTT connections and handle messages.
    Attributes:
        host (str): The MQTT broker host.
        mqtt_port (int): The MQTT broker port.
        keepalive (int): The keepalive interval for the MQTT connection.
        database (Database): The database instance to store sensor data.
        client (mqtt.Client): The MQTT client instance.
        processed_messages (deque): A deque to store processed message IDs.
        connected (bool): A flag indicating if the client is connected to the broker.
        lock (Lock): A threading lock to manage concurrent access.
    """

    def __init__(
        self,
        database: Database,
        plant_id: int,
        host: str = "mqtt",
        mqtt_port: int = 1883,
        keepalive: int = 60,
        client_class: mqtt.Client = mqtt.Client(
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
        self.logger = get_component_logger("database", "mqtt", level=logging.INFO)
        self.client.enable_logger(self.logger)
        self.processed_messages: deque[str] = deque(maxlen=20)
        self.connected = False
        self.lock = Lock()
        self.plant_id = plant_id

    def on_connect(self, client: mqtt.Client, _userdata, _flags, rc, _properties) -> None:
        """handle connection to the MQTT broker"""
        if rc == 0:
            self.logger.info("Connected to MQTT broker")
            self.connected = True
            client.subscribe([("sensors", 1), ("start", 1), ("shock", 1)])
            self.logger.info("Subscribed to sensors, start, and shock topics")
        else:
            self.logger.error("Failed to connect to MQTT broker with result code %d", rc)

    def on_disconnect(self, _client, _userdata, rc) -> None:
        """handle disconnection from the MQTT broker"""
        self.logger.warning("Disconnected from MQTT broker with result code %d", rc)
        self.connected = False

    def on_message(self, client: mqtt.Client, userdata, msg: mqtt.MQTTMessage) -> None:
        """on_message callback for the MQTT client"""
        self.logger.debug("Received message on topic %s: %s", msg.topic, msg.payload)
        if msg.topic == "start":
            self.handle_start_message(client)
        elif msg.topic == "sensors":
            try:
                self.handle_sensor_message(msg.payload)
            except Exception as e:
                self.logger.error("Error handling sensor message: %s", e)
                raise MQTTError(
                    f"Error handling sensor message: {e}", topic=msg.topic
                ) from e
        elif msg.topic == "shock":
            try:
                self.handle_shock_message()
            except Exception as e:
                self.logger.error("Error handling shock message: %s", e)
                raise MQTTError(
                    f"Error handling shock message: {e}", topic=msg.topic
                ) from e
        else:
            self.logger.warning("Received message on unknown topic: %s", msg.topic)

    def handle_start_message(self, client: mqtt.Client) -> None:
        """send the plant information to the microcontroller"""
        self.logger.info("Received start message. Preparing to send init message.")

        self.logger.info("Sending init message: %s", {"plant_id": self.plant_id})
        result: mqtt.MQTTMessageInfo = client.publish(
            "init", json.dumps({"plant_id": self.plant_id}), qos=1
        )
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            self.logger.info("Successfully published init message")
        else:
            self.logger.error("Failed to publish init message. Result code: %d", result.rc)
            raise MQTTError(
                f"Failed to publish init message. Result code: {result.rc}",
                topic="init",
            )

    def handle_sensor_message(self, payload: bytes) -> None:
        """Process and store sensor data received via MQTT."""
        try:
            sensor_data = json.loads(payload)
            self.logger.info("Processing sensor data: %s", sensor_data)

            sensor_config = SensorConfig()

            # Process each sensor reading
            for sensor_type, (min_val, max_val) in sensor_config.ranges.items():
                try:
                    # Skip shock sensor in normal sensor readings as it has its own handler
                    if sensor_type == "shock":
                        continue

                    # Handle special case for light sensor - map light_lux to light
                    if sensor_type == "light":
                        value = sensor_data.get("light_lux")
                    else:
                        value = sensor_data.get(sensor_type)

                    if value is None:
                        self.logger.warning(
                            "Missing value for sensor type: %s", sensor_type
                        )
                        continue

                    # Validate sensor value against configured ranges
                    if not min_val <= float(value) <= max_val:
                        self.logger.warning(
                            "Sensor %s value %f outside valid range (%f, %f)",
                            sensor_type,
                            value,
                            min_val,
                            max_val,
                        )
                        status = "out_of_range"
                        comment = (
                            f"Value {value} outside valid range [{min_val}, {max_val}]"
                        )
                    else:
                        status = "normal"
                        comment = None

                    # Get sensor ID and insert reading
                    try:
                        sensor_id = get_sensor_id(
                            self.database,
                            sensor_type=sensor_type,
                            plant_id=self.plant_id,
                        )

                        reading_data = {
                            "sensor_id": sensor_id,
                            "value": float(value),
                            "status": status,
                        }
                        if comment:
                            reading_data["comment"] = comment

                        self.database.insert_data(table="reading", data=reading_data)
                        self.logger.debug(
                            "Inserted reading for sensor %s: %s",
                            sensor_type,
                            reading_data,
                        )

                    except ValueError as e:
                        self.logger.error(
                            "Error getting sensor_id for %s: %s", sensor_type, e
                        )
                        continue

                except Exception as e:
                    self.logger.error("Error processing sensor %s: %s", sensor_type, str(e))
                    continue

            self.logger.debug("Completed processing sensor data")

        except json.JSONDecodeError as e:
            self.logger.error("Invalid JSON payload: %s", e)
            raise MQTTError(f"Invalid sensor data format: {e}")
        except Exception as e:
            self.logger.error("Error handling sensor message: %s", e)
            raise

    def handle_shock_message(self) -> None:
        """Check if a shock has been detected and log it."""
        self.logger.info("Shock detected")
        sensor_id: int = get_sensor_id(
            self.database, sensor_type="shock", plant_id=self.plant_id
        )
        self.database.insert_data(
            table="reading",
            data={
                "sensor_id": sensor_id,
                "value": 1,
            },
        )
        self.logger.info("Shock data logged for sensor_id: %d", sensor_id)

    def start(self) -> None:
        """Start the MQTT service."""
        self.logger.info("Attempting to resolve hostname %s", self.host)
        ip_address = socket.gethostbyname(self.host)
        self.logger.info("Resolved hostname %s to IP address %s", self.host, ip_address)

        self.logger.info("Connecting MQTT client...")
        self.client.connect(self.host, self.mqtt_port, self.keepalive)
        self.client.loop_start()

        timeout = 10
        start_time = time.time()
        while not self.connected and time.time() - start_time < timeout:
            time.sleep(0.1)

        if not self.connected:
            raise MQTTError("Failed to connect to MQTT broker within timeout period")

        self.logger.info("MQTT client connected and loop started")

    def stop(self) -> None:
        """Stop the MQTT service."""
        self.client.loop_stop()
        self.client.disconnect()
        self.logger.info("MQTT connection closed")

    def is_connected(self) -> bool:
        """check if the MQTT client is connected"""
        return self.connected
