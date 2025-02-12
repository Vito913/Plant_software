"""Used to start MQTT and interact with the MQTT broker"""

import json
import logging
import socket
import time
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Any, Final

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from errors import MQTTError

from .database_instance import Database
from .database_setters import add_sensors_to_plant

# Plant Information needs to be sent to the microcontroller
PLANT_INFORMATION: Final[dict[str, Any]] = {
    "plant_id": 1,
    "plant_name": "RoBERTa Thyme",
    "plant_species": "Thymus vulgaris",
}

# List of all sensor types that should be available
SENSOR_TYPES = [
    "light",
    "light_red",
    "light_green", 
    "light_blue",
    "light_clear",
    "color_temperature",
    "humidity",
    "temperature",
    "soil_moisture",
    "shock"
]


@dataclass
class SensorData:
    """Type definition for sensor data received from MQTT."""

    light_lux: float
    light_status: str
    light_rgb: dict[str, float]
    color_temperature: float
    dominant_color: str
    humidity: float
    temperature: float
    soil_moisture: float


class MQTTService:
    """A service class to manage MQTT connections and handle messages.

    This class manages the MQTT client connection, subscribes to relevant topics,
    and processes incoming messages. It integrates with a database for data persistence.

    """

    def __init__(
        self,
        database: Database,
        host: str = "mqtt",
        mqtt_port: int = 1883,
        keepalive: int = 60,
        client_class: mqtt.Client = mqtt.Client(
            protocol=mqtt.MQTTv311,
            callback_api_version=CallbackAPIVersion(2),
        ),
    ) -> None:
        """Initialize the MQTT service.

        Args:
            database: Database instance for storing sensor data
            host: MQTT broker host address
            mqtt_port: MQTT broker port number
            keepalive: Connection keepalive interval
            client_class: MQTT client class instance

        Raises:
            ValueError: If invalid parameters are provided
        """
        if not isinstance(database, Database):
            raise ValueError("Invalid database instance")
        if not host or not isinstance(host, str):
            raise ValueError("Invalid host")
        if not isinstance(mqtt_port, int) or mqtt_port <= 0:
            raise ValueError("Invalid MQTT port")
        if not isinstance(keepalive, int) or keepalive <= 0:
            raise ValueError("Invalid keepalive value")

        self.host: str = host
        self.mqtt_port: int = mqtt_port
        self.keepalive: int = keepalive
        self.database: Database = database
        self.client: mqtt.Client = client_class
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_disconnect = self.on_disconnect

        self.lg = logging.getLogger(__name__)
        self.client.enable_logger(self.lg)
        self.processed_messages: deque[str] = deque(maxlen=20)
        self.connected: bool = False
        self.lock = Lock()

        # Initialize sensors for the plant
        try:
            add_sensors_to_plant(self.database, PLANT_INFORMATION["plant_id"], SENSOR_TYPES)
            self.lg.info("Successfully initialized sensors for plant")
        except Exception as e:
            self.lg.warning("Some sensors may already exist: %s", str(e))

    def on_connect(
        self,
        client: mqtt.Client,
        _userdata: Any,
        _flags: dict[str, Any],
        rc: int,
        _properties: Any = None,
    ) -> None:
        """Handle connection to the MQTT broker.

        Args:
            client: The MQTT client instance
            rc: The connection result code
        """
        if rc == 0:
            self.lg.info("Connected to MQTT broker")
            self.connected = True
            client.subscribe([("sensors", 1), ("start", 1), ("shock", 1)])
            self.lg.info("Subscribed to sensors, start, and shock topics")
        else:
            error_msg = f"Failed to connect to MQTT broker with result code {rc}"
            self.lg.error(error_msg)
            raise MQTTError(error_msg)

    def on_disconnect(self, _client: mqtt.Client, _userdata: Any, rc: int) -> None:
        """Handle disconnection from the MQTT broker.

        Args:
            rc: The disconnection result code
        """
        self.lg.warning("Disconnected from MQTT broker with result code %d", rc)
        self.connected = False

    def on_message(
        self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage
    ) -> None:
        """Process incoming MQTT messages.

        Args:
            client: The MQTT client instance
            msg: The received MQTT message

        Raises:
            MQTTError: If message handling fails
        """
        self.lg.debug("Received message on topic %s: %s", msg.topic, msg.payload)
        try:
            if msg.topic == "start":
                self.handle_start_message(client)
            elif msg.topic == "sensors":
                self.handle_sensor_message(msg.payload)
            elif msg.topic == "shock":
                self.handle_shock_message()
            else:
                self.lg.warning("Received message on unknown topic: %s", msg.topic)
        except Exception as e:
            error_msg = f"Error handling message on topic {msg.topic}: {str(e)}"
            self.lg.error(error_msg)
            raise MQTTError(error_msg, topic=msg.topic) from e

    def handle_start_message(self, client: mqtt.Client) -> None:
        """Send plant information to the microcontroller.

        Args:
            client: The MQTT client instance

        Raises:
            MQTTError: If publishing the init message fails
        """
        self.lg.info("Received start message. Preparing to send init message.")
        try:
            credentials_json = json.dumps(PLANT_INFORMATION)
            self.lg.info("Sending init message: %s", credentials_json)
            result = client.publish("init", credentials_json, qos=1)

            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                self.lg.info("Successfully published init message")
            else:
                raise MQTTError(
                    f"Failed to publish init message. Result code: {result.rc}",
                    topic="init",
                )
        except Exception as e:
            raise MQTTError(
                f"Error handling start message: {str(e)}", topic="start"
            ) from e

    def handle_sensor_message(self, payload: bytes) -> None:
        """Process and store sensor data in the database.

        Args:
            payload: The sensor data payload

        Raises:
            MQTTError: If sensor data processing fails
        """
        try:
            sensor_data: dict[str, Any] = json.loads(payload)
            self.lg.info("Processing sensor data: %s", sensor_data)

            message_id: str = f"{time.time()}_{hash(payload)}"
            with self.lock:
                if message_id in self.processed_messages:
                    self.lg.debug(
                        "Duplicate message detected. Skipping processing for message ID: %s",
                        message_id,
                    )
                    return
                self.processed_messages.append(message_id)

            self._process_sensor_readings(sensor_data)

        except json.JSONDecodeError as e:
            raise MQTTError(
                f"Invalid sensor data format: {str(e)}", topic="sensors"
            ) from e
        except Exception as e:
            raise MQTTError(
                f"Error processing sensor data: {str(e)}", topic="sensors"
            ) from e

    def _process_sensor_readings(self, sensor_data: dict[str, Any]) -> None:
        """Process and store individual sensor readings.

        Args:
            sensor_data: Dictionary containing sensor readings

        Raises:
            MQTTError: If storing sensor readings fails
        """
        try:
            # Process light sensor
            try:
                light_sensor_id = self.get_sensor_id("light")
                self.database.insert_data(
                    table="reading",
                    data={
                        "sensor_id": light_sensor_id,
                        "value": sensor_data["light_lux"],
                        "comment": sensor_data["light_status"],
                    },
                )
                self.lg.debug("Successfully inserted light sensor reading")
            except Exception as e:
                self.lg.error("Failed to process light sensor: %s", str(e))

            # Process RGB sensors
            rgb_data = sensor_data.get("light_rgb", {})
            for color in ["red", "green", "blue", "clear"]:
                try:
                    rgb_sensor_id = self.get_sensor_id(f"light_{color}")
                    self.database.insert_data(
                        table="reading",
                        data={
                            "sensor_id": rgb_sensor_id,
                            "value": rgb_data.get(color, 0),
                        },
                    )
                    self.lg.debug("Successfully inserted %s light reading", color)
                except Exception as e:
                    self.lg.error("Failed to process %s light sensor: %s", color, str(e))

            # Process color temperature
            try:
                color_temp_sensor_id = self.get_sensor_id("color_temperature")
                self.database.insert_data(
                    table="reading",
                    data={
                        "sensor_id": color_temp_sensor_id,
                        "value": sensor_data.get("color_temperature", 0),
                        "comment": sensor_data.get("dominant_color", ""),
                    },
                )
                self.lg.debug("Successfully inserted color temperature reading")
            except Exception as e:
                self.lg.error("Failed to process color temperature sensor: %s", str(e))

            # Process environmental sensors
            for sensor_type in ["humidity", "temperature", "soil_moisture"]:
                try:
                    if sensor_data.get(sensor_type) is None:
                        self.lg.warning("No data received for %s sensor", sensor_type)
                        continue

                    sensor_id = self.get_sensor_id(sensor_type)
                    self.database.insert_data(
                        table="reading",
                        data={
                            "sensor_id": sensor_id,
                            "value": sensor_data[sensor_type],
                        },
                    )
                    self.lg.debug(
                        "Successfully inserted %s reading: %s",
                        sensor_type,
                        sensor_data[sensor_type],
                    )
                except Exception as e:
                    self.lg.error("Failed to process %s sensor: %s", sensor_type, str(e))

        except Exception as e:
            raise MQTTError(f"Error processing sensor readings: {str(e)}")

    def handle_shock_message(self) -> None:
        """Process and store shock sensor data.

        Raises:
            MQTTError: If storing shock data fails
        """
        try:
            self.lg.info("Shock detected")
            sensor_id = self.get_sensor_id(
                sensor_type="shock", plant_id=int(PLANT_INFORMATION["plant_id"])
            )
            self.database.insert_data(
                table="reading",
                data={
                    "sensor_id": sensor_id,
                    "value": 1,
                },
            )
        except Exception as e:
            raise MQTTError(
                f"Error handling shock message: {str(e)}", topic="shock"
            ) from e

    def get_sensor_id(self, sensor_type: str, plant_id: int = 1) -> int:
        """Get the database ID for a specific sensor type.

        Args:
            sensor_type: The type of sensor
            plant_id: The ID of the plant (defaults to 1)

        Returns:
            The sensor ID from the database

        Raises:
            ValueError: If sensor type or plant ID is invalid
            MQTTError: If database query fails
        """
        if not sensor_type or not isinstance(sensor_type, str):
            raise ValueError("Invalid sensor type")
        if plant_id <= 0:
            raise ValueError(f"Invalid plant_id: {plant_id}")

        try:
            result = self.database.execute_query(
                query="SELECT sensor_id FROM sensor WHERE sensor_type = %s AND plant_id = %s",
                params=(sensor_type, plant_id),
            )
            if result:
                return result[0]["sensor_id"]
            raise ValueError(
                f"No sensor found for type {sensor_type} and plant_id {plant_id}"
            )
        except Exception as e:
            raise MQTTError(f"Error getting sensor ID: {str(e)}") from e

    def start(self) -> None:
        """Start the MQTT service and establish broker connection.

        Raises:
            MQTTError: If connection fails
        """
        try:
            self.lg.info("Attempting to resolve hostname %s", self.host)
            ip_address = socket.gethostbyname(self.host)
            self.lg.info("Resolved hostname %s to IP address %s", self.host, ip_address)

            self.lg.info("Connecting MQTT client...")
            self.client.connect(self.host, self.mqtt_port, self.keepalive)
            self.client.loop_start()

            timeout = 10
            start_time = time.time()
            while not self.connected and time.time() - start_time < timeout:
                time.sleep(0.1)

            if not self.connected:
                raise MQTTError(
                    "Failed to connect to MQTT broker within timeout period"
                )

            self.lg.info("MQTT client connected and loop started")
        except Exception as e:
            raise MQTTError(f"Failed to start MQTT service: {str(e)}") from e

    def stop(self) -> None:
        """Stop the MQTT service and close connections."""
        try:
            self.client.loop_stop()
            self.client.disconnect()
            self.lg.info("MQTT connection closed")
        except Exception as e:
            self.lg.error("Error stopping MQTT service: %s", str(e))
            raise MQTTError(f"Failed to stop MQTT service: {str(e)}") from e

    def is_connected(self) -> bool:
        """Check if the MQTT client is connected.

        Returns:
            True if connected, False otherwise
        """
        return self.connected
