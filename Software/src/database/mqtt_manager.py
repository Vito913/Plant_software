"""
MQTT Manager module for handling MQTT communications.
Provides the MQTTService class to manage broker connections and message handling.
"""

import json
import logging
import socket
import time
from collections import deque
from threading import Lock
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from src.errors import MQTTError
from src.used_types import SensorConfig
from src.utils.logging_config import get_component_logger

from .database_getters import get_sensor_id
from .database_instance import Database


class MQTTService:
    """
    A service class to manage MQTT connections and handle messages.

    Attributes:
        host (str): The MQTT broker host.
        mqtt_port (int): The MQTT broker port.
        keepalive (int): The keepalive interval for the MQTT connection.
        database (Database): The database instance to store sensor data.
        client (mqtt.Client): The MQTT client instance.
        processed_messages (deque[str]): A deque to store processed message IDs.
        connected (bool): A flag indicating if the client is connected to the broker.
        lock (Lock): A threading lock to manage concurrent access.
        plant_id (int): The ID of the plant this service is handling.
        logger (logging.Logger): Logger for this service.
    """

    def __init__(
        self,
        database: Database,
        plant_id: int,
        host: str = "mqtt",
        mqtt_port: int = 1883,
        keepalive: int = 60,
        client_class: mqtt.Client | None = None,
    ) -> None:
        """
        Initialize the MQTT service.

        Args:
            database: Database instance to store sensor data
            plant_id: ID of the plant this service is handling
            host: Hostname of the MQTT broker
            mqtt_port: Port of the MQTT broker
            keepalive: Keepalive interval in seconds
            client_class: Optional MQTT client instance for testing
        """
        self.host = host
        self.mqtt_port = mqtt_port
        self.keepalive = keepalive
        self.database = database
        self.plant_id = plant_id
        self.logger = get_component_logger("database", "mqtt", level=logging.INFO)
        self.processed_messages: deque[str] = deque(maxlen=20)
        self.connected = False
        self.lock = Lock()

        # Setup client
        self.logger.debug("Initializing MQTT service for plant_id=%d with broker=%s:%d", plant_id, host, mqtt_port)
        self.client = self._set_client(client_class)
        self._setup_callbacks()
        self.client.enable_logger(self.logger)

    def _set_client(self, client: mqtt.Client | None) -> mqtt.Client:
        """
        Set up and return the MQTT client instance.

        Args:
            client: Optional client for testing purposes

        Returns:
            The configured MQTT client
        """
        self.logger.debug("Setting up MQTT client instance")
        if client is None:
            return mqtt.Client(
                protocol=mqtt.MQTTv311,
                callback_api_version=CallbackAPIVersion(2),
            )
        return client

    def _setup_callbacks(self) -> None:
        """Set up the callback functions for the MQTT client."""
        self.logger.debug("Registering MQTT callback functions")
        # Using correct type signatures based on the MQTT client API version
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def _on_connect(self, client: mqtt.Client, userdata: Any, flags: dict[str, Any], rc: int, properties: Any = None) -> None:
        """
        Handle connection to the MQTT broker.

        Args:
            client: MQTT client instance
            userdata: User data from client connection
            flags: Connection flags
            rc: Result code
            properties: Connection properties (MQTT v5 only)
        """
        if rc == 0:
            self.logger.info("Connected to MQTT broker")
            self.connected = True
            client.subscribe([("sensors", 1), ("start", 1), ("shock", 1)])
            self.logger.debug("Subscribed to topics: sensors, start, shock")
        else:
            self.connected = False
            self.logger.error("Failed to connect to MQTT broker with result code %d", rc)

    def _on_disconnect(self, client: mqtt.Client, userdata: Any, rc: int, properties: Any = None) -> None:
        """
        Handle disconnection from the MQTT broker.

        Args:
            client: MQTT client instance
            userdata: User data
            rc: Result code
            properties: Properties for disconnect (MQTT v5 only)
        """
        self.logger.warning("Disconnected from MQTT broker with result code %d", rc)
        self.connected = False

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        """
        Handle incoming MQTT messages.

        Args:
            client: MQTT client instance
            userdata: User data
            msg: The received message
        """
        self.logger.debug("Received message on topic %s: %s", msg.topic, msg.payload)

        try:
            if msg.topic == "start":
                self.logger.debug("Processing 'start' message")
                self.handle_start_message(client)
            elif msg.topic == "sensors":
                payload_size = len(msg.payload)
                self.logger.debug("Processing 'sensors' message with payload size: %d bytes", payload_size)
                self.handle_sensor_message(msg.payload)
            elif msg.topic == "shock":
                self.logger.debug("Processing 'shock' message")
                self.handle_shock_message()
            else:
                self.logger.warning("Received message on unknown topic: %s", msg.topic)
        except Exception as e:
            raise MQTTError(f"Error handling message on topic {msg.topic}: {e}", topic=msg.topic) from e

    def handle_start_message(self, client: mqtt.Client) -> None:
        """
        Send the plant information to the mikrocontroller.

        Args:
            client: MQTT client for publishing messages

        Raises:
            MQTTError: If publishing the init message fails
        """
        self.logger.info("Received start message. Preparing to send init message.")

        init_data = {"plant_id": self.plant_id}
        self.logger.debug("Preparing init message with data: %s", init_data)

        result: mqtt.MQTTMessageInfo = client.publish("init", json.dumps(init_data), qos=1)

        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            self.logger.info("Successfully published init message")
            self.logger.debug("Init message published with message ID: %d", result.mid)
        else:
            self.logger.error("Failed to publish init message with result code: %d", result.rc)
            raise MQTTError(f"Failed to publish init message. Result code: {result.rc}", topic="init")

    def handle_sensor_message(self, payload: bytes) -> None:
        """
        Process and store sensor data received via MQTT.

        Args:
            payload: Raw message payload containing sensor data as JSON

        Raises:
            MQTTError: If there's an error processing the sensor data
        """
        try:
            sensor_data = json.loads(payload)
            self.logger.info("Processing sensor data")
            self.logger.debug("Parsed sensor data: %s", sensor_data)

            sensor_config = SensorConfig()

            # Process each sensor reading
            for sensor_type, (min_val, max_val) in sensor_config.ranges.items():
                # Skip shock sensor as it has its own handler
                if sensor_type == "shock":
                    continue

                try:
                    # Handle special case for light sensor
                    value = sensor_data.get("light_lux") if sensor_type == "light" else sensor_data.get(sensor_type)

                    if value is None:
                        self.logger.warning("Missing value for sensor type: %s", sensor_type)
                        continue

                    # Validate sensor value against configured ranges
                    value_float = float(value)
                    self.logger.debug("Processing %s sensor value: %f (range: %f-%f)", sensor_type, value_float, min_val, max_val)

                    if not min_val <= value_float <= max_val:
                        self.logger.warning(
                            "Sensor %s value %f outside valid range (%f, %f)",
                            sensor_type,
                            value_float,
                            min_val,
                            max_val,
                        )
                        status = "out_of_range"
                        comment = f"Value {value_float} outside valid range [{min_val}, {max_val}]"
                    else:
                        status = "normal"
                        comment = None

                    # Get sensor ID and insert reading
                    sensor_id = get_sensor_id(
                        self.database,
                        sensor_type=sensor_type,
                        plant_id=self.plant_id,
                    )

                    reading_data: dict[str, Any] = {
                        "sensor_id": sensor_id,
                        "value": value_float,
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
                    self.logger.error("Error getting sensor_id for %s: %s", sensor_type, e)
                    continue
                except Exception as e:
                    self.logger.error("Error processing sensor %s: %s", sensor_type, str(e))
                    continue

            self.logger.debug("Completed processing sensor data")

        except json.JSONDecodeError as e:
            self.logger.error("Failed to decode JSON: %s, raw payload: %s", e, payload)
            raise MQTTError(f"Invalid sensor data format: {e}", topic="sensors") from e
        except Exception as e:
            raise MQTTError(f"Error processing sensor data: {e}", topic="sensors") from e

    def handle_shock_message(self) -> None:
        """
        Process a shock detection event and log it to the database.
        """
        self.logger.info("Shock detected")
        self.logger.debug("Getting sensor_id for shock sensor, plant_id=%d", self.plant_id)

        sensor_id: int = get_sensor_id(self.database, sensor_type="shock", plant_id=self.plant_id)

        self.logger.debug("Inserting shock reading with value=1.0 for sensor_id=%d", sensor_id)
        self.database.insert_data(
            table="reading",
            data={
                "sensor_id": sensor_id,
                "value": 1.0,  # Explicit float casting for consistency
            },
        )

    def start(self) -> None:
        """
        Start the MQTT service and connect to the broker.

        Raises:
            MQTTError: If connection to broker fails
        """
        self.logger.info("Starting MQTT service")

        try:
            # Resolve hostname to IP address
            self.logger.info("Attempting to resolve hostname %s", self.host)
            ip_address = socket.gethostbyname(self.host)
            self.logger.info("Resolved hostname %s to IP address %s", self.host, ip_address)

            # Connect to broker
            self.logger.info("Connecting MQTT client...")
            self.logger.debug("Attempting connection to %s:%d with keepalive=%d", self.host, self.mqtt_port, self.keepalive)
            self.client.connect(self.host, self.mqtt_port, self.keepalive)
            self.client.loop_start()

            # Wait for connection with timeout
            timeout = 10
            start_time = time.time()
            self.logger.debug("Waiting for connection confirmation with %ds timeout", timeout)
            while not self.connected and time.time() - start_time < timeout:
                time.sleep(0.1)

            if not self.connected:
                self.logger.error("Connection timeout after %d seconds", timeout)
                raise MQTTError("Failed to connect to MQTT broker within timeout period")

            self.logger.info("MQTT client connected and loop started")

        except socket.gaierror as e:
            self.logger.error("DNS resolution failure: %s", e)
            raise MQTTError(f"Failed to resolve hostname {self.host}: {e}") from e
        except ConnectionRefusedError as e:
            self.logger.error("Connection refused by broker: %s", e)
            raise MQTTError(f"Connection to MQTT broker at {self.host}:{self.mqtt_port} was refused: {e}") from e
        except Exception as e:
            self.logger.error("Unexpected error during MQTT startup: %s", e)
            raise MQTTError(f"Error starting MQTT service: {e}") from e

    def stop(self) -> None:
        """Stop the MQTT service and disconnect from the broker."""
        self.logger.debug("Stopping MQTT service and disconnecting client")
        if hasattr(self, "client"):
            self.client.loop_stop()
            if self.connected:
                self.logger.debug("Disconnecting active MQTT connection")
                self.client.disconnect()
            self.logger.info("MQTT connection closed")
