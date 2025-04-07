"""MQTT Manager module for handling MQTT communications.

Provides the MQTTService class to manage broker connections and message handling.
"""

from collections import deque
import json
import logging
import socket
from threading import Lock
import time
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from src.errors import MQTTError
from src.used_types import SensorConfig
from src.utils.logging_config import get_component_logger

from .database_getters import get_sensor_id
from .database_instance import Database


class MQTTService:
    """A service class to manage MQTT connections and handle messages.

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
        verbose: bool,
        host: str = "mqtt",
        mqtt_port: int = 1883,
        keepalive: int = 60,
    ) -> None:
        """Initialize the MQTT service.

        Args:
            database: Database instance to store sensor data
            plant_id: ID of the plant this service is handling
            host: Hostname of the MQTT broker
            mqtt_port: Port of the MQTT broker
            keepalive: Keepalive interval in seconds
            verbose: Flag to enable verbose logging
        """
        self.host = host
        self.mqtt_port = mqtt_port
        self.keepalive = keepalive
        self.database = database
        self.plant_id = plant_id
        self.logger = get_component_logger(
            component="mqtt",
            name="service",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.processed_messages: deque[str] = deque(maxlen=20)
        self.connected = False
        self.lock = Lock()

        # Setup client
        self.logger.debug("Initializing MQTT service for plant_id=%d with broker=%s:%d", plant_id, host, mqtt_port)
        self.client = mqtt.Client(
            protocol=mqtt.MQTTv311,
            callback_api_version=CallbackAPIVersion(2),
        )
        self._setup_callbacks()
        self.client.enable_logger(self.logger)

    def _setup_callbacks(self) -> None:
        """Set up the callback functions for the MQTT client."""
        self.logger.debug("Registering MQTT callback functions")
        # Using correct type signatures based on the MQTT client API version
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, rc, properties) -> None:
        """Handle connection to the MQTT broker.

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

    def _on_disconnect(self, client, userdata, rc, properties) -> None:
        """Handle disconnection from the MQTT broker.

        Args:
            client: MQTT client instance
            userdata: User data
            rc: Result code
            properties: Properties for disconnect (MQTT v5 only)
        """
        self.logger.warning("Disconnected from MQTT broker with result code %d", rc)
        self.connected = False

    def _on_message(self, client, userdata, msg) -> None:
        """Handle incoming MQTT messages.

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
                self.handle_shock_message(msg.payload)
            else:
                self.logger.warning("Received message on unknown topic: %s", msg.topic)
        except Exception as e:
            raise MQTTError(message=f"Error handling message on topic {msg.topic}: {e}", topic=msg.topic) from e

    def handle_start_message(self, client: mqtt.Client) -> None:
        """Send the plant information to the mikrocontroller.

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
            raise MQTTError(message=f"Failed to publish init message. Result code: {result.rc}", topic="init")

    def handle_sensor_message(self, payload: bytes) -> None:
        """Process and store sensor data received via MQTT.

        Args:
            payload: Raw message payload containing sensor data as JSON

        Raises:
            MQTTError: If there's an error processing the sensor data
        """
        try:
            sensor_data = json.loads(payload)
            self.logger.info("Processing sensor data")
            self.logger.debug("Parsed sensor data: %s", sensor_data)

            # Extract plant_id from the payload if it exists, otherwise use the default
            plant_id_from_data = sensor_data.get("plant_id")

            # Use plant_id from sensor data if it's valid, otherwise use the default
            if plant_id_from_data and plant_id_from_data != 0:
                plant_id = plant_id_from_data
                if plant_id != self.plant_id:
                    self.logger.warning(
                        "Plant ID from sensor data (%d) differs from configured plant ID (%d)",
                        plant_id,
                        self.plant_id,
                    )
            else:
                plant_id = self.plant_id
                if plant_id_from_data == 0:
                    self.logger.warning("Received plant_id=0 from device, using configured plant_id=%d instead", self.plant_id)

            self.logger.info("Using plant_id=%d for sensor data processing", plant_id)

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
                    self.logger.debug(
                        "Processing %s sensor value: %f (range: %f-%f)",
                        sensor_type,
                        value_float,
                        min_val,
                        max_val,
                    )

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
                        plant_id=plant_id,  # Use the determined plant_id, not self.plant_id
                    )

                    reading_data: dict[str, Any] = {
                        "sensor_id": sensor_id,
                        "value": value_float,
                        "status": status,
                    }

                    if comment:
                        reading_data["comment"] = comment

                    # Insert the basic reading
                    reading_id = self.database.insert_data(table="reading", data=reading_data, return_id=True)

                    # For light sensor, store detailed color information
                    if sensor_type == "light" and reading_id:
                        # Extract all relevant light and color data
                        light_details = {}

                        # Standard light data
                        light_details["light_lux"] = value_float

                        # Color temperature if available
                        if "color_temperature" in sensor_data:
                            light_details["color_temperature"] = sensor_data["color_temperature"]

                        # Dominant color if available
                        if "dominant_color" in sensor_data:
                            light_details["dominant_color"] = sensor_data["dominant_color"]

                        # Light status categorization if available
                        if "light_status" in sensor_data:
                            light_details["light_status"] = sensor_data["light_status"]

                        # RGB data if available
                        if "light_rgb" in sensor_data:
                            light_details["light_rgb"] = sensor_data["light_rgb"]

                        # Store all detailed light data in the reading_details table
                        metadata_json = json.dumps(light_details)
                        self.database.insert_data(
                            table="reading_details",
                            data={"reading_id": reading_id, "metadata": metadata_json},
                            return_id=False,
                        )

                        self.logger.debug("Stored detailed light data: %s", light_details)

                    self.logger.debug(
                        "Inserted reading for sensor %s: %s",
                        sensor_type,
                        reading_data,
                    )

                except ValueError:
                    self.logger.exception("Error getting sensor_id for %s", sensor_type)
                    continue
                except Exception:
                    self.logger.exception("Error processing sensor %s", sensor_type)
                    continue

            self.logger.debug("Completed processing sensor data")

        except json.JSONDecodeError as e:
            raise MQTTError(message=f"Invalid sensor data format: {e}", topic="sensors") from e
        except Exception as e:
            raise MQTTError(message=f"Error processing sensor data: {e}", topic="sensors") from e

    def handle_shock_message(self, payload: bytes | None = None) -> None:
        """Process a shock detection event and log it to the database.

        Args:
            payload: Optional raw message payload that might contain plant_id
        """
        self.logger.info("Shock detected")

        # Determine which plant_id to use
        plant_id = self.plant_id

        # Try to extract plant_id from payload if available
        if payload:
            try:
                sensor_data = json.loads(payload)
                plant_id_from_data = sensor_data.get("plant_id")

                # Use plant_id from sensor data if it's valid
                if plant_id_from_data and plant_id_from_data != 0:
                    plant_id = plant_id_from_data
                    if plant_id != self.plant_id:
                        self.logger.warning("Plant ID from shock data (%d) differs from configured plant ID (%d)", plant_id, self.plant_id)
            except json.JSONDecodeError:
                self.logger.warning("Could not parse shock payload as JSON, using default plant_id")

        self.logger.debug("Getting sensor_id for shock sensor, plant_id=%d", plant_id)

        sensor_id = get_sensor_id(self.database, sensor_type="shock", plant_id=plant_id)
        if sensor_id is None:
            self.logger.error("No sensor_id found for shock sensor, plant_id=%d", plant_id)
            return
        self.logger.debug("Inserting shock reading with value=1 for sensor_id=%d", sensor_id)
        self.database.insert_data(
            table="reading",
            data={
                "sensor_id": sensor_id,
                "value": 1.0,
            },
            return_id=False,
        )

    def start(self) -> None:
        """Start the MQTT service and connect to the broker.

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
            self.logger.debug(
                "Attempting connection to %s:%d with keepalive=%d",
                self.host,
                self.mqtt_port,
                self.keepalive,
            )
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

        except socket.gaierror as e:
            raise MQTTError(message=f"Failed to resolve hostname {self.host}: {e}") from e
        except ConnectionRefusedError as e:
            raise MQTTError(
                message=f"Connection to MQTT broker at {self.host}:{self.mqtt_port} was refused: {e}",
            ) from e
        except Exception as e:
            raise MQTTError(message=f"Error starting MQTT service: {e}") from e
        else:
            self.logger.info("MQTT client connected and loop started")

    def stop(self) -> None:
        """Stop the MQTT service and disconnect from the broker."""
        self.logger.debug("Stopping MQTT service and disconnecting client")
        if hasattr(self, "client"):
            self.client.loop_stop()
            if self.connected:
                self.logger.debug("Disconnecting active MQTT connection")
                self.client.disconnect()
            self.logger.info("MQTT connection closed")
