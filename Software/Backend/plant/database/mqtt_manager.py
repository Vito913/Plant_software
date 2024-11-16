"""Used to start MQTT and interact with the MQTT broker"""
import json
import logging
import socket
import time
from collections import deque
from threading import Lock
from typing import Any
import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from errors.custom_errors import MQTTError
from database import Database

# Start Logging for the MQTT Service
lg = logging.getLogger(__name__)

# Plant Information needs to be sent to the microcontroller
plant_information:dict[str,int|str] = {
    "plant_id": 1,
    "plant_name": "RoBERTa Thyme",
    "plant_species": "Thymus vulgaris",
}


def add_new_plant(db: Database, plant_name:str)-> int:
    query = "INSERT INTO plants (plant_name) VALUES (%s)"
    db.execute_query(query, (plant_name,))
    result = db.execute_query("SELECT LAST_INSERT_ID() as plant_id", params=None)
    if isinstance(result[0]["plant_id"], int):
        return result[0]["plant_id"]
    else:
        raise ValueError("Failed to get plant ID")

  
def add_sensors_to_plant(db: Database, plant_id: int, sensor_types: list[str]) -> None:
    """Add sensors to a plant in the database"""
    query = "INSERT INTO sensor (plant_id, sensor_type) VALUES (%s, %s)"
    for sensor_type in sensor_types:
        db.execute_query(query, (plant_id, sensor_type))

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
        host: str = "mqtt",
        mqtt_port: int = 1883,
        keepalive: int = 60,
        client_class:mqtt.Client = mqtt.Client(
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
        self.processed_messages: deque[str] = deque(maxlen=20)
        self.connected = False
        self.lock = Lock()

    def on_connect(self, client, _userdata, _flags, rc, _properties=None) -> None:
        """handle connection to the MQTT broker"""
        if rc == 0:
            lg.info("Connected to MQTT broker")
            self.connected = True
            client.subscribe([("sensors", 1), ("start", 1), ("shock", 1)])
            lg.info("Subscribed to sensors, start, and shock topics")
        else:
            lg.error("Failed to connect to MQTT broker with result code %d", rc)

    def on_disconnect(self, _client, _userdata, rc) -> None:
        """handle disconnection from the MQTT broker"""
        lg.warning("Disconnected from MQTT broker with result code %d", rc)
        self.connected = False

    def on_message(
        self,
        client: mqtt.Client,
        userdata: Any,
        msg: mqtt.MQTTMessage
    ) -> None:
        """on_message callback for the MQTT client"""
        lg.debug("Received message on topic %s: %s", msg.topic, msg.payload)
        if msg.topic == "start":
            self.handle_start_message(client)
        elif msg.topic == "sensors":
            try:
                self.handle_sensor_message(msg.payload)
            except Exception as e:
                lg.error("Error handling sensor message: %s", e)
                raise MQTTError(f"Error handling sensor message: {e}", topic=msg.topic) from e
        elif msg.topic == "shock":
            try:
                self.handle_shock_message()
            except Exception as e:
                lg.error("Error handling shock message: %s", e)
                raise MQTTError(f"Error handling shock message: {e}", topic=msg.topic) from e
        else:
            lg.warning("Received message on unknown topic: %s", msg.topic)

    def handle_start_message(self, client: mqtt.Client) -> None:
        """send the plant information to the microcontroller"""
        lg.info("Received start message. Preparing to send init message.")
        credentials_json = json.dumps(plant_information)
        lg.info("Sending init message: %s", credentials_json)
        result = client.publish("init", credentials_json, qos=1)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            lg.info("Successfully published init message")
        else:
            lg.error("Failed to publish init message. Result code: %d", result.rc)
            raise MQTTError("Failed to publish init message. Result code: {result.rc}", topic="init")

    def handle_sensor_message(self, payload: bytes) -> None:
        """Sends the sensor data to the database."""
        sensor_data: dict[str, Any] = json.loads(payload)
        lg.info("Processing sensor data: %s", sensor_data)
        plant_id: int = int(sensor_data["plant_id"])
        plant_name: str = str(sensor_data.get("plant_name", ""))

        # Check if the plant is in the database
        plant_exists_query = "SELECT plant_id FROM plants WHERE plant_id = %s"
        result: list[dict[str, Any]] = self.database.execute_query(
            query=plant_exists_query, params=(plant_id,)
        )
        if not result:
            plant_id = add_new_plant(db=self.database, plant_name=plant_name)
            sensor_data["plant_id"] = plant_id

        # Sensor types to check/add
        sensor_types = [
            "light",
            "humidity",
            "temperature",
            "soil_moisture",
            "color_temperature",
            "light_red",
            "light_green",
            "light_blue",
            "light_clear",
            "shock",
        ]

        # Check if sensors exist, if not, add them
        for sensor_type in sensor_types:
            sensor_exists_query = """
                SELECT sensor_id FROM sensor
                WHERE sensor_type = %s AND plant_id = %s
            """
            sensor_result: list[dict[str, Any]] = self.database.execute_query(
                query=sensor_exists_query, params=(sensor_type, plant_id)
            )
            if not sensor_result:
                add_sensors_to_plant(
                    db=self.database, plant_id=plant_id, sensor_types=[sensor_type]
                )

        message_id: str = f"{time.time()}_{hash(payload)}"
        with self.lock:
            if message_id in self.processed_messages:
                lg.debug(
                    "Duplicate message detected. Skipping processing for message ID: %s",
                    message_id,
                )
                return
            self.processed_messages.append(message_id)

        light_sensor_id: int = self.get_sensor_id(
            sensor_type="light", plant_id=plant_id
        )
        self.database.insert_data(
            table="reading",
            data={
                "sensor_id": light_sensor_id,
                "value": sensor_data["light_lux"],
                "comment": sensor_data["light_status"],
            },
        )

        rgb_data = sensor_data.get("light_rgb", {})
        for color in ["red", "green", "blue", "clear"]:
            rgb_sensor_id: int = self.get_sensor_id(
                sensor_type=f"light_{color}", plant_id=plant_id
            )
            self.database.insert_data(
                table="reading",
                data={
                    "sensor_id": rgb_sensor_id,
                    "value": rgb_data.get(color, 0),
                },
            )

        color_temp_sensor_id: int = self.get_sensor_id(
            sensor_type="color_temperature", plant_id=plant_id
        )
        self.database.insert_data(
            table="reading",
            data={
                "sensor_id": color_temp_sensor_id,
                "value": sensor_data.get("color_temperature", 0),
                "comment": sensor_data.get("dominant_color", ""),
            },
        )

        for sensor_type in ["humidity", "temperature", "soil_moisture"]:
            sensor_id: int = self.get_sensor_id(
                sensor_type=sensor_type, plant_id=plant_id
            )
            value = sensor_data[sensor_type]
            self.database.insert_data(
                table="reading",
                data={
                    "sensor_id": sensor_id,
                    "value": value,
                },
            )
            lg.debug(
                "Inserted %s data: sensor_id=%d, value=%s",
                sensor_type,
                sensor_id,
                value,
            )

        lg.debug("Completed processing sensor data for message ID: %s", message_id)

    def handle_shock_message(self) -> None:
        """Check if a shock has been detected and log it."""
        lg.info("Shock detected")
        sensor_id: int = self.get_sensor_id(sensor_type="shock", plant_id=int(plant_information["plant_id"]))
        self.database.insert_data(
            table="reading",
            data={
                "sensor_id": sensor_id,
                "value": 1,
            },
        )

    def get_sensor_id(self, sensor_type: str, plant_id: int) -> int:
        """Returns the id of the sensor."""
        if plant_id <= 0:
            raise ValueError(f"Invalid plant_id: {plant_id}")
        result = self.database.execute_query(
            query="SELECT sensor_id FROM sensor WHERE sensor_type = %s AND plant_id = %s",
            params=(sensor_type, plant_id),
        )
        if result:
            return result[0]["sensor_id"]
        else:
            raise ValueError(f"No sensor found for type {sensor_type} and plant_id {plant_id}")
        
    def start(self) -> None:
        """Start the MQTT service."""
        lg.info("Attempting to resolve hostname %s", self.host)
        ip_address = socket.gethostbyname(self.host)
        lg.info("Resolved hostname %s to IP address %s", self.host, ip_address)

        lg.info("Connecting MQTT client...")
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

        lg.info("MQTT client connected and loop started")

    def stop(self) -> None:
        """Stop the MQTT service."""
        self.client.loop_stop()
        self.client.disconnect()
        lg.info("MQTT connection closed")

    def is_connected(self) -> bool:
        """check if the MQTT client is connected"""
        return self.connected
