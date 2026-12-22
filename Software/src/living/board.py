"""The connection with the sensor board, through the MQTT broker.

The board publishes `sensors` (JSON), `shock` (a tap) and, until it knows its plant, `start`; it waits for `init`.
See ../Hardware/Plant_adapter/src/main.cpp.
"""

import json
import logging
import threading
from typing import Any, Final, Protocol

from paho.mqtt import client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from src.utils.logging_config import get_component_logger

from .config import Mqtt
from .recorder import Recorder

TOPICS: Final = (("sensors", 1), ("shock", 1), ("start", 1))
KEEPALIVE: Final = 60  # seconds
LONGEST_WAIT: Final = 60  # seconds between two tries to connect
STOP_SECONDS: Final = 5


class Source(Protocol):
    """Where readings come from: the board, or the simulator."""

    state: str  # "connected", or why not

    def start(self) -> None:
        """Begin; must return at once."""
        ...

    def stop(self) -> None:
        """End."""
        ...


class Board:
    """Listens to the broker in a thread of its own, and keeps trying when the broker is away."""

    def __init__(self, recorder: Recorder, settings: Mqtt, *, plant_id: int, login: tuple[str, str] | None = None) -> None:
        """Prepare the connection; nothing is sent yet."""
        self.state = "not started"
        self._recorder = recorder
        self._settings = settings
        self._plant_id = plant_id
        self._logger = get_component_logger(component="living", name="board", level=logging.INFO)
        self._client = mqtt.Client(callback_api_version=CallbackAPIVersion.VERSION2, protocol=mqtt.MQTTv311)
        if login:
            self._client.username_pw_set(*login)
        self._client.reconnect_delay_set(1, LONGEST_WAIT)
        self._client.on_connect = self._on_connect
        self._client.on_connect_fail = self._on_connect_fail
        self._client.on_subscribe = self._on_subscribe
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message

    def start(self) -> None:
        """Begin to listen. A broker that is away is no error: it is tried again and again."""
        self.state = "connecting"
        self._client.connect_async(self._settings.host, self._settings.port, KEEPALIVE)
        self._client.loop_start()

    def stop(self) -> None:
        """Disconnect."""
        self._client.disconnect()
        waiting = threading.Thread(target=self._client.loop_stop, daemon=True)  # it may hang in a name lookup
        waiting.start()
        waiting.join(STOP_SECONDS)
        self.state = "stopped"

    def _on_connect(self, client: mqtt.Client, userdata: object, flags: object, reason: Any, properties: object) -> None:  # noqa: ANN401
        if reason.is_failure:
            self._changed(f"refused by the broker: {reason}")
        else:
            client.subscribe(list(TOPICS))  # again after every reconnection, because the session starts afresh

    def _on_subscribe(self, client: mqtt.Client, userdata: object, mid: int, reasons: list[Any], properties: object) -> None:
        refused = [topic for (topic, _), reason in zip(TOPICS, reasons, strict=False) if reason.is_failure]
        self._changed(f"the broker refuses {', '.join(refused)}" if refused else "connected")

    def _on_connect_fail(self, client: mqtt.Client, userdata: object) -> None:
        self._changed(f"no broker at {self._settings.host}:{self._settings.port}")

    def _on_disconnect(self, client: mqtt.Client, userdata: object, flags: object, reason: object, properties: object) -> None:
        if not self.state.startswith("refused"):
            self._changed(f"connection lost: {reason}")

    def _on_message(self, client: mqtt.Client, userdata: object, message: mqtt.MQTTMessage) -> None:
        """Pass a message on. Nothing may escape from here, or the thread that listens would end."""
        try:
            if message.retain:
                return  # an old message that the broker kept: the board gives no times, so it would count as new
            if message.topic == "sensors":
                self._recorder.on_message(message.payload)
            elif message.topic == "shock":
                self._recorder.on_shock()
            elif message.topic == "start":
                client.publish("init", json.dumps({"plant_id": self._plant_id}), qos=1)
        except Exception:
            self._logger.exception("a message of the board could not be handled")

    def _changed(self, state: str) -> None:
        if state != self.state:
            self._logger.info("broker: %s", state)
        self.state = state
