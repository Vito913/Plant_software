"""
Unit tests for MQTT service functionality.
Tests the MQTT connection, message handling, and error conditions.
"""

import json
from unittest.mock import MagicMock, call, patch

import paho.mqtt.client as mqtt
import pytest

from src.database import Database, MQTTService
from src.errors import MQTTError


@pytest.fixture
def mock_database() -> MagicMock:
    """Create a mock Database instance for testing."""
    return MagicMock(spec=Database)


@pytest.fixture
def mock_client() -> MagicMock:
    """Create a mock MQTT client instance for testing."""
    return MagicMock(spec=mqtt.Client)


@pytest.fixture
def mqtt_service(mock_database: MagicMock) -> MQTTService:
    """
    Create an MQTTService instance with mocked dependencies for testing.

    Args:
        mock_database: Mocked database instance

    Returns:
        Configured MQTTService instance
    """
    return MQTTService(
        database=mock_database,
        plant_id=1,
        host="test_host",
        mqtt_port=1883,
        keepalive=60,
        verbose=False,
    )


@pytest.fixture
def connected_mqtt_service(mqtt_service: MQTTService) -> MQTTService:
    """
    Create an MQTTService that is already connected to a broker.

    Args:
        mqtt_service: Base MQTT service instance

    Returns:
        Connected MQTT service instance
    """
    mqtt_service.connected = True
    return mqtt_service


def test_mqtt_service_init(mqtt_service: MQTTService) -> None:
    """Test that the MQTT service is properly initialized with default values."""
    assert mqtt_service.host == "test_host"
    assert mqtt_service.mqtt_port == 1883
    assert mqtt_service.keepalive == 60
    assert mqtt_service.connected is False
    assert mqtt_service.plant_id == 1


def test_on_connect_success(mqtt_service: MQTTService) -> None:
    """Test successful connection to the MQTT broker."""
    client = MagicMock()
    flags = {"session present": 0}

    # Call with the correct parameters (matching signature in mqtt_manager.py)
    mqtt_service._on_connect(client, None, flags, 0, None)

    assert mqtt_service.connected is True
    client.subscribe.assert_called_once_with([("sensors", 1), ("start", 1), ("shock", 1)])


def test_on_connect_failure(mqtt_service: MQTTService) -> None:
    """Test handling of failed connection to the MQTT broker."""
    client = MagicMock()
    flags = {"session present": 0}

    # Call with the correct parameters and a non-zero result code
    mqtt_service._on_connect(client, None, flags, 1, None)

    assert mqtt_service.connected is False
    client.subscribe.assert_not_called()


def test_on_disconnect(connected_mqtt_service: MQTTService) -> None:
    """Test that a lost connection, reported by the real paho client, marks the service as disconnected."""
    connected_mqtt_service.client._do_on_disconnect(packet_from_broker=False, v1_rc=mqtt.MQTT_ERR_CONN_LOST)

    assert connected_mqtt_service.connected is False


def test_on_message_start(mqtt_service: MQTTService) -> None:
    """Test handling of 'start' messages."""
    client = MagicMock()
    msg = MagicMock()
    msg.topic = "start"
    msg.payload = b""

    # Patch the handle_start_message method
    with patch.object(mqtt_service, "handle_start_message") as mock_handle:
        mqtt_service._on_message(client, None, msg)
        mock_handle.assert_called_once_with(client)


def test_on_message_sensors(mqtt_service: MQTTService) -> None:
    """Test handling of 'sensors' messages."""
    client = MagicMock()
    msg = MagicMock()
    msg.topic = "sensors"
    msg.payload = b'{"temperature": 25.5, "humidity": 60.0}'

    # Patch the handle_sensor_message method
    with patch.object(mqtt_service, "handle_sensor_message") as mock_handle:
        mqtt_service._on_message(client, None, msg)
        mock_handle.assert_called_once_with(msg.payload)


def test_on_message_shock(mqtt_service: MQTTService) -> None:
    """Test handling of 'shock' messages."""
    client = MagicMock()
    msg = MagicMock()
    msg.topic = "shock"
    msg.payload = b""

    # Patch the handle_shock_message method
    with patch.object(mqtt_service, "handle_shock_message") as mock_handle:
        mqtt_service._on_message(client, None, msg)
        mock_handle.assert_called_once()


def test_on_message_unknown_topic(mqtt_service: MQTTService) -> None:
    """Test handling of messages with unknown topics."""
    client = MagicMock()
    msg = MagicMock()
    msg.topic = "unknown"
    msg.payload = b"data"

    with patch.object(mqtt_service.logger, "warning") as mock_warning:
        mqtt_service._on_message(client, None, msg)
        mock_warning.assert_called_once()


def test_on_message_exception(mqtt_service: MQTTService) -> None:
    """Test exception handling in the message processor."""
    client = MagicMock()
    msg = MagicMock()
    msg.topic = "sensors"
    msg.payload = b'{"temperature": 25.5, "humidity": 60.0}'

    # Make handle_sensor_message raise an exception
    with patch.object(mqtt_service, "handle_sensor_message", side_effect=Exception("Test error")):
        with pytest.raises(MQTTError) as excinfo:
            mqtt_service._on_message(client, None, msg)

        assert "Test error" in str(excinfo.value)
        assert excinfo.value.topic == "sensors"


def test_handle_start_message(mqtt_service: MQTTService) -> None:
    """Test sending init message when start message is received."""
    client = MagicMock()
    client.publish.return_value.rc = mqtt.MQTT_ERR_SUCCESS

    mqtt_service.handle_start_message(client)

    # Check the published message contains the plant_id
    client.publish.assert_called_once()
    args, kwargs = client.publish.call_args
    assert args[0] == "init"  # Topic
    assert json.loads(args[1])["plant_id"] == 1  # Plant ID in payload
    assert kwargs["qos"] == 1  # QoS level


def test_handle_start_message_publish_error(mqtt_service: MQTTService) -> None:
    """Test handling of publish errors when sending init message."""
    client = MagicMock()
    client.publish.return_value.rc = mqtt.MQTT_ERR_NO_CONN  # Simulate connection error

    with pytest.raises(MQTTError) as excinfo:
        mqtt_service.handle_start_message(client)

    assert "Failed to publish" in str(excinfo.value)
    assert excinfo.value.topic == "init"


def test_handle_sensor_message_valid(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    """Test processing of valid sensor data."""
    # Mock get_sensor_id to return a sensor ID and SensorConfig with test ranges in a single with statement
    with (
        patch("src.database.mqtt_manager.get_sensor_id", return_value=1),
        patch("src.database.mqtt_manager.SensorConfig") as mock_sensor_config,
    ):
        mock_sensor_config.return_value.ranges = {"temperature": (0.0, 50.0), "humidity": (0.0, 100.0), "shock": (0.0, 1.0)}

        # Create test sensor payload
        payload = json.dumps({"temperature": 25.5, "humidity": 60.0}).encode("utf-8")

        mqtt_service.handle_sensor_message(payload)

        # Check that database insert was called for each sensor value
        assert mock_database.insert_data.call_count == 2
        calls = [
            call(table="reading", data={"sensor_id": 1, "value": 25.5, "status": "normal"}, return_id=True),
            call(table="reading", data={"sensor_id": 1, "value": 60.0, "status": "normal"}, return_id=True),
        ]
        mock_database.insert_data.assert_has_calls(calls, any_order=True)


def test_handle_sensor_message_out_of_range(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    """Test handling of out-of-range sensor values."""
    # Mock get_sensor_id and SensorConfig with test ranges
    with (
        patch("src.database.mqtt_manager.get_sensor_id", return_value=1),
        patch("src.database.mqtt_manager.SensorConfig") as mock_sensor_config,
    ):
        mock_sensor_config.return_value.ranges = {"temperature": (0.0, 40.0), "humidity": (0.0, 100.0), "shock": (0.0, 1.0)}

        # Create test sensor payload with out-of-range temperature
        payload = json.dumps({"temperature": 45.5, "humidity": 60.0}).encode("utf-8")
        mqtt_service.handle_sensor_message(payload)

        # Check that out-of-range value is properly marked
        calls = mock_database.insert_data.call_args_list
        for call_obj in calls:
            _, kwargs = call_obj
            data = kwargs["data"]
            if data["value"] == 45.5:
                assert data["status"] == "out_of_range"
                assert "outside valid range" in data["comment"]
            else:
                assert data["status"] == "normal"
                assert "comment" not in data


def test_handle_sensor_message_invalid_json(mqtt_service: MQTTService) -> None:
    """Test handling of invalid JSON payloads."""
    payload = b"invalid json"

    with pytest.raises(MQTTError) as excinfo:
        mqtt_service.handle_sensor_message(payload)

    assert "Invalid sensor data format" in str(excinfo.value)
    assert excinfo.value.topic == "sensors"


def test_handle_sensor_message_missing_values(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    """Test handling of messages with missing sensor values."""
    # Mock get_sensor_id to return a sensor ID
    with (
        patch("src.database.mqtt_manager.get_sensor_id", return_value=1),
        patch("src.database.mqtt_manager.SensorConfig") as mock_sensor_config,
    ):
        mock_sensor_config.return_value.ranges = {
            "temperature": (0.0, 40.0),
            "humidity": (0.0, 100.0),
            "light": (0.0, 1000.0),
            "shock": (0.0, 1.0),
        }

        mock_database.insert_data.return_value = 7

        # Create test sensor payload with missing temperature
        payload = json.dumps({"humidity": 60.0, "light_lux": 800.0}).encode("utf-8")

        with patch.object(mqtt_service.logger, "warning") as mock_warning:
            mqtt_service.handle_sensor_message(payload)

            # Verify warning was logged for missing temperature
            mock_warning.assert_any_call("Missing value for sensor type: %s", "temperature")

            # The other sensors are still stored, and light also gets a details row linked to its reading
            assert mock_database.insert_data.call_args_list == [
                call(table="reading", data={"sensor_id": 1, "value": 60.0, "status": "normal"}, return_id=True),
                call(table="reading", data={"sensor_id": 1, "value": 800.0, "status": "normal"}, return_id=True),
                call(
                    table="reading_details",
                    data={"reading_id": 7, "metadata": json.dumps({"light_lux": 800.0})},
                    return_id=False,
                ),
            ]


def test_handle_shock_message(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    """Test handling of shock detection messages."""
    # Mock get_sensor_id to return a shock sensor ID
    with patch("src.database.mqtt_manager.get_sensor_id", return_value=2):
        mqtt_service.handle_shock_message()

        # Verify that a shock reading was recorded
        mock_database.insert_data.assert_called_once_with(table="reading", data={"sensor_id": 2, "value": 1.0}, return_id=False)


def test_handle_shock_message_unknown_sensor(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    """Test that a shock without a registered sensor is not stored."""
    with patch("src.database.mqtt_manager.get_sensor_id", return_value=None):
        mqtt_service.handle_shock_message()

    mock_database.insert_data.assert_not_called()


def test_handle_sensor_message_unknown_sensor(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    """Test that a reading without a registered sensor is not stored."""
    with patch("src.database.mqtt_manager.get_sensor_id", return_value=None):
        mqtt_service.handle_sensor_message(b'{"temperature": 25.5}')

    mock_database.insert_data.assert_not_called()
