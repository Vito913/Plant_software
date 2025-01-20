import json
import pytest
from unittest.mock import MagicMock, patch
from database import DatabasePool, MQTTService

@pytest.fixture
def mock_database() -> MagicMock:
    return MagicMock(spec=DatabasePool)

@pytest.fixture
def mqtt_service(mock_database: MagicMock) -> MQTTService:
    service = MQTTService(database=mock_database)
    return service

def test_mqtt_service_init(mqtt_service: MQTTService) -> None:
    assert mqtt_service.host == "mqtt"
    assert mqtt_service.mqtt_port == 1883
    assert mqtt_service.keepalive == 60
    assert mqtt_service.connected is False
    
def test_on_connect_success(mqtt_service: MQTTService) -> None:
    client = MagicMock()
    mqtt_service.on_connect(client, None, None, 0)
    assert mqtt_service.connected is True
    client.subscribe.assert_called_once_with([("sensors", 1), ("start", 1), ("shock", 1)])

def test_on_connect_failure(mqtt_service: MQTTService) -> None:
    client = MagicMock()
    mqtt_service.on_connect(client, None, None, 1)
    assert mqtt_service.connected is False

def test_on_disconnect(mqtt_service: MQTTService) -> None:
    client = MagicMock()
    mqtt_service.on_disconnect(client, None, 1)
    assert mqtt_service.connected is False

def test_handle_start_message(mqtt_service: MQTTService) -> None:
    client = MagicMock()
    client.publish.return_value.rc = 0
    mqtt_service.handle_start_message(client)
    client.publish.assert_called_once()

def test_handle_sensor_message(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    test_payload = {
        "light_lux": 100,
        "light_status": "good",
        "light_rgb": {"red": 1, "green": 2, "blue": 3, "clear": 4},
        "color_temperature": 5000,
        "dominant_color": "red",
        "humidity": 50,
        "temperature": 25,
        "soil_moisture": 75
    }
    
    mock_database.execute_query.return_value = [{"sensor_id": 1}]
    
    mqtt_service.handle_sensor_message(payload=json.dumps(test_payload).encode())
    
    # Verify database interactions
    assert mock_database.insert_data.call_count >= 8  # One call for each sensor type

def test_handle_shock_message(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    mock_database.execute_query.return_value = [{"sensor_id": 1}]
    mqtt_service.handle_shock_message()
    mock_database.insert_data.assert_called_once()

def test_get_sensor_id_success(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    mock_database.execute_query.return_value = [{"sensor_id": 1}]
    sensor_id: int = mqtt_service.get_sensor_id(sensor_type="temperature", plant_id=1)
    assert sensor_id == 1

def test_get_sensor_id_failure(mqtt_service: MQTTService, mock_database: MagicMock) -> None:
    mock_database.execute_query.return_value = []
    with pytest.raises(ValueError):
        mqtt_service.get_sensor_id("invalid_sensor", 1)

@patch('socket.gethostbyname')
def test_start_service(mock_gethostbyname: MagicMock, mqtt_service: MQTTService) -> None:
    mock_gethostbyname.return_value = "127.0.0.1"
    mqtt_service.client = MagicMock()
    mqtt_service.connected = True
    mqtt_service.start()
    mqtt_service.client.connect.assert_called_once()
    mqtt_service.client.loop_start.assert_called_once()

def test_stop_service(mqtt_service: MQTTService) -> None:
    mqtt_service.client = MagicMock()
    mqtt_service.stop()
    mqtt_service.client.loop_stop.assert_called_once()
    mqtt_service.client.disconnect.assert_called_once()