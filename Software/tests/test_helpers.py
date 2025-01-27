import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime
from database import Database
from plant_monitoring.plant_monitoring_system import PlantMonitoringSystem
from plant_monitoring.plant_system_manager import PlantSystemManager
from helpers.time_helpers import get_time, get_time_of_day, get_formatted_time
from helpers.initialization_helper import (
    initialize_main,
    initialize_database,
    initialize_mqtt,
    initialize_emotion_pipeline,
    get_config
)

@pytest.fixture
def mock_plant_system():
    system = MagicMock(spec=PlantMonitoringSystem)
    system.agent_id = 1
    return system

@pytest.fixture
def mock_db():
    return MagicMock(spec=Database)

def test_plant_system_manager(mock_plant_system):
    manager = PlantSystemManager()
    manager.add_plant_system(mock_plant_system)
    assert 1 in manager.plant_systems
    assert manager.plant_systems[1] == mock_plant_system

def test_get_time():
    time = get_time()
    assert isinstance(time, datetime)

def test_get_formatted_time():
    formatted = get_formatted_time()
    assert isinstance(formatted, str)
    # Test format YYYY-MM-DD HH:MM:SS
    assert len(formatted) == 19

@patch('helpers.time_helpers.get_time')
def test_get_time_of_day(mock_time):
    test_times = [
        (8, "morning"),
        (14, "afternoon"),
        (19, "evening"),
        (23, "night"),
        (3, "night")
    ]
    
    for hour, expected in test_times:
        mock_time.return_value = datetime(2024, 1, 1, hour)
        assert get_time_of_day() == expected

@patch('helpers.initialization_helper.Database')
def test_initialize_database(mock_db_pool):
    mock_db_instance = MagicMock()
    mock_db_pool.get_instance.return_value = mock_db_instance
    
    db = initialize_database()
    assert db == mock_db_instance
    mock_db_pool.get_instance.assert_called()

@patch('helpers.initialization_helper.MQTTService')
def test_initialize_mqtt(mock_mqtt_service, mock_db):
    mqtt = initialize_mqtt(mock_db)
    mock_mqtt_service.assert_called_once_with(mock_db)
    assert mqtt == mock_mqtt_service.return_value


@patch('helpers.initialization_helper.pipeline')
def test_initialize_emotion_pipeline(mock_pipeline):
    pipeline = initialize_emotion_pipeline()
    mock_pipeline.assert_called_once_with(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base"
    )
    assert pipeline == mock_pipeline.return_value

