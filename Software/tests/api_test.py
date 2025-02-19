import json
import pytest
from dataclasses import asdict
from unittest.mock import MagicMock
from flask import Flask
from helpers.agent_helpers import get_agent_capabilities
from frontend.api import setup_routes
from used_types import AgentType

# from plant_monitoring.flags_types import Flags
from plant_monitoring import PlantSystemManager


@pytest.fixture
def app():
    app = Flask(__name__)
    plant_manager = MagicMock(spec=PlantSystemManager)
    setup_routes(plant_manager=plant_manager, app=app)
    return app, plant_manager


@pytest.fixture
def client(app):
    app, _ = app
    return app.test_client()


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "healthy"}


def test_chat_missing_agent_id(client):
    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Agent ID is required"}


def test_chat_missing_message(client):
    response = client.post("/chat", json={"agent_id": 1})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Message is required"}


def test_chat_invalid_agent(client, app):
    _, plant_manager = app
    plant_manager.get_plant_system.return_value = None
    response = client.post("/chat", json={"agent_id": 1, "message": "Hello"})
    assert response.status_code == 404
    assert response.get_json() == {
        "error": "No plant system found for the given Agent ID"
    }


def test_chat_success(client, app):
    _, plant_manager = app
    plant_system_mock = MagicMock()
    plant_system_mock.shared_queue = MagicMock()
    plant_system_mock.process_messages.return_value = "Hi there!"
    plant_manager.get_plant_system.return_value = plant_system_mock

    response = client.post("/chat", json={"agent_id": 1, "message": "Hello"})
    assert response.status_code == 200
    assert response.get_json() == {"response": "Hi there!"}
    plant_system_mock.shared_queue.put.assert_called_once()


def test_get_chat_history_missing_agent_id(client):
    response = client.get("/chat/history")
    assert response.status_code == 400
    assert response.get_json() == {"error": "Agent ID is required"}


def test_get_chat_history_success(client, app):
    _, plant_manager = app
    plant_system_mock = MagicMock()
    db_mock = MagicMock()
    db_mock.execute_query.return_value = [
        {
            "chat_history": json.dumps(
                [
                    {
                        "chat_id": 1,
                        "message_type": "user",
                        "content": "Hello",
                        "timestamp": "2023-01-01T00:00:00",
                        "emotionality": None,
                    }
                ]
            )
        }
    ]
    plant_system_mock.db = db_mock
    plant_manager.get_plant_system.return_value = plant_system_mock

    response = client.get("/chat/history?agent_id=1")
    assert response.status_code == 200
    assert response.get_json() == {
        "data": [
            {
                "chat_id": 1,
                "message_type": "user",
                "content": "Hello",
                "timestamp": "2023-01-01T00:00:00",
                "emotionality": None,
            }
        ]
    }


def test_get_sensor_data_missing_agent_id(client):
    response = client.get("/sensor/data")
    assert response.status_code == 400
    assert response.get_json() == {"error": "Agent ID is required"}


def test_get_sensor_data_success(client, app):
    _, plant_manager = app
    plant_system_mock = MagicMock()
    db_mock = MagicMock()
    db_mock.execute_query.return_value = [
        {
            "sensor_type": "temperature",
            "value": 25.0,
            "timestamp": MagicMock(isoformat=lambda: "2023-01-01T00:00:00"),
            "comment": None,
        },
        {
            "sensor_type": "humidity",
            "value": 60.0,
            "timestamp": MagicMock(isoformat=lambda: "2023-01-01T00:05:00"),
            "comment": None,
        },
    ]
    plant_system_mock.db = db_mock
    plant_manager.get_plant_system.return_value = plant_system_mock

    response = client.get("/sensor/data?agent_id=1")
    assert response.status_code == 200
    assert response.get_json() == {
        "data": {
            "temperature": [
                {"value": 25.0, "timestamp": "2023-01-01T00:00:00", "comment": None}
            ],
            "humidity": [
                {"value": 60.0, "timestamp": "2023-01-01T00:05:00", "comment": None}
            ],
        }
    }


def test_get_plant_info_all(client, app):
    _, plant_manager = app
    plant_system_mock = MagicMock()
    plant_system_mock.agent_id = 1
    plant_system_mock.agent = MagicMock()
    plant_system_mock.agent.plant_type = "Test Plant"
    plant_system_mock.capabilities = get_agent_capabilities(
        agent_type=AgentType.COMPLEX
    )
    plant_manager.plant_systems = {1: plant_system_mock}

    response = client.get("/plant/info")
    assert response.status_code == 200
    assert response.get_json() == {
        "plants": [
            {
                "agent_id": 1,
                "plant_type": "Test Plant",
                "agent_type": AgentType.COMPLEX,
                "capabilities": asdict(plant_system_mock.capabilities),
            }
        ]
    }
    plant_manager.get_plant_system.assert_not_called()


def test_get_plant_info_missing_agent(client, app):
    _, plant_manager = app
    plant_manager.get_plant_system.return_value = None
    response = client.get("/plant/info?agent_id=1")
    assert response.status_code == 404
    assert response.get_json() == {
        "error": "No plant system found for the given Agent ID"
    }
