"""Tests for the HTTP routes, run against a real PlantSystemManager holding fake plant systems."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

from flask import Flask
from flask.testing import FlaskClient
import pytest

from src.api.api import setup_routes
from src.database import Database
from src.errors import AgentRuntimeError, ChromaError, DatabaseError
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import AgentType, FlagList


@pytest.fixture
def plant_system() -> MagicMock:
    """A plant system whose agent and database are fakes."""
    system = MagicMock(spec=PlantMonitoringSystem, agent=MagicMock(), shared_queue=MagicMock())
    system.agent.profile = SimpleNamespace(agent_id=1, agent_type=AgentType.COMPLEX, plant_type="Test Plant")
    system.agent.plant_type = "Test Plant"
    system.db = MagicMock(spec=Database, logger=MagicMock())
    return system


@pytest.fixture
def plant_manager(plant_system: MagicMock) -> PlantSystemManager:
    manager = PlantSystemManager(verbose=False)
    manager.add_plant_system(plant_system)
    return manager


@pytest.fixture
def client(plant_manager: PlantSystemManager) -> FlaskClient:
    app = Flask(__name__)
    setup_routes(plant_manager=plant_manager, app=app, logger_level=20)
    return app.test_client()


def test_health_check(client: FlaskClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_chat_missing_agent_id(client: FlaskClient) -> None:
    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Agent ID is required"}


def test_chat_missing_message(client: FlaskClient) -> None:
    response = client.post("/chat", json={"agent_id": 1})
    assert response.status_code == 500
    assert response.get_json() == {"error": "Message is required"}


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({"agent_id": "abc", "message": "Hello"}, "Agent ID must be an integer"),
        ({"agent_id": 1, "message": ""}, "Message cannot be empty"),
        ([], "Invalid request format"),
    ],
)
def test_chat_rejects_bad_input(client: FlaskClient, plant_system: MagicMock, body: object, error: str) -> None:
    response = client.post("/chat", json=body)
    assert response.status_code == 400
    assert response.get_json() == {"error": error}
    plant_system.answer.assert_not_called()


def test_chat_invalid_agent(client: FlaskClient) -> None:
    response = client.post("/chat", json={"agent_id": 99, "message": "Hello"})
    assert response.status_code == 404
    assert response.get_json() == {"error": "No plant system found for the given Agent ID"}


def test_chat_success(client: FlaskClient, plant_system: MagicMock) -> None:
    plant_system.answer.return_value = "Hi there!"

    response = client.post("/chat", json={"agent_id": 1, "message": "Hello"})

    assert response.status_code == 200
    assert response.get_json() == {"response": "Hi there!"}
    plant_system.answer.assert_called_once_with(
        FlagList(["hi"], message="Hello"),
        save_to_file=True,
        run_id=AgentType.COMPLEX,
    )
    plant_system.shared_queue.put.assert_not_called()


def test_chat_when_system_is_stopped(client: FlaskClient, plant_system: MagicMock) -> None:
    plant_system.answer.return_value = None
    response = client.post("/chat", json={"agent_id": 1, "message": "Hello"})
    assert response.status_code == 503
    assert response.get_json() == {"error": "The plant system is not running"}


@pytest.mark.parametrize(
    "error",
    [
        AgentRuntimeError(operation="reasoning", message=RuntimeError("secret detail")),
        ChromaError("secret detail"),
        DatabaseError("secret detail"),
        ValueError("secret detail"),
        KeyError("secret detail"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_chat_failure_hides_details(client: FlaskClient, plant_system: MagicMock, error: Exception) -> None:
    plant_system.answer.side_effect = error
    response = client.post("/chat", json={"agent_id": 1, "message": "Hello"})
    assert response.status_code == 500
    assert response.get_json() == {"error": "The plant could not answer this message"}


def test_chat_rejects_a_body_that_is_not_json(client: FlaskClient, plant_system: MagicMock) -> None:
    assert client.post("/chat", data="Hello").status_code == 415
    plant_system.answer.assert_not_called()


def test_get_chat_history_without_agent_id_uses_agent_one(client: FlaskClient, plant_system: MagicMock) -> None:
    plant_system.db.execute_query.return_value = []

    response = client.get("/chat/history")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "data": []}
    assert plant_system.db.execute_query.call_args.args[1] == (1,)


def test_get_chat_history_invalid_agent_id(client: FlaskClient) -> None:
    response = client.get("/chat/history?agent_id=abc")
    assert response.status_code == 400
    assert response.get_json() == {"error": "Agent ID must be an integer"}


def test_get_chat_history_unknown_agent(client: FlaskClient) -> None:
    response = client.get("/chat/history?agent_id=99")
    assert response.status_code == 404
    assert "99" in response.get_json()["error"]


def test_get_chat_history_success(client: FlaskClient, plant_system: MagicMock) -> None:
    plant_system.db.execute_query.return_value = [
        {
            "chat_id": 1,
            "agent_id": 1,
            "message_type": "human",
            "content": "Hello",
            "timestamp": datetime(2023, 1, 1, tzinfo=UTC),
            "emotionality": '{"pleasure": 0.5}',
            "summary": 0,
            "interaction_time": None,
            "pre_emotionality": None,
            "tools_used": None,
        },
    ]

    response = client.get("/chat/history?agent_id=1")

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "ok",
        "data": [
            {
                "chat_id": 1,
                "agent_id": 1,
                "message_type": "human",
                "content": "Hello",
                "timestamp": "2023-01-01T00:00:00+00:00",
                "emotionality": {"pleasure": 0.5},
                "summary": 0,
            },
        ],
    }


def test_get_sensor_data_missing_agent_id(client: FlaskClient) -> None:
    response = client.get("/sensor/data")
    assert response.status_code == 400
    assert response.get_json() == {"error": "Agent ID is required"}


def test_get_sensor_data_unknown_agent(client: FlaskClient) -> None:
    response = client.get("/sensor/data?agent_id=99")
    assert response.status_code == 404
    assert response.get_json() == {"error": "No agent with provided agent_id"}


def test_get_sensor_data_success(client: FlaskClient, plant_system: MagicMock) -> None:
    plant_system.db.execute_query.return_value = [
        {"sensor_id": 1, "sensor_type": "temperature", "value": 25.0, "timestamp": datetime(2023, 1, 1, tzinfo=UTC)},
        {"sensor_id": 2, "sensor_type": "humidity", "value": 60.0, "timestamp": datetime(2023, 1, 1, tzinfo=UTC)},
        {"sensor_id": 3, "sensor_type": "light", "value": None, "timestamp": None},
    ]

    response = client.get("/sensor/data?agent_id=1")

    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"
    readings = [(row["sensor_id"], row["sensor_type"], row["value"]) for row in body["data"]]
    assert readings == [(1, "temperature", 25.0), (2, "humidity", 60.0)]
    assert {row["timestamp"] for row in body["data"]} == {"2023-01-01T00:00:00+00:00"}


def test_get_plant_info_all(client: FlaskClient) -> None:
    response = client.get("/plant/info")
    assert response.status_code == 200
    assert response.get_json() == [{"agent_id": 1, "plant_type": "Test Plant", "agent_type": AgentType.COMPLEX.value}]


def test_get_plant_info_one(client: FlaskClient) -> None:
    response = client.get("/plant/info?agent_id=1")
    assert response.status_code == 200
    assert response.get_json() == {"plant_type": "Test Plant", "agent_type": AgentType.COMPLEX.value}


def test_get_plant_info_missing_agent(client: FlaskClient) -> None:
    response = client.get("/plant/info?agent_id=99")
    assert response.status_code == 404
    assert response.get_json() == {"error": "No plant system found for the given Agent ID"}


def test_get_plant_info_without_systems(client: FlaskClient, plant_manager: PlantSystemManager) -> None:
    plant_manager.plant_systems.clear()
    response = client.get("/plant/info")
    assert response.status_code == 404
    assert response.get_json() == {"error": "No plant systems available"}
