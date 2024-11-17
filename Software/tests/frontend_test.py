import pytest
from unittest.mock import patch, Mock
import requests
from datetime import datetime

# Mock data
mock_plants = [
    {
        "agent_id": 1,
        "plant_type": "Basil",
        "capabilities": {"water": True, "light": True, "temperature": True},
        "status": "healthy",
        "moisture_level": 75
    },
    {
        "agent_id": 2,
        "plant_type": "Mint",
        "capabilities": {"water": True, "light": False, "temperature": True},
        "status": "needs_water",
        "moisture_level": 30
    },
    {
        "agent_id": 3,
        "plant_type": "Oregano",
        "capabilities": {"water": True, "light": True, "temperature": False},
        "status": "healthy",
        "moisture_level": 60
    }
]

mock_chat_responses = {
    "normal": {
        "status": "complete",
        "response": "Hello, how can I help you?"
    },
    "water_advice": {
        "status": "complete",
        "response": "Your plant needs watering. The soil moisture is low.",
        "action_required": "water",
        "moisture_level": 30
    },
    "error": {
        "status": "error",
        "error": "Service temporarily unavailable"
    }
}

@pytest.fixture
def app_test():
    return Mock()

@pytest.fixture
def mock_session_state():
    return {"plant_messages": {}}

@patch("requests.get")
def test_get_available_plants_success(mock_get, app_test):
    mock_get.return_value.json.return_value = {"plants": mock_plants}
    mock_get.return_value.raise_for_status = lambda: None
    
    plants = app_test.run("get_available_plants")
    assert len(plants) == 3
    assert all(key in plants[0] for key in ["agent_id", "plant_type", "capabilities", "status"])
    assert plants[0]["moisture_level"] == 75
    assert plants[1]["status"] == "needs_water"

@patch("requests.get")
def test_get_plant_by_id(mock_get, app_test):
    mock_get.return_value.json.return_value = {"plants": mock_plants}
    mock_get.return_value.raise_for_status = lambda: None
    
    plant = app_test.run("get_plant_by_id", 2)
    assert plant["agent_id"] == 2
    assert plant["plant_type"] == "Mint"

@patch("requests.get")
def test_get_plant_capabilities(mock_get, app_test):
    mock_get.return_value.json.return_value = {"plants": mock_plants}
    mock_get.return_value.raise_for_status = lambda: None
    
    plant = app_test.run("get_plant_by_id", 1)
    assert all(cap in plant["capabilities"] for cap in ["water", "light", "temperature"])
    assert plant["capabilities"]["water"] is True

@patch("requests.post")
def test_send_message_moisture_alert(mock_post, app_test, mock_session_state):
    mock_post.return_value.json.return_value = {
        "status": "complete",
        "response": "Alert: Moisture level critical",
        "moisture_level": 20
    }
    mock_post.return_value.raise_for_status = lambda: None
    
    response = app_test.run("send_message", "Check moisture", 2, session_state=mock_session_state)
    assert "moisture level critical" in response.lower()

@patch("requests.post")
def test_send_message_with_timestamp(mock_post, app_test, mock_session_state):
    mock_post.return_value.json.return_value = mock_chat_responses["normal"]
    mock_post.return_value.raise_for_status = lambda: None
    
    before = datetime.now()
    app_test.run("send_message", "Hello", 1, session_state=mock_session_state)
    after = datetime.now()
    
    message = mock_session_state["plant_messages"][1][0]
    assert "timestamp" in message
    timestamp = datetime.fromisoformat(message["timestamp"].replace('Z', '+00:00'))
    assert before <= timestamp <= after

@patch("requests.get")
def test_filter_plants_by_capability(mock_get, app_test):
    mock_get.return_value.json.return_value = {"plants": mock_plants}
    mock_get.return_value.raise_for_status = lambda: None
    
    plants = app_test.run("get_available_plants", capability="temperature")
    assert len(plants) == 2
    assert all(plant["capabilities"].get("temperature") for plant in plants)

@patch("requests.get")
def test_get_plants_sort_by_moisture(mock_get, app_test):
    mock_get.return_value.json.return_value = {"plants": mock_plants}
    mock_get.return_value.raise_for_status = lambda: None
    
    plants = app_test.run("get_available_plants", sort="moisture_level")
    assert plants[0]["moisture_level"] <= plants[-1]["moisture_level"]

@patch("requests.post")
def test_send_message_invalid_plant_id(mock_post, app_test, mock_session_state):
    mock_post.side_effect = requests.exceptions.HTTPError("Plant not found")
    
    response = app_test.run("send_message", "Hello", 999, session_state=mock_session_state)
    assert "error" in response.lower()
    assert 999 not in mock_session_state["plant_messages"]

def test_session_state_isolation(app_test):
    state1 = {"plant_messages": {}}
    state2 = {"plant_messages": {}}
    
    app_test.run("initialize_session_state", session_state=state1)
    app_test.run("initialize_session_state", session_state=state2)
    
    state1["plant_messages"][1] = [{"role": "user", "content": "Test"}]
    assert 1 not in state2["plant_messages"]

@patch("requests.get")
def test_main_flow(mock_get, app_test):
    mock_get.return_value.json.return_value = {"plants": mock_plants}
    mock_get.return_value.raise_for_status = lambda: None
    
    app_test.run("main")
    mock_get.assert_called_once()

@patch("requests.get")
def test_main_error_handling(mock_get, app_test):
    mock_get.side_effect = requests.exceptions.RequestException
    app_test.run("main")
    mock_get.assert_called_once()