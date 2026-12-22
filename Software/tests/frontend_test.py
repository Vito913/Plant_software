"""Tests for the Streamlit chat window, with requests and streamlit mocked."""

from collections.abc import Iterator
import csv
import io
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.database import Database, get_all_sensor_information
from src.frontend import chatwindow
from src.frontend.chatwindow import API_ENDPOINT, PlantChatUI

PLANTS = [
    {"agent_id": 1, "plant_type": "Basil", "agent_type": "complex"},
    {"agent_id": 2, "plant_type": "Mint", "agent_type": "basic"},
]


class SessionState(SimpleNamespace):
    """Stand-in for st.session_state: attributes that can also be tested with `in`."""

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)


@pytest.fixture
def st() -> Iterator[MagicMock]:
    """Replace streamlit with a mock where no button is pressed and the first plant is selected."""
    chatwindow._fetch_available_plants.clear()
    with patch.object(chatwindow, "st") as mock:
        mock.session_state = SessionState()
        mock.sidebar.selectbox.side_effect = lambda _label, options: options[0]
        mock.button.return_value = False
        mock.chat_input.return_value = None
        yield mock
    chatwindow._fetch_available_plants.clear()


@pytest.fixture
def http() -> Iterator[MagicMock]:
    """Replace requests.get and requests.post, keeping the real exception classes."""
    mock = MagicMock()
    with patch.object(requests, "get", mock.get), patch.object(requests, "post", mock.post):
        yield mock


@pytest.fixture
def ui(st: MagicMock) -> PlantChatUI:
    chat = PlantChatUI()
    st.reset_mock()
    return chat


def read_csv(text: str | None) -> list[dict[str, str]]:
    assert text is not None
    return list(csv.DictReader(io.StringIO(text)))


# ---------- session state ----------


def test_session_state_defaults(st: MagicMock) -> None:
    PlantChatUI()
    assert vars(st.session_state) == {"plant_messages": {}, "selected_agent_id": None}


def test_session_state_survives_rerun(st: MagicMock) -> None:
    messages = {1: [{"role": "user", "content": "Test"}]}
    st.session_state = SessionState(plant_messages=messages, selected_agent_id=1)
    PlantChatUI()
    assert vars(st.session_state) == {"plant_messages": messages, "selected_agent_id": 1}


# ---------- available plants ----------


def test_get_available_plants_success(ui: PlantChatUI, http: MagicMock) -> None:
    http.get.return_value.json.return_value = PLANTS
    assert ui.get_available_plants() == PLANTS
    http.get.assert_called_once_with(f"{API_ENDPOINT}plant/info", timeout=30)


def test_get_available_plants_drops_incomplete_entries(ui: PlantChatUI, http: MagicMock) -> None:
    http.get.return_value.json.return_value = [PLANTS[0], {"agent_id": 3}, "not a plant"]
    assert ui.get_available_plants() == [PLANTS[0]]


@pytest.mark.parametrize(
    ("body", "expected"),
    [(PLANTS[0], [PLANTS[0]]), ({"error": "No plant systems available"}, []), ("text", []), ([], [])],
)
def test_get_available_plants_other_bodies(ui: PlantChatUI, http: MagicMock, body: object, expected: list) -> None:
    http.get.return_value.json.return_value = body
    assert ui.get_available_plants() == expected


@pytest.mark.parametrize("failure", ["connection", "status", "json"])
def test_get_available_plants_failure(ui: PlantChatUI, http: MagicMock, st: MagicMock, failure: str) -> None:
    if failure == "connection":
        http.get.side_effect = requests.ConnectionError("down")
    elif failure == "status":
        http.get.return_value.raise_for_status.side_effect = requests.HTTPError("500")
    else:
        http.get.return_value.json.side_effect = ValueError("not JSON")

    assert ui.get_available_plants() == []
    st.error.assert_called_once()


def test_get_available_plants_recovers_after_failure(ui: PlantChatUI, http: MagicMock) -> None:
    http.get.side_effect = requests.ConnectionError("API still starting")
    assert ui.get_available_plants() == []

    http.get.side_effect = None
    http.get.return_value.json.return_value = PLANTS
    assert ui.get_available_plants() == PLANTS


def test_get_available_plants_is_cached_once_it_works(ui: PlantChatUI, http: MagicMock) -> None:
    http.get.return_value.json.return_value = PLANTS
    assert ui.get_available_plants() == ui.get_available_plants() == PLANTS
    http.get.assert_called_once()


# ---------- chat ----------


def test_send_message(ui: PlantChatUI, http: MagicMock, st: MagicMock) -> None:
    http.post.return_value.json.return_value = {"response": "I am thirsty."}

    assert ui.send_message("How are you?", 2) == "I am thirsty."

    http.post.assert_called_once_with(f"{API_ENDPOINT}chat", json={"agent_id": 2, "message": "How are you?"}, timeout=120)
    assert st.session_state.plant_messages == {
        2: [{"role": "user", "content": "How are you?"}, {"role": "assistant", "content": "I am thirsty."}],
    }
    st.error.assert_not_called()


@pytest.mark.parametrize("error", [requests.HTTPError("Plant not found"), requests.Timeout("slow")])
def test_send_message_failure(ui: PlantChatUI, http: MagicMock, st: MagicMock, error: Exception) -> None:
    http.post.return_value.raise_for_status.side_effect = error
    assert ui.send_message("Hello", 999) is None
    st.error.assert_called_once()
    assert st.session_state.plant_messages[999] == [{"role": "user", "content": "Hello"}]


def test_send_message_without_reply(ui: PlantChatUI, http: MagicMock, st: MagicMock) -> None:
    http.post.return_value.json.return_value = {"status": "processing"}
    assert ui.send_message("Hello", 1) is None
    st.error.assert_called_once()


# ---------- downloads ----------


@pytest.mark.parametrize("method", ["download_chat_history", "download_sensor_data"])
def test_download_needs_selected_plant(ui: PlantChatUI, http: MagicMock, st: MagicMock, method: str) -> None:
    assert getattr(ui, method)() is None
    st.error.assert_called_once_with("No plant selected")
    http.get.assert_not_called()


@pytest.mark.parametrize("method", ["download_chat_history", "download_sensor_data"])
def test_download_without_data_or_connection(ui: PlantChatUI, http: MagicMock, st: MagicMock, method: str) -> None:
    st.session_state.selected_agent_id = 1
    http.get.return_value.json.return_value = {"status": "ok", "data": []}
    assert getattr(ui, method)() is None
    st.sidebar.warning.assert_called_once()

    http.get.side_effect = requests.ConnectionError("down")
    assert getattr(ui, method)() is None
    st.sidebar.error.assert_called_once()


def test_download_chat_history(ui: PlantChatUI, http: MagicMock, st: MagicMock) -> None:
    st.session_state.selected_agent_id = 1
    http.get.return_value.json.return_value = {
        "data": [
            {"content": "second", "timestamp": "2024-01-01T10:00:00", "emotionality": {"pleasure": 0.5}},
            {"content": "first", "timestamp": "2024-01-01T09:00:00", "emotionality": None},
        ],
    }

    rows = read_csv(ui.download_chat_history())

    assert http.get.call_args.args == (f"{API_ENDPOINT}chat/history",)
    assert http.get.call_args.kwargs["params"] == {"agent_id": 1}
    assert [row["content"] for row in rows] == ["first", "second"]
    assert rows[1]["emotionality_pleasure"] == "0.5"


def test_download_sensor_data(ui: PlantChatUI, http: MagicMock, st: MagicMock) -> None:
    st.session_state.selected_agent_id = 1
    http.get.return_value.json.return_value = {
        "data": [
            {"sensor_type": "temperature", "value": 21.0, "timestamp": "2024-01-01T09:00:00"},
            {"sensor_type": "humidity", "value": 60.0, "timestamp": "2024-01-01T09:00:00"},
        ],
    }

    (row,) = read_csv(ui.download_sensor_data())

    assert http.get.call_args.args == (f"{API_ENDPOINT}sensor/data",)
    assert (row["temperature"], row["humidity"]) == ("21.0", "60.0")


def test_download_sensor_data_accepts_api_rows(ui: PlantChatUI, http: MagicMock, st: MagicMock) -> None:
    """The rows the API really sends must be downloadable."""
    db = MagicMock(spec=Database, logger=MagicMock())
    db.execute_query.return_value = [
        {"sensor_id": 1, "sensor_type": "temperature", "value": 21.0, "timestamp": "2024-01-01T09:00:00"},
    ]
    st.session_state.selected_agent_id = 1
    http.get.return_value.json.return_value = {"status": "ok", "data": get_all_sensor_information(db, 1)}

    (row,) = read_csv(ui.download_sensor_data())
    assert row["temperature"] == "21.0"


# ---------- layout ----------


def test_sidebar_selects_plant(ui: PlantChatUI, http: MagicMock, st: MagicMock) -> None:
    http.get.return_value.json.return_value = PLANTS
    st.sidebar.selectbox.side_effect = lambda _label, options: options[1]

    assert ui.setup_sidebar() == PLANTS[1]

    assert st.sidebar.selectbox.call_args.args[1] == ["Basil (ID: 1)", "Mint (ID: 2)"]
    assert st.session_state.selected_agent_id == 2


def test_chat_interface_shows_history_and_reply(ui: PlantChatUI, http: MagicMock, st: MagicMock) -> None:
    st.session_state.plant_messages[1] = [{"role": "assistant", "content": "Earlier"}]
    st.chat_input.return_value = "Hello"
    http.post.return_value.json.return_value = {"response": "Hi"}

    ui.create_chat_interface(PLANTS[0])

    shown: list[Any] = [call.args[0] for call in st.markdown.call_args_list]
    assert shown == ["Earlier", "Hello", "Hi"]
    assert [call.args[0] for call in st.chat_message.call_args_list] == ["assistant", "user", "assistant"]


def test_main_flow(http: MagicMock, st: MagicMock) -> None:
    http.get.return_value.json.return_value = PLANTS
    chatwindow.main()
    http.get.assert_called_once()
    st.header.assert_called_once_with("Chat with Basil")
    http.post.assert_not_called()


def test_main_error_handling(http: MagicMock, st: MagicMock) -> None:
    http.get.side_effect = requests.RequestException
    chatwindow.main()
    http.get.assert_called_once()
    st.error.assert_called_with("No plants available")
    st.chat_input.assert_not_called()
