"""Tests for Database, the getters and the setters, with the MySQL connection pool mocked."""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
import json
from typing import Any
from unittest.mock import MagicMock, patch

from mysql.connector import Error
import pytest

from src.database import (
    Database,
    add_message_to_db,
    add_sensors_to_plant,
    get_all_chat_history,
    get_all_sensor_information,
    get_average_sensor_reading,
    get_current_readings,
    get_formatted_sensor_data,
    get_full_average_reading,
    get_individual_sensor_reading,
    get_light_color_data,
    get_specific_agent_chat,
    get_trend_data,
    update_shock,
)
from src.database.database_getters import get_sensor_id
from src.errors import DatabaseError, InitializationError

CREDENTIALS = {"host": "db", "user": "plant", "password": "secret", "database": "plant"}
INJECTION = "x'; DROP TABLE reading; --"


@pytest.fixture
def pool_class(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """Replace the MySQL pool and isolate the Database singleton."""
    monkeypatch.setattr(Database, "_instance", None)
    monkeypatch.setattr(Database, "_pool", None)
    monkeypatch.setattr(Database, "logger", MagicMock())
    with patch("src.database.database_instance.MySQLConnectionPool") as pool:
        yield pool


@pytest.fixture
def connection(pool_class: MagicMock) -> MagicMock:
    return pool_class.return_value.get_connection.return_value


@pytest.fixture
def cursor(connection: MagicMock) -> MagicMock:
    """The cursor that queries run on; it returns no rows until told otherwise."""
    mock = connection.cursor.return_value.__enter__.return_value
    connection.cursor.return_value.__exit__.return_value = False
    mock.fetchall.return_value = []
    mock.rowcount = 1
    return mock


@pytest.fixture
def db(request: pytest.FixtureRequest) -> Database:
    request.getfixturevalue("cursor")
    return Database(CREDENTIALS)


def executed(cursor: MagicMock) -> tuple[str, tuple[Any, ...]]:
    """Return the SQL and the parameters of the only statement that ran."""
    cursor.execute.assert_called_once()
    query, params = cursor.execute.call_args.args
    return " ".join(query.split()), params


# ---------- Database ----------


def test_pool_uses_credentials(pool_class: MagicMock) -> None:
    Database(CREDENTIALS)
    pool_class.assert_called_once()
    assert CREDENTIALS.items() <= pool_class.call_args.kwargs.items()


def test_missing_credentials(pool_class: MagicMock) -> None:
    with pytest.raises(DatabaseError, match="Missing required credentials"):
        Database({"host": "db"})
    pool_class.assert_not_called()


def test_pool_failure_is_wrapped(pool_class: MagicMock) -> None:
    pool_class.side_effect = Error("refused")
    with pytest.raises(DatabaseError, match="refused"):
        Database(CREDENTIALS)


@pytest.mark.usefixtures("pool_class")
def test_get_instance_is_singleton() -> None:
    first = Database.get_instance(CREDENTIALS, verbose=False)
    assert Database.get_instance(CREDENTIALS, verbose=False) is first


def test_get_instance_reuses_pool(pool_class: MagicMock) -> None:
    Database.get_instance(CREDENTIALS, verbose=False)
    Database.get_instance(CREDENTIALS, verbose=False)
    pool_class.assert_called_once()


def test_get_connection_without_pool(db: Database) -> None:
    db._pool = None
    with pytest.raises(InitializationError):
        db.get_connection()


def test_unavailable_connection_is_wrapped(db: Database, pool_class: MagicMock) -> None:
    pool_class.return_value.get_connection.side_effect = Error("exhausted")
    with pytest.raises(DatabaseError, match="exhausted"):
        db.execute_query("SELECT 1")


def test_select_returns_rows(db: Database, connection: MagicMock, cursor: MagicMock) -> None:
    cursor.fetchall.return_value = [{"value": 1}]

    assert db.execute_query("  SELECT value FROM reading WHERE sensor_id = %s", (3,)) == [{"value": 1}]

    connection.cursor.assert_called_once_with(dictionary=True)
    assert executed(cursor) == ("SELECT value FROM reading WHERE sensor_id = %s", (3,))
    connection.commit.assert_not_called()
    connection.close.assert_called_once_with()


def test_write_commits(db: Database, connection: MagicMock, cursor: MagicMock) -> None:
    assert db.execute_query("UPDATE reading SET value = %s", (0,)) is None
    connection.commit.assert_called_once_with()
    cursor.fetchall.assert_not_called()
    connection.close.assert_called_once_with()


def test_empty_query_is_rejected(db: Database, cursor: MagicMock) -> None:
    with pytest.raises(DatabaseError, match="Empty query"):
        db.execute_query("   ")
    cursor.execute.assert_not_called()


@pytest.mark.parametrize(
    "run",
    [
        lambda db: db.execute_query("DELETE FROM reading", ()),
        lambda db: db.insert_data(table="reading", data={"value": 1.0}, return_id=True),
    ],
    ids=["execute_query", "insert_data"],
)
def test_failure_rolls_back(
    db: Database,
    connection: MagicMock,
    cursor: MagicMock,
    run: Callable[[Database], object],
) -> None:
    cursor.execute.side_effect = Error("broken")
    with pytest.raises(DatabaseError, match="broken"):
        run(db)
    connection.rollback.assert_called_once_with()
    connection.commit.assert_not_called()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize(("return_id", "expected"), [(True, 42), (False, None)])
def test_insert_data(db: Database, connection: MagicMock, cursor: MagicMock, *, return_id: bool, expected: int | None) -> None:
    cursor.lastrowid = 42

    result = db.insert_data(table="reading", data={"value": 1.5, "comment": INJECTION}, return_id=return_id)

    assert result == expected
    assert executed(cursor) == ("INSERT INTO reading (value, comment) VALUES (%s, %s)", (1.5, INJECTION))
    connection.commit.assert_called_once_with()


# ---------- getters ----------


@pytest.mark.parametrize(
    ("getter", "params", "empty"),
    [
        (lambda db: get_individual_sensor_reading(db, 987, INJECTION, minutes=654), (INJECTION, 987, 654), None),
        (lambda db: get_average_sensor_reading(db, INJECTION, 987, minutes=654), (INJECTION, 987, 654), None),
        (lambda db: get_sensor_id(db, INJECTION, 987), (INJECTION, 987), None),
        (lambda db: get_light_color_data(db, 987, minutes=654), (987, 654), {}),
        (lambda db: get_current_readings(db, 987, interval=654), (654, 987), {}),
        (lambda db: get_full_average_reading(db, 987), (987,), {}),
        (lambda db: get_all_sensor_information(db, 987), (987,), []),
        (lambda db: get_trend_data(db, 987, 654), (987, 654), []),
        (lambda db: get_specific_agent_chat(db, 987, 654), (987, 654), []),
        (lambda db: get_all_chat_history(db, 987), (987,), []),
    ],
    ids=["individual", "average", "sensor_id", "light", "current", "full_average", "all_sensors", "trend", "agent_chat", "all_chat"],
)
def test_getter_passes_parameters_separately(
    db: Database,
    cursor: MagicMock,
    getter: Callable[[Database], object],
    params: tuple[object, ...],
    empty: object,
) -> None:
    assert getter(db) == empty

    query, sent = executed(cursor)
    assert sent == params
    assert query.count("%s") == len(params)
    assert not any(str(param) in query for param in params)


@pytest.mark.parametrize(
    "getter",
    [
        lambda db: get_individual_sensor_reading(db, 1, "light"),
        lambda db: get_average_sensor_reading(db, "light", 1),
        lambda db: get_sensor_id(db, "light", 1),
        lambda db: get_light_color_data(db, 1),
        lambda db: get_current_readings(db, 1),
        lambda db: get_full_average_reading(db, 1),
        lambda db: get_all_sensor_information(db, 1),
        lambda db: get_trend_data(db, 1, 1),
        lambda db: get_specific_agent_chat(db, 1, 1),
        lambda db: get_formatted_sensor_data(db, 1),
    ],
    ids=["individual", "average", "sensor_id", "light", "current", "full_average", "all_sensors", "trend", "agent_chat", "formatted"],
)
def test_getter_raises_database_error(db: Database, cursor: MagicMock, getter: Callable[[Database], object]) -> None:
    cursor.execute.side_effect = Error("broken")
    with pytest.raises(DatabaseError, match="broken"):
        getter(db)


def test_single_value_getters(db: Database, cursor: MagicMock) -> None:
    cursor.fetchall.return_value = [{"value": "21.5", "avg_value": "20.5", "sensor_id": "4"}]
    assert get_individual_sensor_reading(db, 1, "temperature") == 21.5
    assert get_average_sensor_reading(db, "temperature", 1) == 20.5
    assert get_sensor_id(db, "temperature", 1) == 4


def test_current_readings_skip_missing_and_unknown(db: Database, cursor: MagicMock) -> None:
    cursor.fetchall.return_value = [
        {"sensor_type": "temperature", "value": 21.0},
        {"sensor_type": "humidity", "value": None},
        {"sensor_type": "wind", "value": 3.0},
        {"sensor_type": "shock", "value": 0.0},
    ]
    assert get_current_readings(db, 1) == {"temperature": 21.0, "shock": 0.0}


def test_full_average_skips_null(db: Database, cursor: MagicMock) -> None:
    cursor.fetchall.return_value = [{"sensor_type": "light", "avg_value": "300"}, {"sensor_type": "shock", "avg_value": None}]
    assert get_full_average_reading(db, 1) == {"light": 300.0}


@pytest.mark.parametrize("encode", [json.dumps, lambda value: value], ids=["text", "dict"])
def test_light_color_data(db: Database, cursor: MagicMock, encode: Callable[[dict], object]) -> None:
    cursor.fetchall.return_value = [{"metadata": encode({"light_lux": 800, "light_rgb": [1, 2, 3], "other": 1})}]
    assert get_light_color_data(db, 1) == {"lux": 800, "rgb": [1, 2, 3]}


def test_trend_data(db: Database, cursor: MagicMock) -> None:
    row = {"sensor_type": "light", "avg_value": "5", "std_dev": None, "min_value": "1", "max_value": "9", "reading_count": 3}
    cursor.fetchall.return_value = [row, {**row, "avg_value": None}]
    assert get_trend_data(db, 1, 2) == [
        {"sensor_type": "light", "avg_value": 5.0, "std_dev": None, "min_value": 1.0, "max_value": 9.0, "reading_count": 3},
    ]


def test_formatted_sensor_data(db: Database, cursor: MagicMock) -> None:
    cursor.fetchall.side_effect = [
        [
            {"sensor_type": "temperature", "value": 21.0},
            {"sensor_type": "soil_moisture", "value": 30.0},
            {"sensor_type": "humidity", "value": None},
        ],
        [{"avg_value": 33.0}],
    ]
    assert get_formatted_sensor_data(db, 1) == {
        "temperature": {"value": 21.0, "unit": "°C"},
        "soil_moisture": {"value": 33.0, "unit": "%"},
    }


def test_formatted_sensor_data_only_asks_for_recent_readings(db: Database, cursor: MagicMock) -> None:
    cursor.fetchall.return_value = []
    get_formatted_sensor_data(db, 987)
    query, params = cursor.execute.call_args_list[0].args
    assert "INTERVAL %s MINUTE" in query
    assert params == (5, 987)


def test_formatted_sensor_data_does_not_invent_readings(db: Database, cursor: MagicMock) -> None:
    cursor.fetchall.return_value = []
    assert get_formatted_sensor_data(db, 1) == {}


@pytest.fixture
def chat_row() -> dict[str, Any]:
    """A chat_history row the way add_message_to_db stores it: emotionality is a JSON object."""
    return {
        "chat_id": 1,
        "agent_id": 2,
        "message_type": "ai",
        "content": "Hello",
        "timestamp": datetime(2024, 1, 1, tzinfo=UTC),
        "emotionality": '{"pleasure": 0.5}',
        "summary": 0,
        "interaction_time": 1.5,
        "pre_emotionality": None,
        "tools_used": None,
    }


def test_all_chat_history(db: Database, cursor: MagicMock, chat_row: dict[str, Any]) -> None:
    cursor.fetchall.return_value = [chat_row, {**chat_row, "emotionality": None}]

    first, second = get_all_chat_history(db, 2)

    assert first == {
        "chat_id": 1,
        "agent_id": 2,
        "message_type": "ai",
        "content": "Hello",
        "timestamp": "2024-01-01T00:00:00+00:00",
        "emotionality": {"pleasure": 0.5},
        "summary": 0,
        "interaction_time": 1.5,
    }
    assert second["emotionality"] is None


def test_specific_agent_chat_without_emotions(db: Database, cursor: MagicMock, chat_row: dict[str, Any]) -> None:
    cursor.fetchall.return_value = [{**chat_row, "emotionality": None}]
    (message,) = get_specific_agent_chat(db, 1, 2)
    assert message["content"] == "Hello"
    assert message["emotionality"] is None


def test_emotionality_formats(db: Database, cursor: MagicMock, chat_row: dict[str, Any]) -> None:
    """JSON objects, numbers from older rows and unreadable text all survive."""
    stored = ['{"pleasure": 0.5}', {"pleasure": 0.5}, "0.25", 0.25, "{broken"]
    cursor.fetchall.return_value = [{**chat_row, "emotionality": value, "pre_emotionality": value} for value in stored]
    expected = [{"pleasure": 0.5}, {"pleasure": 0.5}, 0.25, 0.25, "{broken"]
    for messages in (get_all_chat_history(db, 2), get_specific_agent_chat(db, 1, 2)):
        assert [message["emotionality"] for message in messages] == expected
        assert [message["pre_emotionality"] for message in messages] == expected


def test_specific_agent_chat_with_emotions(db: Database, cursor: MagicMock, chat_row: dict[str, Any]) -> None:
    cursor.fetchall.return_value = [chat_row]
    (message,) = get_specific_agent_chat(db, 1, 2)
    assert message["emotionality"] == {"pleasure": 0.5}


# ---------- setters ----------


def test_add_message(db: Database, cursor: MagicMock) -> None:
    pad = {"pleasure": 0.1, "arousal": 0.2, "dominance": 0.3}

    add_message_to_db(
        db=db,
        agent_id=2,
        plant_id=1,
        content=INJECTION,
        summary=False,
        sender="ai",
        used_tools=["get_time"],
        pad_values=pad,
        pre_pad_values=pad,
    )

    query, params = executed(cursor)
    columns = query.partition("(")[2].partition(")")[0].split(", ")
    assert query.startswith("INSERT INTO chat_history ")
    assert INJECTION not in query
    assert dict(zip(columns, params, strict=True)) == {
        "agent_id": 2,
        "plant_id": 1,
        "message_type": "ai",
        "content": INJECTION,
        "summary": False,
        "emotionality": json.dumps(pad),
        "pre_emotionality": json.dumps(pad),
        "tools_used": '["get_time"]',
    }


def test_add_message_omits_missing_values(db: Database, cursor: MagicMock) -> None:
    add_message_to_db(db=db, agent_id=2, plant_id=1, content="Hello", summary=False, sender="human")
    query, _ = executed(cursor)
    assert "emotionality" not in query
    assert "tools_used" not in query


def test_update_shock(db: Database, connection: MagicMock, cursor: MagicMock) -> None:
    update_shock(db, 987)
    query, params = executed(cursor)
    assert query.startswith("UPDATE reading")
    assert params == (987,)
    assert "987" not in query
    connection.commit.assert_called_once_with()


def test_add_sensors_to_plant(db: Database, cursor: MagicMock) -> None:
    add_sensors_to_plant(db, 1, ["light", INJECTION])
    assert [call.args[1] for call in cursor.execute.call_args_list] == [(1, "light"), (1, INJECTION)]
    assert all(INJECTION not in call.args[0] for call in cursor.execute.call_args_list)


@pytest.mark.parametrize(
    "setter",
    [
        lambda db: add_message_to_db(db=db, agent_id=2, plant_id=1, content="Hello", summary=False, sender="ai"),
        lambda db: update_shock(db, 1),
        lambda db: add_sensors_to_plant(db, 1, ["light"]),
    ],
    ids=["message", "shock", "sensors"],
)
def test_setter_logs_failure(db: Database, cursor: MagicMock, setter: Callable[[Database], None]) -> None:
    """A failed write is logged and does not stop the agent."""
    cursor.execute.side_effect = Error("broken")
    with patch.object(db, "logger") as logger:
        setter(db)
    logger.exception.assert_called()
