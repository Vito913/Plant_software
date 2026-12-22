"""Tests for the time helpers, the plant system registry and the initialisation helpers."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.database import Database
from src.errors import DatabaseError, InitializationError
from src.init import main_initialization
from src.init.main_initialization import (
    check_database,
    initialize_database,
    initialize_emotion_pipeline,
    initialize_plant,
)
from src.plant_monitoring import PlantMonitoringSystem, PlantSystemManager
from src.used_types import AgentType
from src.utils import get_formatted_time, get_time, get_time_of_day, reset_time_override, set_current_time

logger = logging.getLogger("test")

CREDENTIALS = {"host": "db", "user": "plant", "password": "secret", "database": "plant"}


@pytest.fixture(autouse=True)
def _real_time() -> Iterator[None]:
    """Keep a simulated time from leaking between tests."""
    reset_time_override()
    yield
    reset_time_override()


@pytest.fixture
def mock_plant_system() -> MagicMock:
    system = MagicMock(spec=PlantMonitoringSystem)
    system.agent = SimpleNamespace(
        profile=SimpleNamespace(agent_id=1, agent_type=AgentType.COMPLEX, plant_type="Basil"),
    )
    return system


@pytest.fixture
def secrets_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(main_initialization, "SECRETS_DIR", tmp_path)
    return tmp_path


def test_plant_system_manager(mock_plant_system: MagicMock) -> None:
    manager = PlantSystemManager(verbose=False)
    manager.add_plant_system(mock_plant_system)
    assert manager.plant_systems == {1: mock_plant_system}
    assert manager.get_plant_system(1) is mock_plant_system
    assert manager.get_status(1) == "stopped"
    assert manager.get_status(2) == "not found"


def test_get_time() -> None:
    time = get_time()
    assert time.tzinfo is not None
    assert abs(datetime.now(tz=UTC) - time) < timedelta(seconds=5)


def test_get_time_follows_simulated_time() -> None:
    simulated = datetime(2024, 1, 1, 12, tzinfo=UTC)
    set_current_time(simulated)
    assert timedelta(0) <= get_time() - simulated < timedelta(seconds=5)


def test_get_formatted_time() -> None:
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", get_formatted_time())
    with patch("src.utils.time_utils.get_time", return_value=datetime(2024, 1, 1, 9, 5, 7)):
        assert get_formatted_time() == "09:05:07"


@pytest.mark.parametrize(
    ("first_hour", "last_hour", "expected"),
    [
        (0, 2, "midnight"),
        (3, 5, "pre-dawn"),
        (6, 8, "early morning"),
        (9, 11, "late morning"),
        (12, 14, "early afternoon"),
        (15, 17, "late afternoon"),
        (18, 20, "early evening"),
        (21, 23, "late evening"),
    ],
)
def test_get_time_of_day(first_hour: int, last_hour: int, expected: str) -> None:
    for hour in (first_hour, last_hour):
        with patch("src.utils.time_utils.get_time", return_value=datetime(2024, 1, 1, hour)):
            assert get_time_of_day() == expected


@patch("src.init.main_initialization.DatabaseSchemaValidator")
@patch("src.init.main_initialization.Database")
def test_initialize_database(mock_database: MagicMock, mock_validator: MagicMock, secrets_dir: Path) -> None:
    (secrets_dir / "credentials.json").write_text(json.dumps(CREDENTIALS), encoding="utf-8")
    mock_validator.create.return_value.validate_schema.return_value = []

    db = initialize_database(logger=logger)

    assert db is mock_database.get_instance.return_value
    assert mock_database.get_instance.call_args.kwargs["credentials"] == CREDENTIALS
    mock_validator.create.assert_called_once_with(db=db)


@patch("src.init.main_initialization.DatabaseSchemaValidator")
@patch("src.init.main_initialization.Database")
def test_initialize_database_rejects_invalid_schema(
    mock_database: MagicMock,
    mock_validator: MagicMock,
    secrets_dir: Path,
) -> None:
    (secrets_dir / "credentials.json").write_text(json.dumps(CREDENTIALS), encoding="utf-8")
    mock_validator.create.return_value.validate_schema.return_value = ["missing table"]
    with pytest.raises(DatabaseError):
        initialize_database(logger=logger)
    mock_validator.create.assert_called_once_with(db=mock_database.get_instance.return_value)


@patch("src.init.main_initialization.Database")
def test_initialize_database_needs_complete_credentials(mock_database: MagicMock, secrets_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        initialize_database(logger=logger)

    (secrets_dir / "credentials.json").write_text('{"host": "db"}', encoding="utf-8")
    with pytest.raises(DatabaseError):
        initialize_database(logger=logger)
    mock_database.get_instance.assert_not_called()


@patch("src.init.main_initialization.Database")
def test_check_database_retries_until_connected(mock_database: MagicMock) -> None:
    mock_database.get_instance.side_effect = [DatabaseError(message="down"), MagicMock()]
    check_database(logger=logger, db_credentials=CREDENTIALS, max_retries=3, delay=0)
    assert mock_database.get_instance.call_count == 2


@patch("src.init.main_initialization.Database")
def test_check_database_raises_after_last_retry(mock_database: MagicMock) -> None:
    mock_database.get_instance.side_effect = DatabaseError(message="down")
    with pytest.raises(DatabaseError, match="down"):
        check_database(logger=logger, db_credentials=CREDENTIALS, max_retries=2, delay=0)
    assert mock_database.get_instance.call_count == 2


def test_initialize_plant_uses_the_id_of_its_own_insert() -> None:
    """LAST_INSERT_ID only works on the inserting connection, and every query may get another one."""
    db = MagicMock(spec=Database)
    db.insert_data.return_value = 5

    def execute_query(query: str, params: tuple = ()) -> list[dict[str, object]] | None:
        if "INSERT INTO plants (plant_id" in query:
            raise DatabaseError(message="Duplicate entry '1'")
        if "LAST_INSERT_ID" in query:
            return [{"plant_id": 0}]
        if "WHERE plant_id" in query and "FROM plants" in query:
            return [{"plant_id": 5}] if params == (5,) else []
        return [] if query.startswith("SELECT") else None

    db.execute_query.side_effect = execute_query

    assert initialize_plant(db=db, plant_name="Mint", logger=logger) == 5

    db.insert_data.assert_called_once_with(table="plants", data={"plant_name": "Mint"}, return_id=True)
    added = [call.args[1] for call in db.execute_query.call_args_list if call.args[0].startswith("INSERT INTO sensor")]
    assert added
    assert {plant_id for plant_id, _ in added} == {5}


@patch("src.init.main_initialization.pipeline")
def test_initialize_emotion_pipeline(mock_pipeline: MagicMock) -> None:
    emotion_pipeline = initialize_emotion_pipeline(logger=logger)

    mock_pipeline.assert_called_once_with(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )
    assert emotion_pipeline is mock_pipeline.return_value


@patch("src.init.main_initialization.pipeline", side_effect=OSError("no model"))
def test_initialize_emotion_pipeline_failure(mock_pipeline: MagicMock) -> None:
    with pytest.raises(InitializationError, match="no model"):
        initialize_emotion_pipeline(logger=logger)
    mock_pipeline.assert_called_once()
