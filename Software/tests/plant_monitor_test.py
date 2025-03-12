from datetime import datetime, timedelta
from queue import Queue
from typing import Any
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from src.agent import PlantAgent
from src.database import ChromaManager, Database
from src.emotionality import EmotionalResponse
from src.plant_monitoring import PlantMonitoringSystem
from src.used_types import FlagList


@pytest.fixture
def current_time() -> datetime:
    return datetime(2024, 1, 1, 12, 0, 0)


@pytest.fixture
def test_flags() -> FlagList:
    return FlagList(["test"])


@pytest.fixture
def monitor_setup() -> dict[str, Any]:
    db = Mock(spec=Database)
    db.execute_query.return_value = [
        {"sensor_type": "temperature", "avg_value": 25.0},
        {"sensor_type": "humidity", "avg_value": 60.0},
        {"sensor_type": "soil_moisture", "avg_value": 45.0},
    ]
    agent = Mock(spec=PlantAgent)
    chroma = Mock(spec=ChromaManager)

    agent.agent_id = 1
    agent.llm = Mock(spec=ChatOpenAI)
    agent.emotional_model = Mock(spec=EmotionalResponse)

    monitor = PlantMonitoringSystem(
        db=db,
        agent=agent,
        chroma_manager=chroma,
        plant_id=1,
    )

    return {"monitor": monitor, "db": db, "agent": agent, "chroma": chroma}


def test_initialization(monitor_setup: dict[str, Any]) -> None:
    monitor = monitor_setup["monitor"]
    assert monitor.plant_id == 1
    assert monitor.agent.agent_id == 1
    assert isinstance(monitor.shared_queue, Queue)
    assert len(monitor.recent_flags) == 0
    assert len(monitor.chat_history) == 0
    assert isinstance(monitor.summarized_history, SystemMessage)
    assert monitor.summarized_history.content == "You just awoke from your slumber."


def test_flag_cleanup(monitor_setup: dict[str, Any], current_time: datetime, test_flags: FlagList) -> None:
    monitor = monitor_setup["monitor"]
    old_time = current_time - timedelta(hours=2)
    recent_time = current_time - timedelta(minutes=30)

    monitor.recent_flags = [(test_flags, old_time), (test_flags, recent_time)]

    monitor._cleanup_old_flags(current_time)
    assert len(monitor.recent_flags) == 1
    assert monitor.recent_flags[0][0] == test_flags
    assert monitor.recent_flags[0][1] == recent_time


def test_add_flags(monitor_setup: dict[str, Any], current_time: datetime, test_flags: FlagList) -> None:
    monitor = monitor_setup["monitor"]
    monitor._add_flags(test_flags, current_time)
    assert monitor.shared_queue.qsize() == 1
    assert monitor.nothing_for_thirty == current_time
    assert len(monitor.recent_flags) == 1


def test_check_immediate_conditions(monitor_setup: dict[str, Any], current_time: datetime) -> None:
    monitor = monitor_setup["monitor"]
    monitor.check_immediate = current_time - timedelta(seconds=11)
    monitor.flagger.check_immediate_conditions = Mock(return_value=FlagList(["test"]))

    monitor._check_immediate_conditions(current_time)
    assert monitor.check_immediate == current_time
    assert monitor.shared_queue.qsize() == 1
    monitor.flagger.check_immediate_conditions.assert_called_once()


@pytest.mark.parametrize(
    "input_type,expected_message_type",
    [("raw", SystemMessage), ("processed", SystemMessage)],
)
def test_process_agent_message_types(monitor_setup: dict[str, Any], input_type: str, expected_message_type: type) -> None:
    monitor = monitor_setup["monitor"]
    monitor.capabilities.input_type = input_type
    monitor.agent.run.return_value = {
        "final_message": SystemMessage(content="test response"),
        "pad_before": None,
    }

    result = monitor.process_agent(FlagList(["test"]))
    assert isinstance(monitor.chat_history[-1], expected_message_type)
    assert result == "test response"


# def test_run_threads(monitor_setup):
#     monitor = monitor_setup['monitor']
#     started_event = Mock()

#     with patch('threading.Thread') as mock_thread:
#         monitor.run(started_event)
#         started_event.set.assert_called_once()
#         assert mock_thread.call_count == 2
#         mock_thread.return_value.start.assert_called()


def test_check_environmental_status(monitor_setup: dict[str, Any], current_time: datetime) -> None:
    monitor = monitor_setup["monitor"]
    monitor.environmental_status = current_time - timedelta(minutes=6)
    monitor.flagger.check_environmental_status = Mock(return_value=FlagList(["wat"]))

    monitor._check_environmental_status(current_time)
    assert monitor.environmental_status == current_time
    assert monitor.shared_queue.qsize() == 1


def test_check_trends(monitor_setup: dict[str, Any], current_time: datetime) -> None:
    monitor = monitor_setup["monitor"]
    monitor.last_trend_check = current_time - timedelta(hours=2)
    monitor.flagger.check_trends = Mock(return_value=FlagList(["trend"]))

    monitor._check_trends(current_time)
    assert monitor.last_trend_check == current_time
    assert monitor.shared_queue.qsize() == 1


def test_check_inactivity(monitor_setup: dict[str, Any], current_time: datetime) -> None:
    monitor = monitor_setup["monitor"]
    monitor.nothing_for_thirty = current_time - timedelta(minutes=31)

    monitor._check_inactivity(current_time)
    assert not monitor.shared_queue.empty()
    assert monitor.shared_queue.get() == FlagList(["huh"])


def test_timestamp_management(monitor_setup: dict[str, Any], current_time: datetime) -> None:
    monitor = monitor_setup["monitor"]

    monitor.environmental_status = current_time - timedelta(minutes=10)
    monitor.check_immediate = current_time - timedelta(minutes=5)
    monitor.nothing_for_thirty = current_time - timedelta(minutes=25)

    with patch("time.sleep"):  # Prevent actual sleep
        monitor.running = True
        monitor.check_flags()
        monitor.running = False

    assert monitor.environmental_status <= current_time
    assert monitor.check_immediate <= current_time
    assert monitor.nothing_for_thirty <= current_time
