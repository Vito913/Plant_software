"""Tests for PlantMonitoringSystem, driven through a fake agent."""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from queue import Queue
import threading
from unittest.mock import MagicMock, Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
import pytest

from src.agent import PlantAgent
from src.database import Database
from src.errors import DatabaseError
from src.plant_monitoring import Flagger, PlantMonitoringSystem, PlantSystemManager
from src.used_types import AgentProfile, AgentType, FlagList
from src.utils import reset_time_override, set_current_time

RUN_ID = "test_run"
REPLY = "I am fine."


@pytest.fixture
def agent() -> Mock:
    """A fake agent without emotions or memory that always gives the same reply."""
    fake = Mock(spec=PlantAgent)
    fake.profile = AgentProfile(
        agent_type=AgentType.BASIC_AGENT,
        plant_id=3,
        agent_id=7,
        plant_type="Basil",
        llm=Mock(spec=ChatOpenAI),
    )
    fake.plant_type = "Basil"
    fake.emotional_model = None
    fake.run.side_effect = lambda chat_history, **_: {
        "final_message": AIMessage(content=REPLY),
        "all_messages": [*chat_history, AIMessage(content=REPLY)],
        "call_count": 1,
    }
    return fake


@pytest.fixture
def db() -> MagicMock:
    return MagicMock(spec=Database, logger=MagicMock())


@pytest.fixture
def output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send saved files to a temporary folder instead of the thesis results in output/."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", "")
    return tmp_path / "output"


@pytest.fixture
def monitor(db: MagicMock, agent: Mock, request: pytest.FixtureRequest) -> Iterator[PlantMonitoringSystem]:
    request.getfixturevalue("output_dir")
    system = PlantMonitoringSystem(db=db, agent=agent, verbose=False, simulation_mode=True)
    yield system
    system.running = False


def stop_after(monitor: PlantMonitoringSystem, result: object = None) -> Callable[..., object]:
    """Build a side effect that ends the monitoring loop on its first call."""

    def side_effect(*_args: object, **_kwargs: object) -> object:
        monitor.running = False
        return result

    return side_effect


# ---------- construction ----------


def test_initialization(monitor: PlantMonitoringSystem, agent: Mock, db: MagicMock) -> None:
    assert monitor.agent is agent
    assert monitor.db is db
    assert monitor.plant_id == 3
    assert isinstance(monitor.shared_queue, Queue)
    assert monitor.shared_queue.empty()
    assert monitor.chat_history == []
    assert isinstance(monitor.summarized_history, SystemMessage)
    assert monitor.can_remember is False
    assert monitor.running is False


def test_simulation_has_no_flagger(monitor: PlantMonitoringSystem) -> None:
    assert monitor.flagger is None


def test_format_trace() -> None:
    messages = [
        SystemMessage(content="a"),
        HumanMessage(content="b"),
        ToolMessage(content="c", tool_call_id="1"),
        AIMessage(content="d"),
    ]
    assert PlantMonitoringSystem.format_trace(messages) == [
        {"order": 1, "sender": "system", "content": "a"},
        {"order": 2, "sender": "human", "content": "b"},
        {"order": 3, "sender": "tool", "content": "c"},
        {"order": 4, "sender": "agent", "content": "d"},
    ]


def test_history_keeps_the_readings_of_each_event(monitor: PlantMonitoringSystem) -> None:
    readings = [{"soil_moisture": 7.0}, {"soil_moisture": 55.0}]
    with patch("src.plant_monitoring.plant_monitoring_system.get_conditions", side_effect=readings):
        for flag in ("wl", "wat"):
            monitor.process_agent(flags=FlagList([flag]), save_to_file=False, run_id=RUN_ID)

    assert [message.additional_kwargs.get("conditions") for message in monitor.chat_history[::2]] == readings


# ---------- queue ----------


def test_queue_is_processed_in_order(monitor: PlantMonitoringSystem) -> None:
    first, second = FlagList(["hi"], message="one"), FlagList(["hi"], message="two")
    monitor.shared_queue.put(first)
    monitor.shared_queue.put(second)
    monitor.running = True

    with patch.object(monitor, "process_agent", side_effect=["reply one", "reply two"]) as process:
        replies = [monitor.process_messages(return_message=True, save_to_file=False, run_id=RUN_ID) for _ in range(2)]

    assert replies == ["reply one", "reply two"]
    assert [call.kwargs["flags"] for call in process.call_args_list] == [first, second]
    assert monitor.shared_queue.empty()


def test_loop_continues_without_return_message(monitor: PlantMonitoringSystem) -> None:
    monitor.shared_queue.put(FlagList(["hi"], message="one"))
    monitor.shared_queue.put(FlagList(["hi"], message="two"))
    monitor.running = True

    def process(flags: FlagList, **_: object) -> str:
        monitor.running = flags.message != "two"
        return "reply"

    with patch.object(monitor, "process_agent", side_effect=process) as mock:
        assert monitor.process_messages(return_message=False, save_to_file=False, run_id=RUN_ID) is None
    assert mock.call_count == 2


def test_processing_error(monitor: PlantMonitoringSystem) -> None:
    monitor.running = True
    with patch.object(monitor, "process_agent", side_effect=ValueError("bad flag")):
        monitor.shared_queue.put(FlagList(["hi"], message="one"))
        assert monitor.process_messages(return_message=True, save_to_file=False, run_id=RUN_ID) == "Error: bad flag"


def test_check_flags_queues_only_real_flags(monitor: PlantMonitoringSystem) -> None:
    flags = FlagList(["th"])
    monitor.flagger = Mock(spec=Flagger)
    results = iter([FlagList(), flags])

    def check_all() -> FlagList:
        result = next(results)
        monitor.running = result is not flags
        return result

    monitor.flagger.check_all.side_effect = check_all
    monitor.running = True

    monitor.check_flags()

    assert monitor.flagger.check_all.call_count == 2
    assert monitor.shared_queue.get_nowait() is flags
    assert monitor.shared_queue.empty()


def test_check_flags_survives_flagger_error(monitor: PlantMonitoringSystem) -> None:
    flags = FlagList(["th"])
    monitor.flagger = Mock(spec=Flagger)
    results = iter([DatabaseError(message="down"), flags])

    def check_all() -> FlagList:
        result = next(results)
        if isinstance(result, DatabaseError):
            raise result
        monitor.running = False
        return result

    monitor.flagger.check_all.side_effect = check_all
    monitor.running = True
    with patch("src.plant_monitoring.plant_monitoring_system.FLAG_ERROR_PAUSE", 0):
        monitor.check_flags()
    assert monitor.shared_queue.get_nowait() is flags


# ---------- when the flagger checks what ----------

NOON = datetime(2024, 1, 1, 12, tzinfo=UTC)
CHECKS = {
    "check_immediate_conditions": ("last_immediate", timedelta(seconds=11)),
    "check_environmental_status": ("last_environmental", timedelta(minutes=6)),
    "check_trends": ("last_trend", timedelta(hours=2)),
}


@pytest.fixture
def flagger(db: MagicMock) -> Iterator[Flagger]:
    """A flagger at noon whose timers have just been reset and whose checks find nothing."""
    set_current_time(NOON)
    instance = Flagger(db=db, plant_id=3, verbose=False)
    with patch.multiple(instance, **{name: Mock(return_value=FlagList()) for name in CHECKS}):
        yield instance
    reset_time_override()


def test_nothing_is_checked_before_it_is_due(flagger: Flagger) -> None:
    assert not flagger.check_all().has_flags()
    for name in CHECKS:
        getattr(flagger, name).assert_not_called()


@pytest.mark.parametrize("due", CHECKS)
def test_due_check_runs_and_resets_its_timer(flagger: Flagger, due: str) -> None:
    timer, overdue = CHECKS[due]
    setattr(flagger, timer, NOON - overdue)
    getattr(flagger, due).return_value = FlagList(["th"])

    assert flagger.check_all().flags == ["th"]

    for name in CHECKS:
        assert getattr(flagger, name).call_count == (1 if name == due else 0)
    assert getattr(flagger, timer) >= NOON


def test_inactivity_is_flagged_after_thirty_minutes(flagger: Flagger) -> None:
    flagger.last_inactivity = NOON - timedelta(minutes=31)
    assert flagger.check_all().flags == ["huh"]
    assert flagger.last_inactivity >= NOON


# ---------- a whole message, and saving ----------


def test_message_reaches_agent_and_reply_is_kept(monitor: PlantMonitoringSystem, agent: Mock) -> None:
    monitor.shared_queue.put(FlagList(["hi"], message="How are you?"))
    monitor.running = True

    assert monitor.process_messages(return_message=True, save_to_file=False, run_id=RUN_ID) == REPLY

    agent.run.assert_called_once()
    assert "How are you?" in str(monitor.chat_history[0].content)
    assert monitor.chat_history[-1].content == REPLY


def test_message_and_reply_are_stored_in_database(monitor: PlantMonitoringSystem, db: MagicMock) -> None:
    monitor.shared_queue.put(FlagList(["hi"], message="How are you?"))
    monitor.running = True
    monitor.process_messages(return_message=True, save_to_file=False, run_id=RUN_ID)

    rows = [call.kwargs for call in db.insert_data.call_args_list]
    assert {row["table"] for row in rows} == {"chat_history"}
    assert all(row["data"]["agent_id"] == 7 and row["data"]["plant_id"] == 3 for row in rows)
    question, answer = (row["data"] for row in rows)
    assert question["message_type"] == "human"
    assert "How are you?" in question["content"]
    assert (answer["message_type"], answer["content"]) == ("ai", REPLY)


def test_run_is_saved_to_file(monitor: PlantMonitoringSystem, output_dir: Path) -> None:
    monitor.running = True
    for message in ("one", "two"):
        monitor.shared_queue.put(FlagList(["hi"], message=message))
        monitor.process_messages(return_message=True, save_to_file=True, run_id=RUN_ID)

    saved = json.loads((output_dir / f"data_{RUN_ID}.json").read_text(encoding="utf-8"))
    assert [entry["agent_response"] for entry in saved] == [REPLY, REPLY]
    assert [entry["flags"] for entry in saved] == [["hi"], ["hi"]]


def test_nothing_is_saved_when_saving_is_off(monitor: PlantMonitoringSystem, output_dir: Path) -> None:
    monitor.shared_queue.put(FlagList(["hi"], message="one"))
    monitor.running = True
    monitor.process_messages(return_message=True, save_to_file=False, run_id=RUN_ID)
    assert not list(output_dir.glob("*.json"))


# ---------- stopping ----------


def test_stopped_system_leaves_queue_alone(monitor: PlantMonitoringSystem) -> None:
    monitor.shared_queue.put(FlagList(["hi"], message="one"))
    assert monitor.process_messages(return_message=True, save_to_file=False, run_id=RUN_ID) is None
    assert monitor.shared_queue.qsize() == 1


def test_waiting_loop_ends_when_stopped(monitor: PlantMonitoringSystem) -> None:
    monitor.running = True
    thread = threading.Thread(target=monitor.process_messages, args=(False, False, RUN_ID), daemon=True)
    thread.start()
    monitor.running = False
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_run_ends_when_stopped(monitor: PlantMonitoringSystem) -> None:
    started = threading.Event()
    with patch("src.plant_monitoring.plant_monitoring_system.time.sleep", side_effect=stop_after(monitor)):
        monitor.run(started_event=started)
    assert started.is_set()
    assert monitor.running is False


def test_chat_that_waited_while_the_system_stopped_gets_no_answer(monitor: PlantMonitoringSystem, agent: Mock) -> None:
    """The system stops while another message holds the lock."""
    lock = MagicMock()
    lock.__enter__.side_effect = stop_after(monitor)
    monitor._processing_lock = lock
    monitor.running = True

    assert monitor.answer(FlagList(["hi"], message="hello"), save_to_file=False, run_id=RUN_ID) is None

    agent.run.assert_not_called()
    assert monitor.chat_history == []


def test_stopping_also_ends_a_flag_worker_that_pauses_after_an_error(monitor: PlantMonitoringSystem) -> None:
    checked = threading.Event()

    def fail() -> FlagList:
        checked.set()
        raise DatabaseError(message="down")

    monitor.flagger = Mock(spec=Flagger)
    monitor.flagger.check_all.side_effect = fail
    monitor.simulation_mode = False
    thread = threading.Thread(target=monitor.run, daemon=True)
    thread.start()
    assert checked.wait(5)

    monitor.running = False
    thread.join(5)

    assert not thread.is_alive()
    assert not [worker for worker in threading.enumerate() if worker.name == "FlagThread-7"]


def test_system_that_is_still_stopping_is_not_started_twice(monitor: PlantMonitoringSystem) -> None:
    release, runs = threading.Event(), []

    def run() -> None:
        runs.append(1)
        release.wait(10)

    manager = PlantSystemManager(verbose=False)
    manager.add_plant_system(monitor)
    with patch.object(monitor, "run", run), patch("src.plant_monitoring.plant_system_manager.STOP_TIMEOUT", 0.05):
        manager.start_system(7)
        manager.stop_system(7)
        manager.start_system(7)
        release.set()
        manager.threads[7].join(5)

    assert len(runs) == 1


def test_manager_starts_and_stops_system(monitor: PlantMonitoringSystem) -> None:
    manager = PlantSystemManager(verbose=False)
    manager.add_plant_system(monitor)

    manager.start_system(7)
    assert manager.get_status(7) == "running"
    assert monitor.running is True

    manager.stop_system(7)
    assert manager.get_status(7) == "stopped"
    assert monitor.running is False
