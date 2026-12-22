"""The service as a whole, on fakes: slow model, lost connection, restart in the middle, copies and the rhythm of the board."""

from datetime import timedelta
from itertools import islice
import json
from pathlib import Path
import threading

import pytest

from src.inner_life.store import SqliteStore, StoreError
from src.inner_life.types import EventKind, Sensor
from src.lab.simulator import Simulator
from src.living import service as service_module
from src.living.board import Board
from src.living.config import ConfigError, Mqtt
from src.living.dry import load_scenario
from src.living.service import BusyError, LifeLock, Service
from tests.inner_life.fakes import FakeModel

from .parts import HandClock, SlowModel, broker, make_service, message, wait_for

DAY = timedelta(days=1)


def count(service: Service) -> int:
    clock = service._clock()
    return len(service.store.between(clock - 300 * DAY, clock + DAY))


def test_a_slow_model_blocks_neither_recording_nor_the_broker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.living.board.KEEPALIVE", 1)
    model = SlowModel()
    service = make_service(tmp_path, model=model)
    with broker() as hub:
        service.source = Board(service.recorder, Mqtt(port=hub.port), plant_id=1)
        service.start()
        assert hub.subscribed.wait(5)
        talking = threading.Thread(target=service.talk, args=("Hello?",))
        talking.start()
        assert model.asked.wait(5)
        for number in range(20):
            service._clock.pass_(seconds=10)
            hub.send(b"shock", b"shock")
            hub.send(b"sensors", message())
            assert wait_for(lambda number=number: service.recorder.stored == number + 1)
        assert wait_for(lambda: hub.pings >= 2)
        assert hub.connections == 1
        assert service.health()["alive"]
        model.release.set()
        talking.join(5)
        assert service.stop()
    with SqliteStore(service.store.path, "plant") as store:
        assert [moment.reply.text for moment in store.moments() if moment.situation.event.kind == EventKind.CHAT] == ["Here I am."]
        assert sum(one.values[Sensor.SHOCKS] for one in store.between(service._clock() - DAY, service._clock())) == 20


def test_a_lost_connection_is_found_again(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    with broker() as hub:
        service.source = board = Board(service.recorder, Mqtt(port=hub.port), plant_id=7)
        board.start()
        assert wait_for(lambda: board.state == "connected")
        hub.drop()
        assert wait_for(lambda: hub.connections == 2 and hub.subscribed.is_set() and board.state == "connected")
        hub.send(b"sensors", b"not json")
        hub.send(b"sensors", message(), retained=True)
        hub.send(b"sensors", message())
        hub.send(b"start", b"start")
        assert wait_for(lambda: bool(hub.published))
        assert hub.published == [("init", b'{"plant_id": 7}')]
        assert (service.recorder.stored, service.recorder.refused) == (1, 1)
        port = hub.port
    assert wait_for(lambda: board.state != "connected")
    assert any("broker" in problem for problem in service.health()["problems"])
    with broker(port):
        assert wait_for(lambda: board.state == "connected", 15)
        board.stop()
    service.stop()


def test_a_broker_that_is_away_at_the_start_is_no_error(tmp_path: Path) -> None:
    with broker() as hub:
        port = hub.port
    service = make_service(tmp_path)
    service.source = Board(service.recorder, Mqtt(port=port), plant_id=1)
    service.start()
    assert wait_for(lambda: "no broker" in service.source.state)
    assert service.talk("Hello").reply.text
    assert service.stop()


def test_a_moment_that_takes_too_long_is_given_up_and_the_life_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "STOP_WAIT", 0.2)
    first = make_service(tmp_path)
    first.recorder.on_message(message())
    first.talk("Remember me.")
    first.store.close()

    model = SlowModel()
    second = make_service(tmp_path, first._clock, model=model)
    before = second.life.state
    assert before == first.life.state
    second.start()
    talking = threading.Thread(target=second.talk, args=("Too late.",), daemon=True)
    talking.start()
    assert model.asked.wait(5)
    assert not second.stop()

    # The process would end here, with the model still thinking
    third = make_service(tmp_path, first._clock)
    assert third.life.state == before
    assert [moment.situation.event.message for moment in third.store.moments()][-1] == "Remember me."
    third.stop()
    model.release.set()
    talking.join(5)
    with pytest.raises(BusyError):
        second.talk("And I?")
    second.store.close()


def test_a_silent_board_is_noticed_and_ticks_go_on(tmp_path: Path) -> None:
    clock = HandClock()
    service = make_service(tmp_path, clock)
    assert service.look()  # before any reading
    assert "no reading has ever arrived" in service.health()["problems"]
    service.recorder.on_message(message())
    service.look()
    clock.pass_(minutes=40)
    service.look()
    health = service.health()
    assert health["last_reading_age_seconds"] == 2400
    assert "the last reading is 40 minutes old" in health["problems"]
    for _ in range(6):  # it goes on looking; hours without a look would be a gap
        clock.pass_(minutes=40)
        service.look()
    assert service.store.moments()[-1].situation.event.kind == EventKind.QUIET
    assert not any(need.reliable for need in service.store.moments()[-1].situation.body.needs)
    service.stop()


def test_a_failed_moment_is_reported_and_waits_longer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service, tried = make_service(tmp_path), []

    def broken(_: object) -> None:
        tried.append(1)
        msg = "disk full"
        raise StoreError(msg)

    monkeypatch.setattr(service.life, "tick", broken)
    service.start()
    assert wait_for(lambda: len(tried) == 3)
    assert not wait_for(lambda: len(tried) > 6, 0.5)  # without waiting longer there would be 25 tries
    assert "disk full" in service.health()["last_error"]["text"]
    assert service.stop()


def test_a_clock_that_goes_back_does_not_undo_time(tmp_path: Path) -> None:
    clock = HandClock()
    service = make_service(tmp_path, clock)
    service.talk("One")
    clock.pass_(hours=-2)
    service.talk("Two")
    first, second = service.store.moments()
    assert second.time >= first.time
    assert "the clock is behind the last moment" in service.health()["problems"]
    service.stop()


def test_too_many_talkers_are_sent_away(tmp_path: Path) -> None:
    model = SlowModel()
    service = make_service(tmp_path, model=model)
    threads = [threading.Thread(target=service.talk, args=(f"Hello {number}",)) for number in range(service_module.MOST_TALKING)]
    for thread in threads:
        thread.start()
    assert wait_for(lambda: service._talking._value == 0)
    with pytest.raises(BusyError):
        service.talk("Me too")
    model.release.set()
    for thread in threads:
        thread.join(5)
    assert len(service.store.moments()) == service_module.MOST_TALKING
    service.stop()


def test_a_copy_a_day_and_a_few_kept(tmp_path: Path) -> None:
    clock = HandClock()
    service = make_service(tmp_path, clock, backups_kept=3)
    service.talk("Hello")
    folder = service.config.backups
    folder.mkdir()
    (folder / "plant-2024-01-01.db.partial").touch()
    (folder / "holiday.db").touch()
    for _ in range(5):
        assert service.copy_if_due()
        assert not service.copy_if_due()
        clock.pass_(days=1)
    names = sorted(path.name for path in folder.iterdir() if not path.name.endswith(("-wal", "-shm")))
    assert names == ["holiday.db", "plant-2025-06-03.db", "plant-2025-06-04.db", "plant-2025-06-05.db"]
    with SqliteStore(folder / names[-1], "plant") as copy:
        assert copy.load_state() == service.life.state
    service.stop()


def test_copies_go_to_another_device_too(tmp_path: Path) -> None:
    clock, stick = HandClock(), tmp_path / "stick" / "ian"
    service = make_service(tmp_path / "life", clock, backup_folder=stick)
    service.talk("Hello")
    with pytest.raises(StoreError, match="plugged in"):
        service.copy_if_due()
    assert not stick.exists()  # or it would fill the disk of the life instead
    assert (service.config.backups / "plant-2025-06-01.db").exists()
    stick.mkdir(parents=True)
    assert service.copy_if_due() == stick / "plant-2025-06-01.db"
    assert service.copy_if_due() is None
    with SqliteStore(stick / "plant-2025-06-01.db", "plant") as copy:
        assert copy.load_state() == service.life.state
    service.stop()


def test_a_life_is_lived_once_at_a_time(tmp_path: Path) -> None:
    with LifeLock(tmp_path / "plant.db"):
        with pytest.raises(ConfigError, match="already"):
            LifeLock(tmp_path / "plant.db")
        LifeLock(tmp_path / "other.db").release()
    LifeLock(tmp_path / "plant.db").release()


def test_the_rhythm_of_the_board_with_restarts(tmp_path: Path) -> None:
    clock = HandClock(load_scenario("bad_week").starts_at)
    service = make_service(tmp_path, clock, model=FakeModel())
    sent = taps = 0
    for number, step in enumerate(islice(Simulator(load_scenario("bad_week", 10), 1).run(), 6 * 60 * 2 + 150)):
        clock.time = step.time
        if number % 200 == 199:
            assert service.stop()
            service = make_service(tmp_path, clock, model=FakeModel())
        if number % 50 == 3:
            service.recorder.on_shock()
            taps += 1
        assert service.recorder.on_message(json.dumps(step.message).encode())
        sent += 1
        assert service.look()
    assert count(service) == sent
    stored = service.store.between(clock() - DAY, clock())
    assert sum(one.values[Sensor.SHOCKS] for one in stored) == taps
    assert service.store.moments()
    assert service.last_error is None
    service.stop()
