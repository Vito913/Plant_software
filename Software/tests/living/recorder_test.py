"""Every reading is stored, and every tap counts once."""

from collections.abc import Iterator
from contextlib import closing
from datetime import timedelta
from pathlib import Path
import sqlite3
import threading

import pytest

from src.inner_life.store import SqliteStore, to_micros
from src.inner_life.types import Reading, Sensor
from src.living.ledger import Ledger, Taps
from src.living.recorder import Recorder

from .parts import HandClock, message


class Bench:
    def __init__(self, folder: Path) -> None:
        self.folder, self.clock = folder, HandClock()
        self.open()

    def open(self) -> None:
        self.store = SqliteStore(self.folder / "plant.db", "plant")
        self.ledger = Ledger(self.folder / "counts.db")
        self.recorder = Recorder(self.store, self.ledger, plant_id=1, clock=self.clock)

    def close(self) -> None:
        self.store.close()
        self.ledger.close()

    def send(self, **changes: object) -> bool:
        self.clock.pass_(seconds=10)
        return self.recorder.on_message(message(**changes))

    def tap(self, times: int = 1) -> None:
        for _ in range(times):
            self.recorder.on_shock()

    @property
    def readings(self) -> list[Reading]:
        return self.store.between(self.clock() - timedelta(days=9), self.clock())

    @property
    def shocks(self) -> list[float]:
        return [reading.values[Sensor.SHOCKS] for reading in self.readings]


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Bench]:
    one = Bench(tmp_path)
    yield one
    one.close()


def test_taps_go_into_the_next_reading_and_without_taps_it_is_zero(bench: Bench) -> None:
    assert bench.send()
    bench.tap(2)
    assert bench.send()
    assert bench.send()
    assert bench.shocks == [0, 2, 0]
    assert bench.recorder.waiting_taps == 0


@pytest.mark.parametrize(
    "broken",
    [b"", b"not json", b"[]", b"\xff\xfe", b"{}", b'{"temperature": "warm"}', b"[" * 9000, b" " * 20_000, message(plant_id=2),
     message(plant_id=[1]), message(seq=2**70, boot=1), b'{"temperature": 1e999, "plant_id": NaN}'],
)  # fmt: skip
def test_a_broken_message_is_refused_and_its_taps_wait(bench: Bench, broken: bytes) -> None:
    bench.tap()
    assert not bench.recorder.on_message(broken)
    assert bench.recorder.refused == 1
    assert bench.recorder.last_problem
    bench.send()
    assert bench.shocks == [1]


@pytest.mark.parametrize("plant", [None, 0, 1])
def test_a_board_without_a_number_is_this_plant(bench: Bench, plant: int | None) -> None:
    assert bench.send(plant_id=plant)


def test_taps_survive_a_restart(bench: Bench) -> None:
    bench.send()
    bench.tap(3)
    bench.close()
    bench.open()
    assert bench.recorder.waiting_taps == 3
    bench.send()
    bench.close()
    bench.open()
    bench.send()
    assert bench.shocks == [0, 3, 0]


@pytest.mark.parametrize("was_stored", [True, False])
def test_dying_while_a_reading_is_stored_counts_no_tap_twice(bench: Bench, was_stored: bool) -> None:
    bench.send()
    time = bench.clock() if was_stored else bench.clock() + timedelta(seconds=10)
    bench.ledger.keep_taps(Taps(waiting=3, given=2, given_at=to_micros(time)))
    bench.close()
    bench.open()
    assert bench.recorder.waiting_taps == (1 if was_stored else 3)


def test_a_failing_disk_loses_nothing(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    real = bench.store.add_reading

    def broken(_: Reading) -> bool:
        msg = "disk I/O error"
        raise sqlite3.OperationalError(msg)

    monkeypatch.setattr(bench.store, "add_reading", broken)
    bench.tap()
    assert not bench.send()
    bench.tap(2)
    assert not bench.send()
    assert (bench.recorder.unsaved, bench.recorder.waiting_taps, bench.ledger.taps().waiting) == (2, 3, 3)
    monkeypatch.setattr(bench.store, "add_reading", real)
    assert bench.recorder.flush()
    assert bench.shocks == [1, 2]
    assert (bench.recorder.stored, bench.recorder.waiting_taps, bench.ledger.taps().waiting) == (2, 0, 0)


def test_a_message_sent_twice_counts_once_and_keeps_new_taps(bench: Bench) -> None:
    bench.send(boot=1, seq=1)
    bench.tap()
    assert not bench.send(boot=1, seq=1)
    bench.send(boot=1, seq=2)
    assert bench.shocks == [0, 1]


def test_two_threads_lose_no_tap(bench: Bench) -> None:
    tapping = [threading.Thread(target=bench.tap, args=(100,)) for _ in range(2)]
    for thread in tapping:
        thread.start()
    for _ in range(60):
        bench.send()
    for thread in tapping:
        thread.join()
    bench.send()
    assert sum(bench.shocks) == 200
    assert len(bench.shocks) == 61


def test_the_limit_of_paid_calls_survives_a_restart(tmp_path: Path) -> None:
    day = HandClock()().date()
    with closing(Ledger(tmp_path / "counts.db")) as ledger:
        assert [ledger.spend("jev", day, 2) for _ in range(2)] == [True, True]
        assert not ledger.spend("off", day, 0)
    with closing(Ledger(tmp_path / "counts.db")) as ledger:
        assert not ledger.spend("jev", day, 2)
        assert ledger.spent("jev", day) == 2
        assert ledger.spend("claude", day, 2)
        assert ledger.spend("jev", day + timedelta(days=1), 2)
