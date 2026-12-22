"""Devices at home: their rest between two uses survives a restart and a failure."""

from datetime import date
from pathlib import Path
import sqlite3

import pytest
import requests

from src.living.config import Device
from src.living.ledger import Ledger
from src.living.world import Home

from .parts import HandClock

STATES = {"on": "http://10.0.0.5/on", "off": "http://10.0.0.5/off"}
RESTS = (False, "The pump was used a moment ago and has to rest.")


def make_home(folder: Path, clock: HandClock) -> Home:
    """Each one opens the file anew, as after a restart."""
    pump = Device(name="pump", what="wets your soil", states=STATES, minutes_between=10, uses_per_day=9)
    return Home((pump,), Ledger(folder / "counts.db"), clock, lambda: date(2026, 12, 22))


def test_a_device_rests_also_after_a_restart_and_a_failed_try(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []

    def fail(_: str, url: str, **__: object) -> requests.Response:
        called.append(url)
        raise requests.ReadTimeout

    monkeypatch.setattr(requests, "request", fail)
    clock = HandClock()
    assert make_home(tmp_path, clock).use("pump", "on") == (False, "The pump did not answer.")
    clock.pass_(minutes=1)
    assert make_home(tmp_path, clock).use("pump", "off") == RESTS
    clock.pass_(minutes=10)
    make_home(tmp_path, clock).use("pump", "off")
    assert called == [STATES["on"], STATES["off"]]
    clock.pass_(days=-9)  # a clock that ran ahead does not block it for days
    make_home(tmp_path, clock).use("pump", "on")
    assert len(called) == 3


def test_a_file_of_the_version_before_still_opens(tmp_path: Path) -> None:
    Ledger(tmp_path / "counts.db").close()
    with sqlite3.connect(tmp_path / "counts.db") as file:
        file.execute("DROP TABLE IF EXISTS used")
        file.execute("INSERT INTO heard VALUES ('discord 1', 7)")
    ledger = Ledger(tmp_path / "counts.db")
    assert ledger.last_heard("discord 1") == 7
    assert ledger.last_used("pump") is None
    ledger.close()
