"""Stores every reading as soon as it arrives, whatever the being is doing.

It never waits for a judge or a language model, only for the disk. The board sends taps on a topic of their own, so
they are counted here and go into the next reading that is stored.
"""

from collections import deque
from collections.abc import Callable
from datetime import datetime
import json
import logging
import sqlite3
import threading
from typing import Any, Final

from src.inner_life.ports import LifeStore
from src.inner_life.senses import read_message, with_shocks
from src.inner_life.store import StoreError, from_micros, to_micros
from src.inner_life.types import Reading
from src.utils.logging_config import get_component_logger

from .ledger import Ledger, Taps

LARGEST_MESSAGE: Final = 10_000  # bytes; the board sends about 250
MOST_UNSAVED: Final = 8640  # readings kept in memory while the disk fails: a day


class Recorder:
    """Takes in what the board sends. Any thread may call it; it raises nothing."""

    def __init__(self, store: LifeStore, ledger: Ledger, *, plant_id: int, clock: Callable[[], datetime]) -> None:
        """Take up the taps that were waiting when the service last stopped.

        Args:
            store: The life
            ledger: Keeps waiting taps over a restart
            plant_id: Readings that name another plant are refused
            clock: Gives the time of arrival
        """
        self.stored = 0
        self.refused = 0
        self.last_arrival: datetime | None = None
        self.last_problem: tuple[datetime, str] | None = None
        self._store = store
        self._ledger = ledger
        self._plant_id = plant_id
        self._clock = clock
        self._lock = threading.Lock()
        self._unsaved: deque[tuple[Reading, int]] = deque()  # with the taps that belong to each
        self._has_failed = False
        self._logger = get_component_logger(component="living", name="recorder", level=logging.INFO)
        self._taps = self._taps_left()

    def _taps_left(self) -> int:
        """Return the taps in no stored reading, also when the program died between storing and counting."""
        taps = self._ledger.taps()
        if taps.given and taps.given_at is not None:
            time = from_micros(taps.given_at)
            if self._store.between(time, time):
                return taps.waiting - taps.given
        return taps.waiting

    @property
    def waiting_taps(self) -> int:
        """Taps that are not in a stored reading yet."""
        return self._taps + sum(count for _, count in tuple(self._unsaved))

    @property
    def unsaved(self) -> int:
        """Readings that could not be stored yet, because the disk failed."""
        return len(self._unsaved) if self._has_failed else 0

    def on_shock(self) -> None:
        """Count a tap."""
        with self._lock:
            self._taps += 1
            self._keep(Taps(self.waiting_taps))

    def on_message(self, payload: bytes) -> bool:
        """Store a reading; False when it was refused, was already there, or has to wait for the disk."""
        now = self._clock()
        with self._lock:
            try:
                reading = self._read(payload, now)
            except (ValueError, RecursionError) as error:
                self.refused += 1
                self._report(now, f"a message of the board was refused: {str(error)[:200] or type(error).__name__}")
                return False
            self.last_arrival = now
            if len(self._unsaved) >= MOST_UNSAVED:
                self._taps += self._unsaved.popleft()[1]
            self._unsaved.append((reading, self._taps))
            self._taps = 0
            return self._save(now)

    def flush(self) -> bool:
        """Try once more to store what is waiting for the disk. True when nothing waits."""
        with self._lock:
            self._save(self._clock())
            return not self._unsaved

    def _read(self, payload: bytes, now: datetime) -> Reading:
        if len(payload) > LARGEST_MESSAGE:
            msg = f"it holds {len(payload)} bytes"
            raise ValueError(msg)
        message: Any = json.loads(payload)
        if isinstance(message, dict) and (plant := message.get("plant_id")) not in (None, 0, self._plant_id):  # noqa: PLR6201 - it can be a list
            msg = f"it is about plant {plant!r}, and this is plant {self._plant_id}"
            raise ValueError(msg)
        reading = read_message(message, received_at=now)
        if max(reading.sequence or 0, reading.boot or 0) >= 2**63:
            msg = "seq or boot is too large"
            raise ValueError(msg)
        return reading

    def _save(self, now: datetime) -> bool:
        """Store the waiting readings, oldest first, until one fails. Tells whether the last one was stored."""
        is_new = False
        while self._unsaved:
            reading, count = self._unsaved[0]
            if count:
                self._keep(Taps(self.waiting_taps, count, to_micros(reading.time)))
            try:
                is_new = self._store.add_reading(with_shocks(reading, count))
            except StoreError as error:
                self._has_failed = True
                self._report(now, f"{len(self._unsaved)} readings wait, because the disk failed: {error}")
                return False
            self._unsaved.popleft()
            if is_new:
                self.stored += 1
            else:
                self._taps += count  # the reading was there already, but these taps were not in it
            if count:
                self._keep(Taps(self.waiting_taps))
        self._has_failed = False
        return is_new

    def _keep(self, taps: Taps) -> None:
        try:
            self._ledger.keep_taps(taps)
        except sqlite3.Error as error:
            self._report(self._clock(), f"taps are only counted in memory, because the disk failed: {error}")

    def _report(self, now: datetime, problem: str) -> None:
        self.last_problem = (now, problem)
        self._logger.warning("%s", problem)
