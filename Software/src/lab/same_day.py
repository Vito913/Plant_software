"""The identical day after different pasts: the plant wakes at midnight with its memories and character, nothing else."""

from collections.abc import Sequence
from datetime import datetime, timedelta

from src.inner_life.character import settled
from src.inner_life.config import Settings
from src.inner_life.forgetting import Forgetting
from src.inner_life.ports import LifeStore
from src.inner_life.types import LifeState, Memory, Moment, OwnTurn, Reading, Sensor


class SameDayStore:
    """A life seen from one midnight on; see `ports.LifeStore`. Open a new `Life` on it at that time.

    The past would otherwise reach the day along many ways: mood, exchanges, spoken times, what was already told, how
    long a need has been unmet, trends, "at this time yesterday", and the recent facts that a judge gets. All of them
    come from the saved state, the readings or the moments, so all three begin at `since`. Only memories pass, and
    character, which 'two pasts, same day' holds as born and 'two upbringings' does not.
    """

    def __init__(self, store: LifeStore, since: datetime, settings: Settings) -> None:
        """Look at `store` from `since` on; `settings` are those the plant was born with."""
        self._store = store
        self._since = since
        self._settings = settings
        self.life_id = store.life_id

    @property
    def memory_reads(self) -> int:
        """Memories returned in the whole life, the past included."""
        return self._store.memory_reads

    @property
    def memory_writes(self) -> int:
        """Memories written in the whole life, the past included."""
        return self._store.memory_writes

    def load_state(self) -> LifeState:
        """Return the state of this day. At its start that is a newborn with the character of its past, at rest."""
        state = self._store.load_state()
        if state and state.mood.updated >= self._since:
            return state
        newborn = LifeState.newborn(self._since, self._settings.temperament)
        if state:
            newborn = LifeState.newborn(self._since, settled(self._settings, state.character).temperament)
            newborn = newborn.model_copy(update={"character": state.character})
        return newborn.model_copy(update={"last_night_memory": self._since})  # its last night is already remembered

    def save_state(self, state: LifeState) -> None:
        """Save a state that changed between moments."""
        self._store.save_state(state)

    def add_reading(self, reading: Reading) -> bool:
        """Store a reading."""
        return self._store.add_reading(reading)

    def latest(self, before: datetime) -> Reading | None:
        """Return the newest reading of this day at or before a time."""
        found = self._store.latest(before)
        return found if found and found.time >= self._since else None

    def between(self, start: datetime, end: datetime) -> list[Reading]:
        """Return the readings of this day from start up to and including end."""
        return self._store.between(max(start, self._since), end)

    def value_at(self, sensor: Sensor, time: datetime, *, within_minutes: float = 30) -> float | None:
        """Return the value of one sensor closest to a time, measured on this day."""
        span = timedelta(minutes=within_minutes)
        if time - span >= self._since:
            return self._store.value_at(sensor, time, within_minutes=within_minutes)
        near = [reading for reading in self.between(time - span, time + span) if sensor in reading.values]
        return min(near, key=lambda reading: abs(reading.time - time)).values[sensor] if near else None

    def moments(self, start: datetime | None = None, end: datetime | None = None) -> list[Moment]:
        """Return the moments of this day."""
        return self._store.moments(max(start, self._since) if start else self._since, end)

    def turns(self, limit: int) -> list[OwnTurn]:
        """Return the last turns of its own on this day."""
        return [turn for turn in self._store.turns(limit) if turn.time >= self._since]

    def memories(self) -> list[Memory]:
        """Return every memory, those of the past included."""
        return self._store.memories()

    def save_moment(
        self,
        moment: Moment,
        state: LifeState,
        *,
        new_memories: Sequence[Memory] = (),
        refreshed: Sequence[Memory] = (),
    ) -> None:
        """Save a moment in the life itself."""
        self._store.save_moment(moment, state, new_memories=new_memories, refreshed=refreshed)

    def forget(self, gone: Forgetting, state: LifeState) -> None:
        """Take what somebody wants forgotten out of the life itself."""
        self._store.forget(gone, state)
