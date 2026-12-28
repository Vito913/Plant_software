"""Keeps one life going: looks at the body at a steady pace, lets people talk, copies the life daily, and ends cleanly.

Threads, and what each may wait for:

    board (paho)   stores readings; only for the disk
    life           looks at the body, may wait long for a judge or model
    web, one each  reads without waiting; talking waits for its turn
    care           the daily copy
    discord, three if it is on; talking waits for its turn, as on the web

Only one thread at a time lives a moment: the one that holds `_turn`.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
import fcntl
import logging
from pathlib import Path
import re
import shutil
import threading
import time
from typing import IO, TYPE_CHECKING, Any, Final, Protocol, Self
from zoneinfo import ZoneInfo

from src.inner_life.moment import Life
from src.inner_life.ports import Group, ServiceError, World
from src.inner_life.store import SqliteStore, StoreError
from src.inner_life.types import LifeState, Moment, OwnTurn
from src.utils.logging_config import get_component_logger

from .board import Source
from .config import ConfigError, LivingConfig
from .ledger import Ledger
from .neighbours import Neighbours
from .outside import KEPT_FOR_TALKS, Outside
from .recorder import Recorder
from .seeing import Photo, describe
from .unasked import said_unasked
from .world import EmptyWorld, WaterCan

if TYPE_CHECKING:
    from .discord import Discord
    from .home import HomeRoom

LONGEST_PAUSE: Final = 600.0  # seconds between two tries when moments fail, because each try can cost money
MOST_TALKING: Final = 4  # people answered or waiting at once
TALK_WAIT: Final = 120.0  # seconds that a person's words wait for their turn
PLANT_WAIT: Final = 5.0  # seconds that the words of another plant wait; it can try again
TALK_LULL: Final = timedelta(minutes=5)  # after a person's words, in which no other plant is let in
STOP_WAIT: Final = 8.0  # seconds that a moment in progress gets to end
CARE_EVERY: Final = 60.0  # seconds
COPY_AGAIN: Final = 3600.0  # seconds before a failed copy is tried again
STUCK_AFTER: Final = 1800.0  # seconds in one moment that no slow service explains
SLOW_LOOKS: Final = 1.0  # seconds between two looks while a simulated day runs at real speed
OWN_TIME_EVERY: Final = 60.0  # real seconds between two turns of its own, because each costs money
LONGEST_REST: Final = 3600.0  # real seconds before a failed turn is tried again
STEP_SLOW: Final = 20.0  # real seconds at real speed for each thing it does in a simulated day
ASLEEP_FROM: Final = timedelta(hours=1)  # without a look, after which the time in between counts as not lived
SPARE_BYTES: Final = 200_000_000  # that a copy must leave free


class BusyError(Exception):
    """The plant cannot listen now; the text says why."""


class Pace(Protocol):
    """A clock that usually runs fast, as in the dry mode, and slows down while somebody talks."""

    usual_speed: float
    is_answering: bool  # the present moment is one in which a person spoke

    @property
    def speed(self) -> float:
        """Seconds that pass in one real second at present."""
        ...

    @property
    def seconds_slow(self) -> float:
        """Real seconds until it runs fast again."""
        ...

    def slow_down(self, seconds: float = ...) -> None:
        """Run at real speed for some real seconds, by default until nobody talks for a while."""
        ...


@contextmanager
def _held(place: threading.Lock | threading.Semaphore, why_not: str) -> Iterator[None]:
    """Take a place without waiting for it.

    Raises:
        BusyError: There is none
    """
    if not place.acquire(blocking=False):
        raise BusyError(why_not)
    try:
        yield
    finally:
        place.release()


class LifeLock:
    """Makes sure that one process at a time lives a life. The system frees the lock when the process ends in any way."""

    def __init__(self, life_file: Path) -> None:
        """Take the lock.

        Raises:
            ConfigError: Another process has it
        """
        path = life_file.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: IO[str] = path.with_name(f"{path.name}.lock").open("a", encoding="utf-8")  # never deleted, or two could hold it
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._file.close()
            msg = f"{life_file} is already being lived by another process"
            raise ConfigError(msg) from error

    def release(self) -> None:
        """Let go."""
        self._file.close()

    def __enter__(self) -> Self:
        """Hold the lock."""
        return self

    def __exit__(self, *_: object) -> None:
        """Let go."""
        self.release()


class Service:  # noqa: PLR0904 - each is something that the page, Discord or another plant can ask
    """One living plant. `start` it, and `stop` it once."""

    def __init__(
        self,
        life: Life,
        store: SqliteStore,
        recorder: Recorder,
        source: Source,
        outside: Outside,
        ledger: Ledger,
        *,
        config: LivingConfig,
        clock: Callable[[], datetime],
        stopping: threading.Event,
        pace: Pace | None = None,
        world: World | None = None,
        neighbours: Neighbours | None = None,
        water: WaterCan | None = None,
        simulation: "HomeRoom | None" = None,
    ) -> None:
        """Join the parts; nothing runs yet.

        `stopping` is shared with whatever has to give up when the service ends. `pace` is the clock of a simulated life,
        `world` holds what the plant can use by itself, `neighbours` are the plants that it can talk with, and
        `water` is what people can water it with from the page, `simulation` the room of which they can turn the knobs.
        """
        self.pace = pace
        self.life = life
        self.store = store
        self.recorder = recorder
        self.source = source
        self.outside = outside
        self.config = config
        self.stopping = stopping
        self.last_error: tuple[datetime, str] | None = None
        self.last_copy: str | None = None
        self.on_said: Callable[[str, str | None], None] | None = None  # gets unasked words and for whom; must return at once
        self.discord: Discord | None = None
        self.group: Group | None = None  # the people in its channel
        self.water = water
        self.simulation = simulation
        self._clock = clock
        self._awake_until = self._last_sign()  # the last time of which it is known that it lived
        self.world = world or EmptyWorld()
        self._is_called = threading.Event()  # a person waits to talk
        self._waiting = 0  # how many do
        self._waiting_lock = threading.Lock()
        self.neighbours = neighbours or Neighbours(config, ledger=ledger, today=lambda: clock().date())
        self.neighbours.is_wanted = lambda: self._is_called.is_set() or stopping.is_set()
        self._with_plant = threading.Lock()  # one other plant at a time
        self._showing = threading.Lock()  # one photo at a time
        self._own_after = 0.0  # when the next turn of its own may begin, on the clock that never goes back
        self._own_failures = 0
        self._own_problem: str | None = None
        self._ledger = ledger
        self._zone = ZoneInfo(life.comfort.timezone)
        self._turn = threading.Lock()
        self._talking = threading.BoundedSemaphore(MOST_TALKING)
        self._began = time.monotonic()
        self._looked = self._began  # when the life thread last finished a look
        self._look_ms = 0.0
        self._last_judge: tuple[str | None, str | None] = (None, None)  # who answered last, and what went wrong
        self._last_words: str | None = None  # why the model gave none
        self._copy_after = 0.0
        self._logger = get_component_logger(component="living", name="service", level=logging.INFO)
        self._threads = [
            threading.Thread(target=self._live, name="life", daemon=True),
            threading.Thread(target=self._take_care, name="care", daemon=True),
        ]

    # ---------- begin and end ----------

    def start(self) -> None:
        """Begin to record and to live."""
        self._logger.info("%s wakes up; judge: %s, model: %s", self.config.life_id, self.outside.judge.name, self.outside.model.name)
        self.source.start()
        for thread in self._threads:
            thread.start()

    def stop(self) -> bool:
        """End. Recording goes on until the moment in progress has ended; False when that took too long and it is given up.

        A moment that is given up was never saved, so the life continues from the one before.
        """
        self.stopping.set()
        has_turn = self._turn.acquire(timeout=STOP_WAIT)
        self.source.stop()
        if not self.recorder.flush():
            self._logger.error("%d readings could not be stored", self.recorder.unsaved)
        if has_turn:  # and kept, so that nobody lives a moment after this
            self.store.close()
            self._ledger.close()
        else:
            self._logger.warning("a moment took too long and is given up")
        self._logger.info("%s sleeps", self.config.life_id)
        return has_turn

    # ---------- living ----------

    def now(self) -> datetime:
        """Return the present, never before the last moment: a clock that was set back must not undo time."""
        now, state = self._clock(), self.life.state
        return max(now, state.mood.updated) if state else now

    def _last_sign(self) -> datetime | None:
        """Return when the life was last awake before this start. A new life never was."""
        state = self.life.state
        if state is None:
            return None
        reading = self.store.latest(self._clock())
        return max(state.mood.updated, reading.time) if reading else state.mood.updated

    def _wake_up(self) -> None:
        """Keep that a time in which the program or the computer was off was not lived. A simulated day jumps by itself."""
        now, before = self.now(), self._awake_until
        if self.pace is None and before and now - before > ASLEEP_FROM:
            self.life.sleep_through(before, now)
            self._logger.info("not awake from %s to %s; that time is a gap", before, now)
        self._awake_until = now

    def _live(self) -> None:
        failures = 0
        while not self.stopping.wait(min(LONGEST_PAUSE, self._tick() * 2**failures)):
            failures = 0 if self.look() else min(failures + 1, 20)
            if not failures and self.is_own_time():
                self.take_own_turn()

    def _tick(self) -> float:
        is_slow = self.pace is not None and self.pace.seconds_slow > 0
        return max(SLOW_LOOKS, self.config.tick_seconds) if is_slow else self.config.tick_seconds

    def listen(self) -> None:
        """Somebody talks or types: let a simulated day run at real speed for a while. The real plant needs nothing."""
        if self.pace:
            self.pace.slow_down()

    def look(self) -> bool:
        """Look at the body once, and live what happened. False when that failed; the life is then unchanged."""
        with self._turn:
            if self.stopping.is_set():
                return True
            began, before = time.monotonic(), self.life.state
            try:
                self._wake_up()
                self._remember_answers(self.life.tick(self.now()))
                self._pass_on(before)
            except Exception as error:  # noqa: BLE001 - whatever failed, the plant tries again later
                self.note_error("a moment failed", error)
                return False
            finally:
                self._looked = time.monotonic()
                self._look_ms = 1000 * (self._looked - began)
        return True

    def is_own_time(self) -> bool:
        """Tell whether the plant wanted to wake up by now, and may."""
        state = self.life.state
        if state is None or self.outside.mind is None or time.monotonic() < self._own_after:
            return False
        return state.wakes_at is None or state.wakes_at <= self.now()

    def take_own_turn(self) -> OwnTurn | None:
        """Let the plant do what it wants until it sleeps. None when it could not; it is then as before, and tries later."""
        mind = self.outside.mind
        if mind is None:
            return None

        def may_go_on() -> bool:
            self._slow_for_own_time()
            return not self.stopping.is_set() and not self._is_called.is_set()  # people come first

        with self._turn:
            if self.stopping.is_set():
                return None
            self._slow_for_own_time()
            before = self.life.state
            try:
                self._wake_up()
                messenger = self.neighbours if self.neighbours.names() else None
                turn = self.life.own_turn(
                    self.now(), mind=mind, world=self.world, messenger=messenger, group=self.group, may_go_on=may_go_on,
                )
                self._pass_on(before)
            except Exception as error:  # noqa: BLE001 - whatever failed, the plant tries again later
                self._own_failures += 1
                self._own_problem = f"{type(error).__name__}: {str(error)[:300]}"
                self._own_after = time.monotonic() + min(LONGEST_REST, OWN_TIME_EVERY * 2**self._own_failures)
                self._logger.warning("no time of its own: %s", self._own_problem)
                return None
            finally:
                self._looked = time.monotonic()
        self._own_failures, self._own_problem = 0, None
        self._own_after = time.monotonic() + OWN_TIME_EVERY
        if any(act.action in {"say", "poll"} and act.is_done and not self.neighbours.called(act.to) for act in turn.acts):
            self.listen()  # so that somebody can read it and answer
        return turn

    def _pass_on(self, before: LifeState | None) -> None:
        """Hand on what was just said unasked, now that it is saved."""
        if self.on_said:
            for text, to in said_unasked(before, self.life.state, self.now(), self.life.settings):
                self.on_said(text, to)

    def _slow_for_own_time(self) -> None:
        if self.pace:
            self.pace.slow_down(STEP_SLOW)

    def check(self, message: str, *, may_be_blank: bool = False) -> None:
        """Raise ValueError when a message is blank, too long, or holds half a character, which could be answered but not saved."""
        if not (may_be_blank or message.strip()):
            msg = "a message needs words"
            raise ValueError(msg)
        if any("\ud800" <= letter <= "\udfff" for letter in message):
            msg = "a message holds a broken character"
            raise ValueError(msg)
        if len(message) > self.config.http.message_limit:
            msg = f"a message can have at most {self.config.http.message_limit} characters"
            raise ValueError(msg)

    def talk(self, message: str, who: str | None = None, *, to: str | None = None, **how: bool) -> Moment:
        """Say something to the plant and return the moment with its answer. Waits while it is busy with another moment.

        `how` can hold `is_vouched`, `can_nod`, `is_overheard` and `is_addressed`; these and `to` are as in `Life.hear`.

        Raises:
            ValueError: The message is blank or too long
            BusyError: Too many people talk, the wait was too long, or the service is stopping
        """
        self.check(message)
        self.listen()
        with _held(self._talking, "too many people talk to the plant at once"):
            return self._answer(message, who, None, to=to, **how)

    def join_later(self, who: str | None, text: str, is_still_open: Callable[[], bool] = lambda: True) -> Moment | None:
        """Let the plant look again at something that `who` asked everybody and nobody answered. None when it says nothing.

        `is_still_open` is as in `Life.join_later`.

        Raises:
            BusyError: As in `talk`
        """
        with _held(self._talking, "too many people talk to the plant at once"), self._turn_of_a_person():
            self._wake_up()
            with self._answering():
                moment = self.life.join_later(self.now(), who, text, is_still_open)
            self._remember_answers(moment)
            if moment:
                self.listen()  # so that it can be read and answered
            return moment

    def notice(self, text: str, *, is_answer: bool = False) -> None:
        """Let the plant notice something that happened in its channel. Raises as `talk` does."""
        with self._turn_of_a_person():
            self._wake_up()
            self.life.notice(text, self.now(), is_answer=is_answer)

    def notice_sign(self, who: str, *, is_kind: bool) -> None:
        """Let the plant see that somebody liked its words, or did not. Raises as `talk` does."""
        with self._turn_of_a_person():
            self._wake_up()
            self.life.notice_sign(self.now(), who, is_kind=is_kind)

    def _answer(self, message: str, who: str | None, seen: str | None, **how: bool | str | None) -> Moment:
        with self._turn_of_a_person():
            moment = self._hear(message, who, seen, **how)
            self._remember_answers(moment)
            self.listen()  # again, because an answer can take long and has to be read
            return moment

    @contextmanager
    def _turn_of_a_person(self) -> Iterator[None]:
        """Take the turn for a person: its own time and other plants give way.

        Raises:
            BusyError: The wait was too long, or the service is stopping
        """
        with self._waiting_lock:
            self._waiting += 1
            self._is_called.set()
        try:
            has_turn = self._turn.acquire(timeout=TALK_WAIT)
        finally:
            with self._waiting_lock:
                self._waiting -= 1
                if not self._waiting:
                    self._is_called.clear()
        if not has_turn:
            msg = "the plant is busy with another moment"
            raise BusyError(msg)
        try:
            self._refuse_when_stopping()
            yield
        finally:
            self._turn.release()

    def _refuse_when_stopping(self) -> None:
        if self.stopping.is_set():
            msg = "the plant is going to sleep"
            raise BusyError(msg)

    def show(self, photo: Photo, message: str = "", who: str | None = None, *, to: str | None = None, **how: bool) -> Moment:
        """Hold up a photo, with or without words, and return the moment with the answer. Looking at it costs one call more.

        `to` and `how` are as in `talk`.

        Raises:
            ValueError: The words are too long
            BusyError: As in `talk`, or another photo is being looked at
            ServiceError: Nobody could look at the photo; nothing has happened then
        """
        self.check(message, may_be_blank=True)
        if self.outside.eyes is None:
            raise ServiceError(self.outside.how_to_speak or "it cannot see photos")
        self.listen()
        with _held(self._talking, "too many people talk to the plant at once"):
            with self._turn_of_a_person():
                pass  # looking is paid for, so first see that the plant has time; others may talk while it looks
            with _held(self._showing, "it is still looking at another photo"):
                seen = describe(photo, self.outside.eyes)
            return self._answer(message, who, seen, to=to, **how)

    def hear_plant(self, message: str, name: str) -> Moment:
        """Let another plant say something. It never waits long, and never comes between the plant and a person.

        Raises:
            ValueError: The message is blank or too long
            BusyError: The plant has no time for it now, or heard enough of it today
        """
        self.check(message)
        msg = "the plant is busy"
        busy = BusyError(msg)
        if not self._with_plant.acquire(blocking=False):
            raise busy
        try:
            end = time.monotonic() + PLANT_WAIT
            while not self._turn.acquire(timeout=0.05):
                if self._is_needed_elsewhere() or time.monotonic() > end:
                    raise busy
            try:
                if self._is_needed_elsewhere() or self._is_with_person():
                    raise busy
                if not self.neighbours.may_come_in(name):
                    enough = f"{name} said enough for today"
                    raise BusyError(enough)
                self._slow_for_own_time()
                moment = self._hear(message, name, None)
                self._remember_answers(moment)
                self._slow_for_own_time()
                return moment
            finally:
                self._turn.release()
        finally:
            self._with_plant.release()

    def _is_needed_elsewhere(self) -> bool:
        return self.neighbours.is_calling or self._is_called.is_set() or self.stopping.is_set()

    def _is_with_person(self) -> bool:
        """Whether a person spoke to it a moment ago and may do so again, so that another plant would make them wait."""
        state = self.life.state
        spoken = [line.time for line in state.talk if line.speaker == "person" and not line.is_overheard] if state else []
        return bool(spoken) and self.now() - spoken[-1] < TALK_LULL

    def give_water(self, name: str | None = None) -> Moment:
        """Let somebody water the plant from the page, and return the moment in which it notices.

        Raises:
            WaterError: The soil is wet, or there was enough today
            ServiceError: There is nothing here to water it with
            BusyError: The wait was too long, or the service is stopping
        """
        if self.water is None:
            msg = "nobody can water it from here"
            raise ServiceError(msg)
        with _held(self._talking, "too many people talk to the plant at once"), self._turn_of_a_person():
            self._wake_up()
            self.water.give()
            moment = self.life.receive_water(self.now(), name)
            self._remember_answers(moment)
            return moment

    def forget(self, name: str, text: str) -> bool:
        """Forget something that somebody told about themselves; False when it did not know that.

        Raises:
            BusyError: The wait was too long, or the service is stopping
        """
        with self._turn_of_a_person():
            return self.life.forget(name, text)

    def forget_everything(self, name: str) -> bool:
        """Forget all that somebody told about themselves, with their jokes, photos and scores; False when there was nothing.

        Raises:
            BusyError: The wait was too long, or the service is stopping
        """
        with self._turn_of_a_person():
            return self.life.forget_everything(name)

    def _hear(self, message: str, who: str | None, seen: str | None, **how: bool | str | None) -> Moment:
        self._wake_up()
        with self._answering():
            return self.life.hear(message, self.now(), who, seen=seen, **how)

    @contextmanager
    def _answering(self) -> Iterator[None]:
        """Let the clock of a simulated life know that somebody waits for words."""
        if self.pace:
            self.pace.is_answering = True
        try:
            yield
        finally:
            if self.pace:
                self.pace.is_answering = False

    def _remember_answers(self, moment: Moment | None) -> None:
        """Keep how judge and model did, for the health report."""
        if moment is None:
            return
        judged = [note for note in moment.notes if note.startswith(("no judgement", "judged by", "no reflection"))]
        if moment.judgement or judged:
            self._last_judge = (moment.judgement.judge if moment.judgement else None, "; ".join(judged) or None)
        stories = [note for note in moment.notes if note.startswith("a memory without a story") and KEPT_FOR_TALKS not in note]
        if moment.reply and (moment.reply.text or moment.reply.reason.startswith("no words")) and KEPT_FOR_TALKS not in moment.reply.reason:
            # A cry for help gets a fixed line when the model fails, so a text alone does not show that it works
            self._last_words = moment.reply.reason if moment.reply.reason.startswith("no words") else None
        if stories:
            self._last_words = stories[-1]

    def note_error(self, what: str, error: Exception) -> None:
        """Log an error and show it in the health report."""
        self.last_error = (self._clock(), f"{what}: {type(error).__name__}: {str(error)[:300]}")
        self._logger.error("%s", what, exc_info=error)

    # ---------- the daily copy ----------

    def _take_care(self) -> None:
        while True:
            if time.monotonic() >= self._copy_after:
                try:
                    self.copy_if_due()
                except (StoreError, OSError) as error:
                    self._copy_after = time.monotonic() + COPY_AGAIN
                    self.note_error("no daily copy", error)
            if self.stopping.wait(CARE_EVERY):
                return

    def copy_if_due(self) -> Path | None:
        """Copy the life once a day beside it, and to the other device if there is one. Never makes the plant wait.

        Raises:
            StoreError: A copy failed, or the other device is not there; the older copies stay
        """
        self.config.backups.mkdir(parents=True, exist_ok=True)
        made = self._copy_to(self.config.backups)
        if other := self.config.other_backups:
            if not other.is_dir():  # never made here: without the stick it would only be one more folder on the same disk
                msg = f"{other} is not there; is the other device plugged in?"
                raise StoreError(msg)
            made = self._copy_to(other) or made
        return made

    def _copy_to(self, folder: Path) -> Path | None:
        """Copy the life to a folder unless today's copy is there, and throw away the oldest ones."""
        life_id = self.config.life_id
        target = folder / f"{life_id}-{self._clock().astimezone(self._zone).date()}.db"
        if target.exists():
            self.last_copy = target.name
            return None
        if shutil.disk_usage(folder).free < self.store.path.stat().st_size + SPARE_BYTES:
            msg = f"{folder} has too little space for another copy"
            raise StoreError(msg)
        self.store.backup(target)
        self.last_copy = target.name
        mine = re.compile(rf"{re.escape(life_id)}-\d{{4}}-\d\d-\d\d\.db(\.partial)?")
        copies = sorted(path for path in folder.iterdir() if mine.fullmatch(path.name))
        for old in [path for path in copies if path.suffix == ".partial"]:
            old.unlink(missing_ok=True)  # left by a crash
        for old in [path for path in copies if path.suffix == ".db"][: -self.config.backups_kept]:
            old.unlink(missing_ok=True)
        self._logger.info("copied the life to %s", target)
        return target

    # ---------- health ----------

    @property
    def is_alive(self) -> bool:
        """Whether the life thread still looks at the body. A silent board or a slow model does not make it dead."""
        return self._threads[0].is_alive() and time.monotonic() - self._looked < STUCK_AFTER

    def health(self) -> dict[str, Any]:
        """Tell how the service does, without waiting for a moment in progress."""
        clock, state, arrival = self._clock(), self.life.state, self.recorder.last_arrival
        reading = self.store.latest(clock)
        age = (clock - reading.time).total_seconds() if reading else None
        judge, words = self._last_judge, self._last_words
        problems = [
            "the life thread stands still" if not self.is_alive else "",
            f"broker: {self.source.state}" if self.source.state != "connected" else "",
            "no reading has ever arrived" if age is None else "",
            f"the last reading is {round(age / 60)} minutes old" if age and age > 60 * self.life.settings.stale_minutes else "",
            f"{self.recorder.unsaved} readings wait for the disk" if self.recorder.unsaved else "",
            f"model: {self.outside.model_reason or words}" if self.outside.model_reason or words else "",
            f"judge: {judge[1]}" if judge[1] else "",
            f"its own time: {self._own_problem}" if self._own_problem else "",
            f"discord: {self.discord.problem}" if self.discord and self.discord.problem else "",
            "the clock is behind the last moment" if state and state.mood.updated - clock > timedelta(minutes=1) else "",
            f"last error: {self.last_error[1]}" if self.last_error else "",
        ]
        return {
            "alive": self.is_alive,
            "problems": [problem for problem in problems if problem],
            "life": self.config.life_id,
            "name": self.config.name,
            "message_limit": self.config.http.message_limit,
            "time": clock.astimezone(self._zone),
            "running_seconds": round(time.monotonic() - self._began),
            "last_reading_age_seconds": None if age is None else round(age, 1),
            "readings": {
                "stored": self.recorder.stored,
                "refused": self.recorder.refused,
                "waiting_for_disk": self.recorder.unsaved,
                "waiting_taps": self.recorder.waiting_taps,
                "last_arrival": arrival,
                "last_problem": _dated(self.recorder.last_problem),
            },
            "broker": self.source.state,
            "judge": {
                "name": self.outside.judge.name,
                "why_only_rules": self.outside.judge_reason,
                "last": judge[0],
                "last_problem": judge[1],
            },
            "model": {
                "name": self.outside.model.name,
                "why_silent": self.outside.model_reason,
                "last_problem": words,
                "how_to_speak": self.outside.how_to_speak,
            },
            "pace": self.pace and {
                "speed": self.pace.speed,
                "usual_speed": self.pace.usual_speed,
                "seconds_slow": round(self.pace.seconds_slow),
            },
            "paid_calls_ever": self._ledger.calls_ever(),
            "paid_calls_today": {
                name: {"used": self.outside.used(name), "limit": limit} for name, limit in self.outside.limits.items()
            },
            "neighbours": {
                "names": self.neighbours.names(), "messages_sent_today": self.neighbours.sent_today, "limit": self.neighbours.limit,
            },
            "discord": self.discord.health() if self.discord else None,
            "can_see": self.outside.eyes is not None,
            "can_water": self.water is not None,
            "can_turn_knobs": self.simulation is not None,
            "last_look_ms": round(self._look_ms, 1),
            "memory_mb": memory_mb(),
            "last_copy": self.last_copy,
            "last_error": _dated(self.last_error),
        }


def _dated(event: tuple[datetime, str] | None) -> dict[str, Any] | None:
    return {"time": event[0], "text": event[1]} if event else None


def memory_mb() -> float | None:
    """Return the memory that this process uses now, in MB; None where the system does not tell."""
    try:
        lines = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    return next((round(int(line.split()[1]) / 1024, 1) for line in lines if line.startswith("VmRSS")), None)
