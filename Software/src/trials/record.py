"""One folder for each trial: what it is in trial.json, then a line in events.jsonl for each thing that happened.

The process that writes a trial holds a lock on it. So a trial whose process died is seen as stopped, whatever it wrote last.
"""

import contextlib
from datetime import UTC, datetime
import fcntl
import os
from pathlib import Path
import re
import time
from typing import IO, Annotated, Any, Final, Literal, Self

from pydantic import AwareDatetime, Field, TypeAdapter

from src.inner_life.types import OwnMind, Shape

ABOUT: Final = "trial.json"
EVENTS: Final = "events.jsonl"
LOCK: Final = "lock"
CALLS: Final = "calls"
NAME: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,60}")
LOCK_TRIES: Final = 10  # somebody who looks whether it runs holds the lock for a moment
LONG_AGO: Final = datetime.min.replace(tzinfo=UTC)

type State = Literal["running", "finished", "stopped", "broken"]


class TrialError(Exception):
    """A trial cannot be written like this; the text says why."""


class About(Shape):
    """What a trial is.

    Attributes:
        started: When it was started, by the real clock
        days: How many simulated days its script has
        script: Digest of the script; trials with the same one can be compared
        most_calls: How many requests to a model it may make
    """

    name: Annotated[str, Field(pattern=f"^{NAME.pattern}$")]
    title: str
    plant: str
    started: AwareDatetime
    days: int
    script: str
    model: str
    most_calls: int


class Said(Shape):
    """Somebody said something, and what the plant did with it.

    Attributes:
        answer: None when it said nothing; `silent` tells why
        impulses: What made it answer like this, strongest first
        notes: The names of its own notes that came to mind
        earlier: Its own answers from before that it looked up for this one
        marks: What else it took from the words, such as "private" or "facts", and whether it took back a claim of its own
    """

    kind: Literal["said"] = "said"
    day: int
    time: AwareDatetime
    who: str
    text: str
    answer: str | None = None
    silent: str = ""
    impulses: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    earlier: tuple[str, ...] = ()
    marks: tuple[str, ...] = ()


class Did(Shape):
    """The plant did something by itself. `is_done` is false when it was refused or failed; `result` tells why."""

    kind: Literal["did"] = "did"
    day: int
    time: AwareDatetime
    action: str
    to: str = ""
    text: str = ""
    why: str = ""
    result: str = ""
    is_done: bool = True


class DayDone(Shape):
    """A simulated day is over, and a trial that stops later goes on after it."""

    kind: Literal["day_done"] = "day_done"
    day: int
    calls: int


class Finished(Shape):
    """The whole script was lived. `mind` is what the plant thought by itself in the end."""

    kind: Literal["finished"] = "finished"
    calls: int
    mind: OwnMind


type Event = Annotated[Said | Did | DayDone | Finished, Field(discriminator="kind")]
_EVENT: Final = TypeAdapter(Event)


# ---------- writing ----------


class Writer:
    """Writes one trial. Use it as a context manager; while it is open, the trial runs."""

    def __init__(self, folder: Path, about: About) -> None:
        """Name the folder of the trial. Nothing is written yet."""
        self.folder = folder
        self.about = about
        self.done_days = 0
        self.calls = 0
        self._lock: IO[str] | None = None
        self._file: IO[bytes] | None = None

    def __enter__(self) -> Self:
        """Begin the trial, or go on after its last whole day.

        Raises:
            TrialError: Another process writes it, it is finished, or it is another trial
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = (self.folder / LOCK).open("a", encoding="utf-8")
        try:
            self._take_lock()
            if (self.folder / ABOUT).exists():
                self._go_on()
            else:
                (self.folder / ABOUT).write_text(self.about.model_dump_json(indent=1), encoding="utf-8")
            self._file = (self.folder / EVENTS).open("ab")
        except BaseException:
            self._lock.close()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        """Let go of the trial."""
        if self._file:
            self._file.close()
        if self._lock:
            self._lock.close()

    def add(self, event: Event) -> None:
        """Write what happened, at once."""
        if self._file is None:
            msg = "the trial is not open"
            raise TrialError(msg)
        self._file.write(event.model_dump_json().encode() + b"\n")
        self._file.flush()

    def note_calls(self, used: int) -> None:
        """Keep how many requests were made, so that a trial that goes on cannot make them again for free."""
        self.calls = used
        (self.folder / CALLS).write_text(str(used), encoding="utf-8")

    def _take_lock(self) -> None:
        for _ in range(LOCK_TRIES):
            with contextlib.suppress(BlockingIOError):
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            time.sleep(0.05)
        msg = f"{self.folder.name} is already running"
        raise TrialError(msg)

    def _go_on(self) -> None:
        try:
            old, events = _about(self.folder), _events(self.folder)
        except (OSError, ValueError) as error:
            msg = f"{self.folder.name} is broken; choose another name"
            raise TrialError(msg) from error
        if any(isinstance(event, Finished) for event in events):
            msg = f"{self.folder.name} is finished; choose another name"
            raise TrialError(msg)
        if (old.script, old.model, old.plant) != (self.about.script, self.about.model, self.about.plant):
            msg = f"{self.folder.name} was begun with another script, model or plant; choose another name"
            raise TrialError(msg)
        self.about = old.model_copy(update={"most_calls": self.about.most_calls})
        (self.folder / ABOUT).write_text(self.about.model_dump_json(indent=1), encoding="utf-8")
        last = max((index for index, event in enumerate(events) if isinstance(event, DayDone)), default=-1)
        whole = events[: last + 1]
        self.done_days = whole[-1].day if whole else 0
        self.calls = _calls(self.folder, whole)
        new = self.folder / f"{EVENTS}.new"
        new.write_bytes(b"".join(event.model_dump_json().encode() + b"\n" for event in whole))
        new.replace(self.folder / EVENTS)


# ---------- reading ----------


def trials_in(folder: Path) -> list[dict[str, Any]]:
    """Tell about every trial in a folder, newest first. One that cannot be read is told as broken."""
    if not folder.is_dir():
        return []
    found = [_told(one)[0] for one in folder.iterdir() if NAME.fullmatch(one.name) and (one / ABOUT).is_file()]
    return sorted(found, key=lambda one: (one["started"] or LONG_AGO, one["name"]), reverse=True)


def read_trial(folder: Path, name: str) -> dict[str, Any] | None:
    """Tell all of one trial, None when there is no trial with that name."""
    if not NAME.fullmatch(name) or not (folder / name / ABOUT).is_file():
        return None
    told, events = _told(folder / name)
    return {**told, "events": events}


def _told(folder: Path) -> tuple[dict[str, Any], list[Event]]:
    is_running = _is_running(folder)  # before the events: one that ends in between is then running for one more look, never "stopped"
    try:
        about, events = _about(folder), _events(folder)
    except (OSError, ValueError):
        nothing = {"title": folder.name, "plant": "", "started": None, "days": 0, "script": "", "model": "", "most_calls": 0}
        return {**nothing, "name": folder.name, "state": "broken", "day": 0, "calls": 0}, []
    is_finished = any(isinstance(event, Finished) for event in events)
    state: State = "finished" if is_finished else "running" if is_running else "stopped"
    day = max((event.day for event in events if not isinstance(event, Finished)), default=0)
    return {**about.model_dump(), "name": folder.name, "state": state, "day": day, "calls": _calls(folder, events)}, events


def _about(folder: Path) -> About:
    return About.model_validate_json((folder / ABOUT).read_text(encoding="utf-8"))


def _events(folder: Path) -> list[Event]:
    """Read the events. What stands after the last line end was not written whole and is left out."""
    try:
        whole, _, _ = (folder / EVENTS).read_bytes().rpartition(b"\n")
    except FileNotFoundError:
        return []
    return [_EVENT.validate_json(line) for line in whole.splitlines()]


def _calls(folder: Path, events: list[Event]) -> int:
    noted = 0
    with contextlib.suppress(OSError, ValueError):
        noted = int((folder / CALLS).read_text(encoding="utf-8"))
    return max([noted, *(event.calls for event in events if isinstance(event, DayDone | Finished))])


def _is_running(folder: Path) -> bool:
    try:
        file = os.open(folder / LOCK, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(file)
    return False
