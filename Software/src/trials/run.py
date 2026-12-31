"""Lets made-up friends talk with the plant for simulated days, and keeps all of it for the page. See _shared/trials.md.

    .venv/bin/python -m src.trials.run my-trial

Free stand-ins speak unless `--paid` is given. A trial that was stopped goes on after its last whole day when it is started again.
It never touches the real life: each trial has a life of its own in its own folder.
"""

import argparse
from datetime import UTC, datetime, timedelta
import hashlib
import logging
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from typing import TYPE_CHECKING, Final, NamedTuple

from src.inner_life.claims import is_noted
from src.inner_life.claude_model import HAIKU, ClaudeModel, load_claude_key
from src.inner_life.config import EASYGOING, Comfort, Switches
from src.inner_life.judges import RulesJudge
from src.inner_life.listening import ModelListener
from src.inner_life.moment import Life
from src.inner_life.ports import Embedder, FormFiller, LanguageModel, Listener, ServiceError, Thing
from src.inner_life.response import feeling_in_words
from src.inner_life.store import LocalEmbedder, SqliteStore, StoreError
from src.inner_life.types import Moment, OwnMind, Reading, Sensor, SensorStatus
from src.lab.stand_ins import StandInEmbedder, StandInModel
from src.utils import get_time
from src.utils.logging_config import get_component_logger

from .record import NAME, About, DayDone, Did, Finished, Said, TrialError, Writer

if TYPE_CHECKING:
    from collections.abc import Callable

SCRIPTS: Final = Path("configs/trials")
FOLDER: Final = Path("~/plant-trials")
START: Final = datetime(2027, 1, 4, 17, 0, tzinfo=UTC)
BETWEEN: Final = timedelta(minutes=2)  # two messages of a day
BREAK: Final = timedelta(minutes=25)  # after the second message of a day the talk begins anew
OWN_TURN: Final = timedelta(hours=4)  # after the start of a day
MOST_CALLS: Final = 260
TEXT_MODEL: Final = ".text-model"  # beside the trials, so that it is downloaded once
SWITCHES: Final = Switches(judge="rules", talking=True, impulses=True, own_mind=True, hides=True)
WELL: Final[dict[Sensor, float]] = {  # a plant that lacks nothing, so that the talk is about the talk
    Sensor.TEMPERATURE: 22.0, Sensor.HUMIDITY: 55.0, Sensor.SOIL_MOISTURE: 35.0, Sensor.LIGHT: 1000.0, Sensor.SHOCKS: 0.0,
}

HOURS_BEFORE: Final = 9  # the first message of a day, at which something happens to it, so in the morning
# What changes in a morning and is over by the evening: the readings before it and after it. A day of the cycle without any is quiet
MORNINGS: Final[tuple[tuple[dict[Sensor, float], dict[Sensor, float]] | None, ...]] = (
    None,
    ({}, {Sensor.TEMPERATURE: 10.0}),  # a window stood open
    ({Sensor.SOIL_MOISTURE: 9.0}, {Sensor.SOIL_MOISTURE: 38.0}),  # somebody watered it
    None,
    ({}, {Sensor.SHOCKS: 3.0}),  # it was moved
    ({}, {Sensor.SOIL_MOISTURE: 6.0}),  # nobody has watered it
)

logger = get_component_logger(component="trials", name="run", level=logging.INFO)


class Line(NamedTuple):
    """What somebody says."""

    who: str
    text: str


class Script(NamedTuple):
    """What everybody says, by day. `digest` tells whether two trials had the same script."""

    days: tuple[tuple[Line, ...], ...]
    digest: str


class Count:
    """Counts requests to a paid model and stops the one that would pass the limit."""

    def __init__(self, most: int) -> None:
        self.most = most
        self.used = 0
        self.is_over = False
        self.note: Callable[[int], None] = lambda _: None  # told of every request before it is sent

    def one_more(self) -> None:
        """Count a request.

        Raises:
            ServiceError: It would be one too many
        """
        if self.used >= self.most:
            self.is_over = True
            msg = "the trial used all its calls"
            raise ServiceError(msg)
        self.used += 1
        self.note(self.used)


class Lamp:
    """All that there is to use in the room of a trial."""

    def __init__(self) -> None:
        self._state = "off"

    def things(self) -> tuple[Thing, ...]:
        """Return the lamp."""
        return (Thing(name="lamp", what="shines on your leaves", states=("on", "off"), now=self._state),)

    def use(self, name: str, state: str) -> tuple[bool, str]:
        """Switch it."""
        self._state = state
        return True, f"The {name} is {state}."


def read_script(path: Path) -> Script:
    """Read a script: a line of short names, `M=Mila T=Tom`, then `M hello` for each message and `--` between two days.

    Raises:
        TrialError: It cannot be read, or something in it is no message
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        msg = f"no script at {path}"
        raise TrialError(msg) from error
    head, _, rest = text.strip().partition("\n")
    names = dict(re.findall(r"(\S+)=(\S+)", head))
    days = []
    for number, day in enumerate(re.split(r"^--\s*$", rest, flags=re.MULTILINE), start=1):
        lines = [line.strip().partition(" ") for line in day.splitlines() if line.strip()]
        if not lines or any(short not in names or not words.strip() for short, _, words in lines):
            msg = f"{path}, day {number}: every line needs one of the names {', '.join(names) or '(none given)'} and words"
            raise TrialError(msg)
        days.append(tuple(Line(names[short], words.strip()) for short, _, words in lines))
    return Script(tuple(days), hashlib.sha256(repr(days).encode()).hexdigest()[:16])


def run_trial(
    folder: Path, script: Script, *, title: str, model: LanguageModel, mind: FormFiller | None, count: Count,
    listener: Listener | None = None, embedder: Embedder | None = None, plant: str = "Ian", has_mornings: bool = False,
) -> None:
    """Live a script, or what is left of it.

    Args:
        folder: The folder of this trial
        script: What everybody says
        title: What the page calls the trial
        model: Writes the answers
        mind: Decides what the plant does by itself; without one it does nothing by itself
        count: Holds the limit on requests
        listener: Finds out what words mean; without one a few word rules do
        embedder: Tells how alike texts are; without one the words that they share do
        plant: What the plant is called
        has_mornings: Something happens to it on most mornings. Such a trial can only be compared with others like it

    Raises:
        TrialError: The trial cannot begin or go on, or it used all its calls
    """
    about = About(
        name=folder.name, title=title, plant=plant, started=get_time(), days=len(script.days),
        script=f"{script.digest}-mornings" if has_mornings else script.digest, model=model.name,
        most_calls=count.most,
    )
    with Writer(folder, about) as writer:
        count.used, count.note = writer.calls, writer.note_calls
        _begin_from(folder, writer.done_days)
        with SqliteStore(folder / "life.db", f"trial-{folder.name}") as store:
            life = Life(
                store, judge=RulesJudge(), model=model, embedder=embedder or StandInEmbedder(), listener=listener,
                comfort=Comfort.from_plant_config(),
                settings=EASYGOING, switches=SWITCHES, name=plant,
            )
            room = Lamp()
            for day in range(writer.done_days + 1, len(script.days) + 1):
                if has_mornings:
                    _morning(life, day)
                    _stop_at_the_limit(count)
                _live(life, script.days[day - 1], day, writer=writer, mind=mind, count=count, room=room)
                store.backup(folder / f"day-{day}.db")  # before the line that says so: a trial never goes on from a day that is not there
                writer.add(DayDone(day=day, calls=count.used))
                (folder / f"day-{day - 1}.db").unlink(missing_ok=True)
                logger.info("%s: day %s of %s, %s calls", folder.name, day, len(script.days), count.used)
            writer.add(Finished(calls=count.used, mind=life.state.own_mind if life.state else OwnMind()))


def _begin_from(folder: Path, done_days: int) -> None:
    """Put the life back to the end of its last whole day."""
    for old in folder.glob("life.db*"):
        old.unlink()
    if done_days:
        try:
            shutil.copyfile(folder / f"day-{done_days}.db", folder / "life.db")
        except OSError as error:
            msg = f"{folder.name} cannot go on: its life after day {done_days} is gone"
            raise TrialError(msg) from error


def time_of(day: int, index: int) -> datetime:
    """Return when a message of a day is said, the first day being 1 and its first message 0."""
    return START + timedelta(days=day - 1) + index * BETWEEN + (BREAK if index > 1 else timedelta())


def _morning(life: Life, day: int) -> None:
    """Let something happen to it before anybody talks with it, as it does in a real room."""
    if (morning := MORNINGS[(day - 1) % len(MORNINGS)]) is None:
        return
    now = time_of(day, 0) - timedelta(hours=HOURS_BEFORE)
    for place, values in enumerate(morning):
        at = now + timedelta(minutes=place)
        life.sense(well(at, **{sensor.value: value for sensor, value in values.items()}))
        life.tick(at)


def _live(life: Life, lines: tuple[Line, ...], day: int, *, writer: Writer, mind: FormFiller | None, count: Count, room: Lamp) -> None:
    for index, line in enumerate(lines):
        now = time_of(day, index)
        life.sense(well(now - timedelta(seconds=30)))
        moment = life.hear(line.text, now, line.who, is_overheard=True)
        _stop_at_the_limit(count)
        writer.add(_said(moment, line, day, life))
    if mind is None:
        return
    now = START + timedelta(days=day - 1) + OWN_TURN
    try:
        acts = life.own_turn(now, mind=mind, world=room, may_go_on=lambda: False).acts
    except ServiceError as error:
        _stop_at_the_limit(count)
        writer.add(Did(day=day, time=now, action="own_turn", result=f"Its own time failed: {error}", is_done=False))
        return
    _stop_at_the_limit(count)
    for act in acts:
        writer.add(Did(
            day=day, time=now, action=act.action, to=act.to, text=act.text, why=act.thought, result=act.result, is_done=act.is_done,
        ))


def _stop_at_the_limit(count: Count) -> None:
    """End here: from now on every answer would be a silence that says nothing about the plant."""
    if count.is_over:
        msg = f"stopped at the limit of {count.most} calls; a higher --most-calls goes on"
        raise TrialError(msg)


def _said(moment: Moment, line: Line, day: int, life: Life) -> Said:
    heard, reply = moment.heard, moment.reply
    marks = []
    if heard and (heard.is_private or heard.is_secret or heard.is_personal):
        marks.append("private")
    if heard and heard.facts:
        marks.append("facts")
    if heard and heard.problem:
        marks.append(f"problem: {heard.problem}")
    if reply and is_noted(reply.reason):
        marks.append("claim taken back")
    if moment.shown and moment.shown.way != "open":
        felt = f"it felt {feeling_in_words(moment.feeling)}"
        marks.append(f"{'lied about ' + moment.shown.about if moment.shown.way == 'lies' else 'kept part back'}: {felt}")
    notes = life.state.own_mind.notes if life.state else ()
    ids = reply.earlier if reply else ()
    before = {one.id: one.reply.text for one in life.store.moments(None, moment.time) if one.reply and one.reply.text} if ids else {}
    return Said(
        day=day, time=moment.time, who=line.who, text=line.text, answer=reply.text if reply else None,
        silent="" if reply and reply.text else reply.reason if reply else "it did not answer",
        impulses=moment.impulses, notes=tuple(note.name for note in notes if note.used and note.used == moment.time),
        earlier=tuple(before[one] for one in ids if one in before), marks=tuple(marks),
    )


def well(time: datetime, **changes: float) -> Reading:
    """Return what a plant senses that lacks nothing, but for some changes."""
    values = WELL | {Sensor(name): value for name, value in changes.items()}
    return Reading(time=time, received_at=time, values=values, status=dict.fromkeys(WELL, SensorStatus.OK))


def main(arguments: list[str] | None = None) -> int:
    """Run a trial, and return 0 when it is finished or 1 when it could not begin or was stopped."""
    parser = argparse.ArgumentParser(prog="python -m src.trials.run", description="Lets made-up friends talk with the plant.")
    parser.add_argument("name", help="folder of the trial: small letters, digits, - and _")
    parser.add_argument("--script", default="three_weeks", help="a file in configs/trials, or a path that ends in .txt")
    parser.add_argument("--title", help="what the page calls it, instead of the name")
    parser.add_argument("--most-calls", type=int, default=MOST_CALLS, help="requests to Claude that it may make")
    parser.add_argument("--paid", action="store_true", help="let Claude speak; every call costs money")
    parser.add_argument("--mornings", action="store_true", help="let something happen to the plant on most mornings, such as water or cold")
    parser.add_argument("--folder", type=Path, default=FOLDER, help="where the trials are")
    options = parser.parse_args(arguments)
    try:
        if not NAME.fullmatch(options.name):
            msg = f"{options.name!r} cannot be the name of a trial: use small letters, digits, - and _"
            raise TrialError(msg)
        script = read_script(Path(options.script) if options.script.endswith(".txt") else SCRIPTS / f"{options.script}.txt")
        count = Count(options.most_calls)
        folder, title = options.folder.expanduser() / options.name, options.title or options.name
        if not options.paid:
            run_trial(folder, script, title=title, model=StandInModel(), mind=None, count=count, has_mornings=options.mornings)
            return 0
        if not (key := load_claude_key()):
            msg = "--paid needs a key: ANTHROPIC_API_KEY or .secrets/claude_key"
            raise TrialError(msg)
        voice = ClaudeModel(HAIKU, key, before_request=count.one_more)
        run_trial(
            folder, script, title=title, model=voice, mind=voice, count=count, listener=ModelListener(voice),
            embedder=LocalEmbedder(options.folder.expanduser() / TEXT_MODEL), has_mornings=options.mornings,
        )
    except (TrialError, StoreError, OSError, sqlite3.Error) as error:
        logger.error("%s", error)  # noqa: TRY400 - the text says all; a trace would hide it
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
