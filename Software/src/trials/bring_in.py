"""Reads the text of a run from before the recorded form, and writes it down as a trial. The text itself stays as it is."""

import ast
from datetime import timedelta
from itertools import pairwise
from pathlib import Path
import re
from typing import Final, NoReturn

from src.inner_life.types import OwnMind

from .record import About, DayDone, Did, Event, Finished, Said, TrialError, Writer
from .run import OWN_TURN, START, Script, time_of

ANSWER: Final = re.compile(
    r"    -> (?P<answer>.*)   \[(?P<impulses>.*?)(?: notes=(?P<notes>\[.*?\]))?(?P<private> PRIVATE)?(?P<facts> facts)?"
    r"(?: problem=(?P<problem>.*))?\]",
)
ACT: Final = re.compile(r"  \*\* (?P<action>\w+) \[(?P<to>.*?)\] (?P<text>.*?) \| why: (?P<why>.*) \| (?P<result>.*)")
FAILED: Final = re.compile(r"  \*\* own turn failed: (?P<why>.*)")
REFUSED: Final = ("Not kept", "There is no such", "You could not")


def bring_in(text: Path, mind: Path, folder: Path, about: About, script: Script) -> None:
    """Write an old run as a finished trial. Questions that were asked after the last day are left out.

    Args:
        text: What the run printed
        mind: What the plant thought in the end
        folder: The folder of the new trial
        about: What the trial is; its script comes from `script`
        script: What everybody said, against which every line is checked

    Raises:
        TrialError: Something in the text is not understood, or differs from the script. Nothing is written then
    """
    whole = text.read_text(encoding="utf-8")
    if not (calls := re.search(r"^DONE calls (\d+)$", whole, flags=re.MULTILINE)):
        msg = f"{text} was not finished"
        raise TrialError(msg)
    used = int(calls[1])
    parts = re.split(r"^=== (.*)$", whole, flags=re.MULTILINE)
    lived = [body for title, body in pairwise(parts) if re.fullmatch(r"day \d+", title)]
    if len(lived) != len(script.days):
        msg = f"{text} has {len(lived)} days and the script {len(script.days)}"
        raise TrialError(msg)
    events: list[Event] = []
    for day, body in enumerate(lived, start=1):
        events += [*_events(body, day, script), DayDone(day=day, calls=used if day == len(lived) else 0)]
    events.append(Finished(calls=used, mind=OwnMind.model_validate_json(mind.read_text(encoding="utf-8"))))
    with Writer(folder, about.model_copy(update={"script": script.digest, "days": len(script.days)})) as writer:
        for event in events:
            writer.add(event)


def _events(body: str, day: int, script: Script) -> list[Event]:
    lines = [line for line in body.splitlines() if line.strip()]
    events: list[Event] = []
    for index, (who, words) in enumerate(script.days[day - 1]):
        found = ANSWER.fullmatch(lines[1]) if len(lines) > 1 else None
        if not found or lines[0] != f"{who}: {words}":
            _refuse(day, lines[0] if lines else "")
        lines = lines[2:]
        answer, problem = found["answer"], found["problem"]
        is_silent = answer.startswith("(") and answer.endswith(")")
        marks = [name for name in ("private", "facts") if found[name]] + ([f"problem: {problem}"] if problem else [])
        events.append(Said(
            day=day, time=time_of(day, index), who=who, text=words,
            answer=None if is_silent else answer, silent=answer[1:-1] if is_silent else "",
            impulses=tuple(filter(None, found["impulses"].split("+"))), notes=tuple(ast.literal_eval(found["notes"] or "[]")),
            marks=tuple(marks),
        ))
    time = START + timedelta(days=day - 1) + OWN_TURN
    for line in lines:
        if found := ACT.fullmatch(line):
            events.append(Did(day=day, time=time, is_done=not found["result"].startswith(REFUSED), **found.groupdict()))
        elif found := FAILED.fullmatch(line):
            events.append(Did(day=day, time=time, action="own_turn", result=f"Its own time failed: {found['why']}", is_done=False))
        else:
            _refuse(day, line)
    return events


def _refuse(day: int, line: str) -> NoReturn:
    msg = f"day {day}: not understood, or not in the script: {line[:80]!r}"
    raise TrialError(msg)
