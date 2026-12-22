"""Finds what the plant just said without being asked, by comparing its state from before and after."""

from datetime import datetime
from typing import NamedTuple

from src.inner_life.config import Settings
from src.inner_life.talk import goes_on
from src.inner_life.types import LifeState


class Said(NamedTuple):
    """Words that nobody asked for. `to` is None when they are for nobody in particular."""

    text: str
    to: str | None


def said_unasked(before: LifeState | None, after: LifeState | None, now: datetime, settings: Settings) -> list[Said]:
    """Return the new lines of the plant, for whoever they are kept.

    The kept line names whom it is for, also when the plant did not: the person it is talking with, or the one whose life it
    is about. While somebody without a name talks with it, words without a name are for them, so those are left out.
    """
    if after is None:
        return []
    known: dict[tuple[str, str | None], datetime] = {}
    for line in sorted((*before.exchanges, *before.talk), key=lambda line: line.time) if before else ():
        if line.speaker == "plant":
            known[line.text, line.who] = line.time  # the last time that it said this
    # A clock that was set back moves old lines, but only to an earlier time
    new = [
        Said(line.text, line.who)
        for line in (*after.exchanges, *after.talk)
        if line.speaker == "plant" and ((line.text, line.who) not in known or line.time > known[line.text, line.who])
    ]
    is_with_nameless = goes_on(after, now, settings) and after.talks_with is None
    return [one for one in new if one.to or not is_with_nameless]
