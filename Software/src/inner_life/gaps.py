"""Times in which the plant did not live, because the program or the computer was off.

What happened then is not known. So such a time counts for no want, no boredom and no trouble that lasts, and nobody is
blamed for it. Feelings and memories fade over it as over any other time.
"""

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Final

from .opinions import GRACE
from .reasons import span
from .types import BodyState, Exchange, LifeState, Span

KEPT: Final = 60  # a computer that sleeps each night makes one a day
UNMET_BELOW: Final = 0.9  # comfort, as in `body`


def lived(start: datetime, end: datetime, gaps: Iterable[Span]) -> timedelta:
    """Return how much of the time between two moments was lived."""
    start, end = start.astimezone(UTC), end.astimezone(UTC)  # or summer time would add or hide an hour
    lost = (min(end, gap.end) - max(start, gap.start) for gap in gaps)
    return max(timedelta(0), end - start - sum((one for one in lost if one > timedelta(0)), timedelta(0)))


def after_gap(state: LifeState, gap: Span, *, exchanges_kept: int) -> LifeState:
    """Keep that a time was not lived.

    A promise that ran out in it is let go, because nobody can tell whether it was kept.
    """
    opinions = tuple(
        one.model_copy(update={"promises": tuple(it for it in one.promises if not gap.start < it.until + GRACE <= gap.end)})
        if one.promises else one
        for one in state.opinions
    )
    text = f"You were not awake for {span((gap.end - gap.start) / timedelta(minutes=1))}. What happened in that time is unknown."
    noticed = (*state.exchanges, Exchange(time=gap.end, speaker="surroundings", text=text))
    return state.model_copy(update={
        "gaps": (*state.gaps, gap)[-KEPT:],
        "body": _looked_until(state.body, gap) if state.body else None,
        "opinions": opinions,
        "exchanges": noticed[max(0, len(noticed) - exchanges_kept) :],
    })


def _looked_until(body: BodyState, gap: Span) -> BodyState:
    """Return the last body as if it had been looked at until the end of the gap, with each trouble as long as it was before it."""
    before = max(timedelta(0), gap.start - body.time - timedelta(minutes=body.readings_age_minutes)) / timedelta(hours=1)
    needs = tuple(
        one.model_copy(update={"unmet_hours": one.unmet_hours + before})
        if one.unmet_hours or (one.comfort is not None and one.comfort < UNMET_BELOW) else one
        for one in body.needs
    )
    return body.model_copy(update={"needs": needs, "readings_age_minutes": (gap.end - body.time) / timedelta(minutes=1)})
