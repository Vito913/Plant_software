"""Mild boredom, worked out from how little changed lately. Formulas: MATH.md, section 9g.

What happens leaves something fresh to think about, and that fades. How much of it is gone is how dull the days are.
Dullness takes the pleasure out of being at ease, and becomes a small want for something new. Nobody is to blame for it.
"""

from datetime import datetime, timedelta
from typing import Final

from .gaps import lived
from .types import Event, EventKind, Freshness, LifeState

HALF_HOURS: Final = 30.0
# How much of the freshness each kind of event brings back. Night, morning and quiet are the same every day
NEWS: Final[dict[EventKind, float]] = {
    EventKind.CHAT: 0.5,
    EventKind.TOUCHED: 0.15,
    EventKind.WATERED: 0.15,
    EventKind.SUDDEN_CHANGE: 0.15,
    EventKind.NEED_UNMET: 0.15,
    EventKind.NEED_MET: 0.15,
}
BORED_FROM: Final = 0.6
WANTS_MOST: Final = 0.6  # below what wakes it, so boredom alone never makes it call
WEIGHS: Final = 0.3  # pleasure that full dullness takes away
IN_WORDS: Final = "Little has changed lately, so the days are a bit dull."


def dullness(state: LifeState | None, now: datetime) -> float:
    """Return how little is fresh, from 0 just after something new to almost 1 after days of nothing. A newborn has all of it new."""
    if state is None or state.fresh is None:
        return 0.0
    return 1 - _left(state.fresh, state, now)


def after_event(state: LifeState, event: Event, now: datetime) -> Freshness:
    """Return what is fresh after an event."""
    left = _left(state.fresh, state, now) if state.fresh else 1.0
    return Freshness(left=min(1.0, left + NEWS.get(event.kind, 0.0)), updated=now)


def reason(state: LifeState, now: datetime) -> tuple[str, float] | None:
    """Say that it is bored, with how that pulls at the feeling; None when it is not."""
    dull = dullness(state, now)
    return (IN_WORDS, -WEIGHS * dull) if dull >= BORED_FROM else None


def _left(fresh: Freshness, state: LifeState, now: datetime) -> float:
    return fresh.left * 0.5 ** (lived(fresh.updated, now, state.gaps) / timedelta(hours=HALF_HOURS))
