"""How the strength of a memory changes: it halves again and again, and being recalled strengthens it.

A painful memory that comes back in a good hour also loses some of its pull on the present feeling. Its facts, its story
and what it felt like then stay as they were.
"""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .config import Settings
    from .types import Memory


PAINFUL: Final = -0.1  # mean pleasure of peak and end, which is what a memory brings back, up to which it is painful


def intensity(memory: "Memory") -> float:
    """Return how emotional a memory is, 0 to 1: the mean of its importance and the size of its peak feeling."""
    return (min(1.0, memory.peak.size) + memory.importance) / 2


def half_life(memory: "Memory", settings: "Settings") -> timedelta:
    """Return the time in which a memory halves in strength.

    Half-lives are ratios, so the steps between mild and intense are ratios too: a memory halfway
    lasts about 105 days, not the 198 of a straight line, and only a very emotional one lasts a year.
    """
    mild, intense = settings.half_life_days_mild, settings.half_life_days_intense
    return timedelta(days=mild * (intense / mild) ** intensity(memory))


def strength_now(memory: "Memory", now: datetime, settings: "Settings") -> float:
    """Return the present strength. Before its last recall, as after a clock was set back, it is unchanged."""
    age = max(timedelta(0), _since_recall(memory, now))
    return memory.strength * 0.5 ** (age / half_life(memory, settings))


def refreshed(memory: "Memory", now: datetime, settings: "Settings") -> "Memory":
    """Return the memory after being recalled now.

    A recall too soon after the last gain is counted, but leaves strength and `last_recalled` alone.
    Moving `last_recalled` would postpone the next gain each time, or undo the fading so far.
    The same holds for a clock that was set back.
    """
    recalled = memory.times_recalled + 1
    if _since_recall(memory, now) < timedelta(hours=settings.recall_gain_every_hours):
        return memory.model_copy(update={"times_recalled": recalled})
    present = strength_now(memory, now, settings)
    strength = max(present, min(settings.strength_ceiling, present + settings.recall_gain))
    return memory.model_copy(update={"strength": strength, "last_recalled": now, "times_recalled": recalled})


def softened(memory: "Memory", now: datetime, settings: "Settings") -> "Memory":
    """Return a memory after it surfaced while all was well: a painful one pulls a little less, at most once a day."""
    is_painful = (memory.peak.pleasure + memory.end.pleasure) / 2 <= PAINFUL
    is_too_soon = memory.softened is not None and _hours_between(memory.softened, now) < settings.softening_every_hours
    if not is_painful or is_too_soon or memory.pull <= settings.softest_pull:
        return memory
    return memory.model_copy(update={"pull": max(settings.softest_pull, memory.pull * (1 - settings.softening)), "softened": now})


def _hours_between(start: datetime, end: datetime) -> float:
    return (end.astimezone(UTC) - start.astimezone(UTC)) / timedelta(hours=1)


def _since_recall(memory: "Memory", now: datetime) -> timedelta:
    # Through UTC: two times in the same timezone subtract by the wall clock, which jumps in spring and autumn.
    return now.astimezone(UTC) - memory.last_recalled.astimezone(UTC)
