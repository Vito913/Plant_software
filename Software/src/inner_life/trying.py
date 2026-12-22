"""Finding out what things do: code compares what was measured before a use and some time after it, and tells the difference.

It says what followed, not what caused it: a cloud can pass while the lamp goes on.
"""

from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from typing import Final

from .ports import Thing
from .types import Exchange, LifeState, Sensor, Trial, Tried
from .wants import with_untold

WAIT: Final = timedelta(minutes=30)
WATER_WAIT: Final = timedelta(minutes=90)  # it has to sink in
LEAST_WAIT: Final = timedelta(minutes=10)  # another use sooner than this leaves nothing to compare
NEAR_MINUTES: Final = 10.0
SINKS_IN: Final = timedelta(hours=3)
NOTHING: Final = "no change that you could notice"
FOUND_OUT: Final = "You found out:"
# How much each value has to change to be noticed, and how that is called
CHANGES: Final[tuple[tuple[Sensor, float, str, str], ...]] = (
    (Sensor.LIGHT, 50.0, "more light", "less light"),
    (Sensor.SOIL_MOISTURE, 2.0, "wetter soil", "drier soil"),
    (Sensor.TEMPERATURE, 1.0, "more warmth", "less warmth"),
    (Sensor.HUMIDITY, 5.0, "moister air", "drier air"),
)
LIGHT_RATIO: Final = 1.5  # light has to change by this factor too, because the sun moves it all day


def after_use(state: LifeState, thing: Thing, wanted: str, now: datetime, measured: dict[Sensor, float]) -> LifeState:
    """Keep that a thing was used, to look later at what followed."""
    gives_water = wanted.casefold() in {one.casefold() for one in thing.waters}
    trials = (*state.trials, Trial(thing=thing.name, state=wanted, time=now, before=measured))
    return state.model_copy(update={"trials": trials[-10:], **({"watered_itself": now} if gives_water else {})})


def is_too_soon(state: LifeState, thing: Thing, wanted: str, now: datetime) -> bool:
    """Tell whether the same was done so shortly before that nothing can be seen of it yet."""
    return any((one.thing, one.state) == (thing.name, wanted) and now - one.time < _wait(thing) for one in state.trials)


def _wait(thing: Thing) -> timedelta:
    return WATER_WAIT if thing.waters else WAIT


def looked_at(
    state: LifeState, things: Iterable[Thing], now: datetime, value_at: Callable[[Sensor, datetime], float | None],
) -> LifeState:
    """Meet the things that are there, and learn from the uses of which something can be seen by now."""
    here = {thing.name: thing for thing in things}
    tried = {name: state.tried.get(name) or Tried(first_seen=now) for name in here}
    waiting = []
    for place, trial in enumerate(state.trials):
        if (thing := here.get(trial.thing)) is None:
            continue
        following = next((other.time for other in state.trials[place + 1 :]), now + WATER_WAIT)
        end = min(trial.time + _wait(thing), following)
        if end > now:
            waiting.append(trial)
            continue
        after = {sensor: value for sensor, *_ in CHANGES if (value := value_at(sensor, end)) is not None}
        if end - trial.time < LEAST_WAIT or not trial.before.keys() & after.keys():
            continue
        known = tried[trial.thing]
        text = f"After the {trial.thing} was set to {trial.state} there was {_difference(trial.before, after)}."
        if known.learned.get(trial.state) != text:
            line = Exchange(time=now, speaker="surroundings", text=f"{FOUND_OUT} {text}")
            state = state.model_copy(update={"exchanges": (*state.exchanges, line)})
            if NOTHING not in text:  # that nothing happened is no news
                state = with_untold(state, text, now)
        learned = {**known.learned, trial.state: text}
        tried[trial.thing] = known.model_copy(update={"looked_at": known.looked_at + 1, "learned": learned})
    return state.model_copy(update={"trials": tuple(waiting), "tried": tried})


def _difference(before: dict[Sensor, float], after: dict[Sensor, float]) -> str:
    found = []
    for sensor, least, more, less in CHANGES:
        if sensor not in before or sensor not in after or abs(after[sensor] - before[sensor]) < least:
            continue
        low, high = sorted((before[sensor], after[sensor]))
        if sensor == Sensor.LIGHT and high < LIGHT_RATIO * low:
            continue
        found.append(more if after[sensor] > before[sensor] else less)
    return " and ".join(found) or NOTHING


def what_it_learned(state: LifeState) -> list[str]:
    """Tell what followed when it used things."""
    return [text for tried in state.tried.values() for text in tried.learned.values()]


def has_watered_itself(state: LifeState, now: datetime) -> bool:
    """Tell whether water that arrives now can be its own doing, so that nobody else gets the credit."""
    return state.watered_itself is not None and now - state.watered_itself < SINKS_IN
