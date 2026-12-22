"""What one day of readings tells of the room: when it was light, when a lamp was on, whether somebody aired or watered.

A day is read once, two hours at a time, and only a `RoomDay` is kept of it, because the board sends 8,640 readings a day.
What is not certain is left out: a silent or broken sensor, and whatever the plant changed itself, is no evidence of anything.
"""

from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
import math
import re
from statistics import median, median_low
from typing import Final, NamedTuple, Protocol
from zoneinfo import ZoneInfo

from .types import LampHours, OwnTurn, Reading, RoomDay, Sensor

DAY_BEGINS: Final = 4  # local hour, so that an evening and its night belong together
PIECE: Final = timedelta(hours=2)  # read at once
SLOT: Final = 10  # minutes
SLOTS_OF_HOUR: Final = 4  # of six, from which an hour counts as measured

# Light
OFTEN: Final = 3  # minutes; what is measured less often cannot tell a lamp from a fast cloud
STEP_LEAST: Final = 5.0  # lux
STEP_SHARE: Final = 0.12  # of the light before or after, whichever is less
AT_ONCE: Final = 0.7  # share of a step that comes between two readings
WARM: Final = 0.48  # blue for each red in lamplight at most: a lamp has about 0.3, a low sun 0.55, a grey sky 1
DARK: Final = 2.0  # lux
SHORTEST_LAMP: Final = 10  # minutes
GAP: Final = 15  # minutes without light readings, after which it is not known whether the lamp was on
STEADY: Final = 1.6  # light without the colour of a lamp may vary by this factor, or it was the sky
SATURATED: Final = 150_000.0  # lux; brighter than any sunlight
STUCK_MINUTES: Final = 120
STUCK_DIM_MINUTES: Final = 480  # of dim light, which is counted in whole numbers, and of an evening with one steady lamp
DIM: Final = 60.0  # lux
SURE_DAY: Final = (9, 16)  # hours in which four zeros mean a silent sensor, because even a dark room gives some counts
DAWN_RISES: Final = 12.0  # most that twilight grows in ten minutes; an opened curtain does more
NOON_OFF: Final = 100  # minutes that the middle of the daylight can be away from noon by the clock of the timezone
MIDDLES: Final = 7  # days from which the middle of the daylight is taken
PAIRS: Final = 0.7  # share of the daylight that has to be known on both sides of its middle

# Air and soil
NOT_DARK: Final = (10.0, 60.0)  # lux at the start of a warming and half an hour later, above which the sun could do it
WARMED_BY: Final = 1.5  # degrees in two hours
AIRED_BY: Final = 1.2  # degrees within half an hour
DRIED_BY: Final = 0.04  # share of the moisture in the air
COMES_BACK: Final = 0.5  # share of the lost warmth, within three hours
WATERED_BY: Final = 4.0  # percent
OWN_WATER: Final = 180  # minutes in which own water can still sink in

# The plant's own acts
NEUTRAL: Final = frozenset({"off", "open", "up", "auto", "normal", "stop", "uit", "omhoog"})  # states that change nothing
LIGHT_THING: Final = re.compile(r"lamp|light|led\b|blind|curtain|shade|shutter|licht|gordijn|zonwering|luik", re.IGNORECASE)
AIR_THING: Final = re.compile(r"heat|radiator|fan\b|humidifier|air ?co|stove|verwarm|ventilator|kachel|bevochtiger", re.IGNORECASE)
ACT_LASTS: Final = 6  # minutes after a turn began in which it can still do something
LEFT_SO_MOST: Final = timedelta(days=14)  # then the plant lives with it, and it counts as the room


class DayHistory(Protocol):
    """The part of a stored life that is needed here."""

    def between(self, start: datetime, end: datetime) -> list[Reading]:
        """Return the readings from start up to and including end, oldest first."""
        ...


class Use(NamedTuple):
    """The plant used a thing."""

    time: datetime
    thing: str
    state: str


class Seen(NamedTuple):
    """What a day told, and which things the plant left in an unusual state after it."""

    day: RoomDay | None
    left_so: dict[str, datetime]


class _Sample(NamedTuple):
    """One minute. `red` and `blue` are the shares of these colours in the light, times the light."""

    minute: int  # since the day began
    lux: float | None
    red: float | None
    blue: float | None
    temperature: float | None
    humidity: float | None
    soil: float | None
    shocks: float | None


class _Light(NamedTuple):
    minute: int
    lux: float
    red: float | None
    blue: float | None

    @property
    def is_warm(self) -> bool:
        return self.red is not None and self.blue is not None and self.red > 0 and self.blue / self.red < WARM


class _Step(NamedTuple):
    """Light that came or went at once: the change, and the level before and after it."""

    minute: int
    change: _Light
    before: float
    after: float


class _Lamp(NamedTuple):
    on: int
    off: int
    lux: float


def begins(day: date, zone: ZoneInfo) -> datetime:
    """Return when a day of the room begins, in UTC."""
    return datetime.combine(day, time(DAY_BEGINS), tzinfo=zone).astimezone(UTC)


def day_at(now: datetime, zone: ZoneInfo) -> date:
    """Return the day of the room to which a time belongs."""
    return (now.astimezone(zone).replace(tzinfo=None) - timedelta(hours=DAY_BEGINS)).date()


def uses_in(turns: Iterable[OwnTurn]) -> list[Use]:
    """Return what the plant used in its own time, oldest first."""
    acts = [(turn.time, act) for turn in turns for act in turn.acts if act.action == "use" and act.is_done]
    return sorted(Use(when, act.to, act.text.casefold()) for when, act in acts)


def look_back(
    day: date, history: DayHistory, zone: ZoneInfo, uses: Sequence[Use], left_so: dict[str, datetime], earlier: Sequence[RoomDay],
) -> Seen:
    """Work out what one day told of the room.

    Args:
        day: The date on which it began
        history: The readings
        zone: Where the plant lives
        uses: What the plant used that day
        left_so: Things that it had left in an unusual state before
        earlier: The days before, for where the middle of the daylight lies
    """
    start, end = begins(day, zone), begins(day + timedelta(days=1), zone)
    own = _own(uses, left_so, start, end)
    samples = list(_samples(history, start, end))
    if not samples:
        return Seen(None, own.left_so)
    clock = _Clock(start, zone)
    every = _without_faults([_Light(one.minute, one.lux, one.red, one.blue) for one in samples if one.lux is not None], clock)
    lights = [one for one in every if not own.changes_light(one.minute)]
    lamps = _lamps(lights)
    sky = [one for one in lights if not any(lamp.on - 1 <= one.minute <= lamp.off + 1 for lamp in lamps)]
    middle, daylight, has_curtain = _daylight(sky, clock)
    known = [one for one in earlier if one.middle is not None][-MIDDLES:]  # noon moves by minutes in a month
    middles = [*(one.middle for one in known if one.middle is not None), *([] if middle is None else [middle])]
    lengths = [one.daylight for one in known if one.daylight is not None]
    lasts = daylight or (median(lengths) if lengths else None)
    side = _side(sky, clock, median(middles), lasts) if middles and lasts and not has_curtain else None
    air = _Air.of(samples, own, clock)
    counted = [one.shocks for one in samples if one.shocks is not None]
    return Seen(
        RoomDay(
            day=day,
            light=_by_hour(lights, lamps, clock),
            sees_steps=len(lights) > 1 and median(b.minute - a.minute for a, b in pairwise(lights)) <= OFTEN,
            lamps=tuple(LampHours(on=clock.local(one.on), off=clock.local(one.off), lux=round(one.lux, 1)) for one in lamps),
            middle=middle,
            daylight=daylight,
            side=side,
            warmth=air.middle(range(10, 21)),
            warmth_at_night=air.middle(range(DAY_BEGINS)),
            warmed=air.warmed(lights, lamps),
            felt_morning=air.felt_morning(),
            aired=air.aired(own),
            watered=_watered(samples, own),
            touches=round(sum(counted)) if counted else None,
        ),
        own.left_so,
    )


class _Clock:
    """Turns minutes since the day began into local and other times, also when summer time begins or ends."""

    def __init__(self, start: datetime, zone: ZoneInfo) -> None:
        self._start = start
        self._zone = zone

    def at(self, minute: float) -> datetime:
        return (self._start + timedelta(minutes=minute)).astimezone(self._zone)

    def local(self, minute: float) -> int:
        """Return the minutes after local midnight."""
        there = self.at(minute)
        return 60 * there.hour + there.minute

    def hour(self, minute: float) -> int:
        return self.at(minute).hour

    def in_utc(self, minute: float) -> float:
        """Return the minutes after midnight UTC."""
        return (60 * self._start.hour + self._start.minute + minute) % 1440

    def since_start(self, utc_minute: float) -> float:
        """Undo `in_utc`."""
        return (utc_minute - 60 * self._start.hour - self._start.minute) % 1440

    def usual_noon(self) -> float:
        """Return when it is noon by the winter clock, in minutes after midnight UTC. The sun is seldom far from it."""
        there = self.at(0)
        ahead = (there.utcoffset() or timedelta(0)) - (there.dst() or timedelta(0))
        return (720 - ahead / timedelta(minutes=1)) % 1440


# ---------- readings ----------


def _samples(history: DayHistory, start: datetime, end: datetime) -> Iterator[_Sample]:
    """Give the middle values of each minute that was measured. Never more than two hours of readings are held."""
    held: list[Reading] = []
    minute, piece = -1, start
    while piece < end:
        until = min(end, piece + PIECE)
        for reading in history.between(piece, until):
            if reading.time >= until:
                continue  # it belongs to the next piece
            of = (reading.time - start) // timedelta(minutes=1)
            if of != minute and held:
                yield _sample(held, minute)
                held = []
            minute = of
            held.append(reading)
        piece = until
    if held:
        yield _sample(held, minute)


def _sample(readings: Sequence[Reading], minute: int) -> _Sample:
    def middle(sensor: Sensor) -> float | None:
        values = [one.values[sensor] for one in readings if sensor in one.values]
        return median_low(values) if values else None  # a value that was measured, so that a step stays one step

    lux = middle(Sensor.LIGHT)
    red = blue = None
    colors = [one.color for one in readings if one.color is not None]
    if colors and lux is not None:
        lit = [one for one in colors if one.clear > 0]
        red = lux * median_low(one.red / one.clear for one in lit) if lit else 0.0
        blue = lux * median_low(one.blue / one.clear for one in lit) if lit else 0.0
    shocks = [one.values[Sensor.SHOCKS] for one in readings if Sensor.SHOCKS in one.values]
    return _Sample(
        minute, lux, red, blue, middle(Sensor.TEMPERATURE), middle(Sensor.HUMIDITY), middle(Sensor.SOIL_MOISTURE),
        sum(shocks) if shocks else None,
    )


# ---------- the plant's own acts ----------


class _Own(NamedTuple):
    """In which minutes the plant itself changed the light, or anything else, and what it left in an unusual state."""

    light: tuple[tuple[float, float], ...]
    other: tuple[tuple[float, float], ...]
    left_so: dict[str, datetime]

    def changes_light(self, minute: float) -> bool:
        return any(first <= minute <= last for first, last in self.light)

    def changes_air(self, minute: float) -> bool:
        return any(first <= minute <= last + OWN_WATER for first, last in self.other)


def _own(uses: Sequence[Use], left_so: dict[str, datetime], start: datetime, end: datetime) -> _Own:
    def minutes(when: datetime) -> float:
        return (when - start) / timedelta(minutes=1)

    left = {thing: since for thing, since in left_so.items() if start - since < LEFT_SO_MOST}
    spans = {True: [], False: []}  # by whether the thing is one for the light
    for use in uses:
        is_light, when = bool(LIGHT_THING.search(use.thing)), minutes(use.time)
        lasts = is_light or bool(AIR_THING.search(use.thing))  # water and the like do nothing for long
        spans[is_light].append((when - 1, when + ACT_LASTS))
        if use.state in NEUTRAL:
            if since := left.pop(use.thing, None):
                spans[is_light].append((max(0.0, minutes(since)), when + ACT_LASTS))
        elif lasts:
            left.setdefault(use.thing, use.time)
    for thing, since in left.items():
        spans[bool(LIGHT_THING.search(thing))].append((max(0.0, minutes(since)), minutes(end)))
    return _Own(tuple(spans[True]), tuple(spans[False]), left)


# ---------- light ----------


def _without_faults(lights: Sequence[_Light], clock: _Clock) -> list[_Light]:
    """Leave out what a silent, stuck or blinded sensor says."""
    bad: set[int] = set()
    first = 0
    for place in range(1, len(lights) + 1):
        if place < len(lights) and lights[place][1:] == lights[first][1:]:
            continue
        run = lights[first:place]  # equal in light and colour
        lasts = run[-1].minute - run[0].minute
        if not run[0].lux:
            before = lights[first - 1] if first else None
            after = lights[place] if place < len(lights) else None
            is_silent = _is_silent(run, before, after, clock) or len(run) == len(lights)
        else:
            is_day = any(SURE_DAY[0] <= clock.hour(one.minute) < SURE_DAY[1] for one in run)
            most = STUCK_MINUTES if run[0].lux >= DIM and is_day else STUCK_DIM_MINUTES
            is_silent = lasts >= most or run[0].lux >= SATURATED
        if is_silent:
            bad.update(range(first, place))
        first = place
    return [one for place, one in enumerate(lights) if place not in bad]


def _is_silent(zeros: Sequence[_Light], before: _Light | None, after: _Light | None, clock: _Clock) -> bool:
    """Tell whether zeros mean that the sensor did not answer: daylight cannot go or come at once, and by day it is never quite dark.

    A lamp can: zeros after lamplight are honest, whatever ends them.
    """
    if any(SURE_DAY[0] <= clock.hour(one.minute) < SURE_DAY[1] for one in zeros):
        return True

    def is_sky(one: _Light | None, minute: int) -> bool:
        return one is not None and abs(one.minute - minute) <= OFTEN and one.lux > STEP_LEAST * 4 and not one.is_warm

    if before is not None and before.is_warm and before.lux > STEP_LEAST and zeros[0].minute - before.minute <= OFTEN:
        return False

    def is_evening(minute: int) -> bool:  # when a lamp can have the colour of the sky
        return clock.hour(minute) >= SURE_DAY[1] + 1 or clock.hour(minute) < DAY_BEGINS

    ends = ((before, zeros[0].minute), (after, zeros[-1].minute))
    return any(is_sky(one, minute) and not is_evening(minute) for one, minute in ends)


def _steps(lights: Sequence[_Light]) -> Iterator[_Step]:
    """Find where the light came or went at once, by the middle of three minutes before and after."""
    for place in range(3, len(lights) - 2):
        jump = lights[place].lux - lights[place - 1].lux
        if abs(jump) < AT_ONCE * STEP_LEAST:
            continue
        around = lights[place - 3 : place + 3]
        if around[-1].minute - around[0].minute > 5 * OFTEN or around[3].minute - around[2].minute > OFTEN:
            continue
        before, after = median(one.lux for one in around[:3]), median(one.lux for one in around[3:])
        change = after - before
        if abs(change) < max(STEP_LEAST, STEP_SHARE * min(before, after)) or jump * change <= 0 or abs(jump) < AT_ONCE * abs(change):
            continue
        yield _Step(lights[place].minute, _Light(0, change, _change(around, 2), _change(around, 3)), before, after)


def _change(around: Sequence[_Light], color: int) -> float | None:
    values = [one[color] for one in around]
    if any(value is None for value in values):
        return None
    return median(values[3:]) - median(values[:3])


def _lamps(lights: Sequence[_Light]) -> list[_Lamp]:
    """Find when a lamp was on: light that came at once, with the colour of a lamp or out of the dark, and went at once."""
    lamps: list[_Lamp] = []
    on: _Step | None = None
    left = most = 0.0
    gaps = [(a.minute, b.minute) for a, b in pairwise(lights) if b.minute - a.minute > GAP]
    for step in _steps(lights):
        if on and any(on.minute < last and first < step.minute for first, last in gaps):
            on = None  # nobody knows what happened meanwhile
        size = step.change.lux
        if size > 0 and on:
            left += size
            most = max(most, left)
        elif size > 0 and (_as_lamp(step) or step.before < DARK):
            on, left, most = step, size, size
        elif size < 0 and on:
            left += size
            if left > 0.3 * most and step.after >= DARK:
                continue
            if step.minute - on.minute >= SHORTEST_LAMP and (_as_lamp(on) or _is_steady(lights, on.minute, step.minute)):
                lamps.append(_Lamp(on.minute, step.minute, most))
            on = None
    return lamps


def _as_lamp(step: _Step) -> bool:
    return step.change.is_warm


def _is_steady(lights: Sequence[_Light], start: int, end: int) -> bool:
    values = sorted(one.lux for one in lights if start < one.minute < end)
    return bool(values) and values[len(values) * 19 // 20] <= STEADY * max(values[len(values) // 20], 1e-9)


def _by_hour(lights: Sequence[_Light], lamps: Sequence[_Lamp], clock: _Clock) -> tuple[float | None, ...]:
    """Return the middle light of each local hour, without that of the lamps."""
    hours: dict[int, list[_Light]] = {}
    for one in lights:
        extra = max((lamp.lux for lamp in lamps if lamp.on <= one.minute < lamp.off), default=0.0)
        hours.setdefault(clock.hour(one.minute), []).append(one._replace(lux=max(0.0, one.lux - extra)))
    return tuple(
        round(median(one.lux for one in found), 1)
        if (found := hours.get(hour)) and len({one.minute // SLOT for one in found}) >= SLOTS_OF_HOUR else None
        for hour in range(24)
    )


def _daylight(sky: Sequence[_Light], clock: _Clock) -> tuple[float | None, float | None, bool]:
    """Find dawn and dusk. Return the middle between them in UTC, how long it was light, and whether a curtain was moved."""
    if len(sky) < 3:
        return None, None, False
    bright = sorted(one.lux for one in sky)[len(sky) * 19 // 20]
    limit = max(DARK, 0.002 * bright)
    dawn, is_opened = _edge(sky, limit)
    dusk, is_closed = _edge([one._replace(minute=-one.minute) for one in reversed(sky)], limit)
    if dawn is None or dusk is None or is_opened or is_closed:
        return None, None, is_opened or is_closed
    middle = clock.in_utc((dawn - dusk) / 2)
    off = (middle - clock.usual_noon() + 720) % 1440 - 720
    return (middle, float(-dusk - dawn), False) if abs(off) <= NOON_OFF else (None, None, True)


def _edge(sky: Sequence[_Light], limit: float) -> tuple[int | None, bool]:
    """Return when it got light, None when that was not seen, and whether it did so faster than any dawn."""
    if sky[0].lux >= limit:
        return None, False
    place = next((at for at in range(1, len(sky) - 2) if min(one.lux for one in sky[at : at + 3]) >= limit), None)
    if place is None or sky[place].minute - sky[place - 1].minute > SLOT:
        return None, False
    soon = [one.lux for one in sky[place : place + 4 * SLOT] if SLOT - 3 <= one.minute - sky[place].minute <= SLOT + 3]
    if not soon:
        return None, False
    return sky[place].minute, median(soon) > DAWN_RISES * limit


def _side(sky: Sequence[_Light], clock: _Clock, middle: float, daylight: float) -> float | None:
    """Compare the light at equal times before and after the middle of the daylight. What is missing on one side counts on neither."""
    slots: dict[int, list[float]] = {}
    for one in sky:
        slots.setdefault(one.minute // SLOT, []).append(one.lux)
    noon, wanted = clock.since_start(middle), int(daylight / 2 / SLOT)
    pairs = []
    for step in range(wanted):
        away = SLOT * (step + 0.5)
        early, late = slots.get(int((noon - away) // SLOT)), slots.get(int((noon + away) // SLOT))
        if early and late:
            pairs.append((median(early), median(late)))
    first, second = sum(one for one, _ in pairs), sum(one for _, one in pairs)
    if not wanted or len(pairs) < PAIRS * wanted or first + second < 2 * STEP_LEAST * len(pairs):
        return None
    return round((first - second) / (first + second), 3)


# ---------- air and soil ----------


class _Air(NamedTuple):
    """Warmth and the pressure of the moisture in the air, by ten minutes."""

    warmth: dict[int, float]
    moisture: dict[int, float]
    clock: _Clock

    @classmethod
    def of(cls, samples: Sequence[_Sample], own: _Own, clock: _Clock) -> "_Air":
        warm: dict[int, list[float]] = {}
        moist: dict[int, list[float]] = {}
        for one in samples:
            if one.temperature is None or own.changes_air(one.minute):
                continue
            warm.setdefault(one.minute // SLOT, []).append(one.temperature)
            if one.humidity is not None:
                full = math.exp(17.62 * one.temperature / (243.12 + one.temperature))  # most that air this warm can hold
                moist.setdefault(one.minute // SLOT, []).append(one.humidity * full)
        air = cls({at: _mean(values) for at, values in warm.items()}, {at: _mean(values) for at, values in moist.items()}, clock)
        is_stuck = len(warm) > 36 and len({(one.temperature, one.humidity) for one in samples if one.temperature is not None}) == 1
        return cls({}, {}, clock) if is_stuck else air

    def middle(self, hours: Iterable[int]) -> float | None:
        """Return the middle warmth in some local hours, None when less than half of them was measured."""
        wanted = set(hours)
        found = [value for at, value in self.warmth.items() if self.clock.hour(at * SLOT) in wanted]
        return round(median(found), 2) if len(found) >= 3 * len(wanted) else None

    def felt_morning(self) -> bool:
        return sum(at * SLOT < 420 for at in self.warmth) >= 34  # four in five of the first seven hours

    def warmed(self, lights: Sequence[_Light], lamps: Sequence[_Lamp]) -> int | None:
        """Return when it became warmer in the morning while it was dark, so that it cannot have been the sun."""
        warmth = self.warmth
        for at in range(37):
            start = warmth.get(at)
            if start is None or max((warmth.get(at + step, start) for step in range(1, 13)), default=start) - start < WARMED_BY:
                continue
            while at + 1 in warmth and warmth[at + 1] <= warmth[at] + 0.15:
                at += 1  # noqa: PLW2901 - the warming begins at the end of the level part
            limits = zip((at * SLOT, at * SLOT + 30), NOT_DARK, strict=True)
            return self.clock.local(at * SLOT) if all(_is_below(lights, lamps, minute, lux) for minute, lux in limits) else None
        return None

    def aired(self, own: _Own) -> int | None:
        """Return when warmth and moisture dropped together and came back, which only air from outside does."""
        warmth, moisture = self.warmth, self.moisture
        for at in sorted(warmth):
            if at not in moisture or own.changes_light(at * SLOT):
                continue
            low = min((at + step for step in range(1, 4) if at + step in moisture), key=warmth.__getitem__, default=None)
            if low is None or warmth[at] - warmth[low] < AIRED_BY:
                continue
            before = [at - step for step in range(1, 7) if at - step in moisture]
            if len(before) < 3 or warmth[at] > median(warmth[one] for one in before) + 0.7:
                continue  # it was warm for a moment only
            drier = median(moisture[one] for one in range(low, low + 4) if one in moisture)
            if drier > (1 - DRIED_BY) * median(moisture[one] for one in before):
                continue
            lowest = min((warmth[one] for one in range(at, at + 19) if one in warmth), default=warmth[low])
            place = next(one for one in range(at, at + 19) if warmth.get(one) == lowest)
            back = max((warmth[one] for one in range(place, place + 19) if one in warmth), default=lowest)
            if back - lowest >= COMES_BACK * (warmth[at] - lowest):
                return self.clock.local(at * SLOT)
        return None


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _is_below(lights: Sequence[_Light], lamps: Sequence[_Lamp], minute: int, limit: float) -> bool:
    """Tell whether it was darker than a limit around a time, apart from a lamp. Not when nobody knows."""
    near = [one for one in lights if abs(one.minute - minute) <= SLOT]
    if not near:
        return False
    extra = max((lamp.lux for lamp in lamps if lamp.on <= minute < lamp.off), default=0.0)
    return median(one.lux for one in near) - extra <= max(limit, 0.05 * extra)


def _watered(samples: Sequence[_Sample], own: _Own) -> bool:
    """Tell whether the soil became clearly wetter within three hours and stayed so, not by the plant itself."""
    slots: dict[int, list[float]] = {}
    for one in samples:
        if one.soil is not None:
            slots.setdefault(one.minute // SLOT, []).append(one.soil)
    soil = {at: _mean(values) for at, values in slots.items()}
    for at, before in soil.items():
        if own.changes_air(at * SLOT):
            continue
        highest = max((soil[one] for one in range(at - 12, at) if one in soil), default=before)
        for later in range(at + 1, at + 19):
            stays = [soil[one] for one in range(later, later + 6) if one in soil]
            if len(stays) >= 3 and min(stays) >= max(before, highest) + WATERED_BY and not own.changes_air(later * SLOT):
                return True
    return False
