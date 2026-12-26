"""The body: readings become needs, neutral facts and a gut feeling, and decide when a moment starts.

`look` describes the body and `notice` says whether something happened. Both are plain functions of what they are given.

`notice` learns from `LifeState.event_times` what was already told. After each moment, whatever started it, the caller
writes the time of its event under every key that `event_keys(event)` returns:

    touched, watered, night_began, night_ended, quiet, chat, reflection
    need_unmet:<need>, need_met:<need>, sudden_change:<need>        with <need> a value of `Need`

One event can tell several things, so it can have several keys. A need stays open from `need_unmet:<need>` until a later
`need_met:<need>`. Whatever was not told has no key, so it is still noticed at a later call.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import math
from operator import itemgetter
from typing import Final, Literal, NamedTuple
from zoneinfo import ZoneInfo

from .config import Comfort, Settings
from .gaps import lived
from .ports import ReadingHistory
from .types import NEUTRAL, BodyState, Cause, Event, EventKind, Fact, LifeState, Need, NeedState, Pad, Reading, Sensor, SensorStatus

type Side = Literal["too_little", "right", "too_much"]
type Trend = Literal["improving", "steady", "worsening"]
type Phase = Literal["day", "twilight", "night"]

# All numbers are starting values, not measurements.

# ---------- needs ----------
SENSOR_OF: Final[dict[Need, Sensor]] = {
    Need.WATER: Sensor.SOIL_MOISTURE,
    Need.WARMTH: Sensor.TEMPERATURE,
    Need.AIR_MOISTURE: Sensor.HUMIDITY,
    Need.LIGHT: Sensor.LIGHT,
    Need.REST: Sensor.LIGHT,
    Need.CALM: Sensor.SHOCKS,
}
DAILY_NEEDS: Final = (Need.LIGHT, Need.REST)  # these start afresh each day and each night
JUMPY_NEEDS: Final = (Need.LIGHT, Need.REST, Need.CALM)  # clouds, lamps and hands come and go within minutes
TEMPERATURE_MARGIN: Final = 10.0  # degrees outside the range at which comfort is 0; soil and air reach it at 0 or 100%
FULL_LIGHT: Final = 10_000.0  # lux at night at which rest is 0
TAPS_FOR_NO_CALM: Final = 12.0
TAP_HALF_LIFE_MINUTES: Final = 15.0
UNMET_BELOW: Final = 0.9  # comfort under which a need counts as unmet
# How far inside its range a value must be before the need counts as met again. A DHT11 measures in whole steps
MET_MARGIN: Final[dict[Need, float]] = {Need.WATER: 1.0, Need.WARMTH: 0.5, Need.AIR_MOISTURE: 2.0}
MET_LIGHT_RATIO: Final = 1.2
MET_CALM: Final = 0.95
FLIP_PAUSE_MINUTES: Final = 30.0  # a jumpy need changes between met and unmet at most this often
TREND_HOURS: Final = 3.0
TREND_STEP: Final = 0.11  # smaller changes of comfort are steady; one whole step of soil or temperature is 0.1

# ---------- trust ----------
# Equal at every one of so many moments, so many hours apart, is stuck. The board measures temperature, air humidity and
# soil in whole steps, so they may honestly stay equal for long. Light counts by day only. Soil at 0 or 100% never counts
STUCK_AFTER: Final[dict[Sensor, tuple[int, float]]] = {
    Sensor.TEMPERATURE: (24, 2.0),
    Sensor.HUMIDITY: (24, 1.0),
    Sensor.SOIL_MOISTURE: (24, 4.0),
    Sensor.LIGHT: (6, 0.5),
}
SURE_DAYLIGHT_BEFORE_END: Final = 3  # so many hours before the day hours end the sun is up in every season

# ---------- change ----------
CHANGE_MINUTES: Final = 30.0  # sudden change, watering and relief compare with this long ago
SUDDEN: Final[dict[Sensor, float]] = {  # light in tenfold steps
    Sensor.TEMPERATURE: 3.0,
    Sensor.HUMIDITY: 15.0,
    Sensor.SOIL_MOISTURE: 10.0,
    Sensor.LIGHT: 1.2,
}
DARK_LUX: Final = 10.0  # added to light before comparing, so that noise in the dark is no change
CHANGE_NOISE: Final = 0.4  # share of a sudden change that is not felt yet
# The same change at the same time of the day before is half as new, and after two such days it is routine
ROUTINE_DAYS: Final = 3  # days to look back, one more than needed, so that one odd day does not make it news again
ROUTINE_AFTER: Final = 2
ROUTINE_MINUTES: Final = 60  # how much earlier or later still counts as the same time
ROUTINE_STEP: Final = 10
ROUTINE_SHARE: Final = 0.5  # a change more than twice as large as before is new after all
WATERED_RISE: Final = 5.0  # percentage points
WATERED_SHARE: Final = 0.15  # and at least this share of the earlier value
SOAK_MINUTES: Final = 30.0  # a rise this soon after a watering belongs to it
WATER_GAP_HOURS: Final = 24  # how far back to look for soil moisture when the sensor was silent
TOUCH_PAUSE_MINUTES: Final = 10.0  # taps within this time belong to the same touch
NIGHT_NEWS_HOURS: Final = 1.0  # later than this, the start or end of the night is no news
DRAFT_COOLING: Final = 2.0
DRAFT_HUMIDITY: Final = 8.0

# ---------- gut feeling ----------
# All are below 1, so that no need alone fills the scale. A second trouble still makes it worse, and its end is still felt
NEED_WEIGHTS: Final[dict[Need, float]] = {
    Need.WATER: 0.85,
    Need.WARMTH: 0.8,
    Need.LIGHT: 0.6,
    Need.AIR_MOISTURE: 0.5,
    Need.REST: 0.5,
    Need.CALM: 0.4,
}
AT_EASE: Final = Pad(pleasure=0.2, arousal=-0.1, dominance=0.1)
AT_EASE_AND_BORED: Final = Pad(pleasure=-0.15, arousal=-0.25, dominance=0.0)
EASE_STRENGTH: Final = 0.1
RELIEF_PLEASURE: Final = 0.8
RELIEF_DOMINANCE: Final = 0.3
SLOW_RELIEF: Final = 0.5  # share of a relief that came over the last `TREND_HOURS` instead of just now
DISTRESS_AROUSAL: Final = 0.5
CHANGE_AROUSAL: Final = 0.6
DISTRESS_DOMINANCE: Final = 0.3
WEAR_DOMINANCE: Final = 0.6
WEAR_HOURS: Final = 12.0  # hours after which about two thirds of the wear has set in

# ---------- facts ----------
FACT_LIMIT: Final = 6
DRY_AIR_KPA: Final = 2.0
DAMP_AIR_KPA: Final = 0.8
WARM_LAMP_KELVIN: Final = 3500.0
LAMP_LUX: Final = 50.0  # more than street light or the moon gives
COLOR_SHARE: Final = 0.45  # of the red, green and blue counts together
COLOR_COUNTS: Final = 300.0  # the board needs as many to work out a colour

LABELS: Final[dict[Sensor, str]] = {
    Sensor.SOIL_MOISTURE: "Soil moisture",
    Sensor.TEMPERATURE: "Temperature",
    Sensor.HUMIDITY: "Air humidity",
    Sensor.LIGHT: "Light",
}
SENSOR_NAMES: Final[dict[Sensor, str]] = {
    Sensor.SOIL_MOISTURE: "soil moisture sensor",
    Sensor.TEMPERATURE: "temperature sensor",
    Sensor.HUMIDITY: "air humidity sensor",
    Sensor.LIGHT: "light sensor",
    Sensor.SHOCKS: "touch sensor",
}
UNITS: Final[dict[Sensor, str]] = {
    Sensor.SOIL_MOISTURE: "%",
    Sensor.TEMPERATURE: " °C",
    Sensor.HUMIDITY: "%",
    Sensor.LIGHT: " lux",
}
NEED_NAMES: Final[dict[Need, str]] = {
    Need.WATER: "water",
    Need.WARMTH: "warmth",
    Need.AIR_MOISTURE: "air moisture",
    Need.LIGHT: "light",
    Need.REST: "darkness at night",
    Need.CALM: "standing still",
}
VALUE_NEEDS: Final = (Need.WATER, Need.WARMTH, Need.AIR_MOISTURE, Need.LIGHT)  # one for each sensor in LABELS
PER_NEED: Final = (EventKind.NEED_UNMET, EventKind.NEED_MET, EventKind.SUDDEN_CHANGE)
SIDES: Final[dict[Side, str]] = {"too_little": ": too little", "right": "", "too_much": ": too much"}
FAULTS: Final[dict[SensorStatus, str]] = {
    SensorStatus.FAILED: "seems to have failed",
    SensorStatus.OUT_OF_RANGE: "gives an impossible value",
    SensorStatus.STUCK: "keeps giving exactly the same value",
    SensorStatus.MISSING: "gives no value",
}


def _key(kind: EventKind, need: Need | None = None) -> str:
    return f"{kind}:{need}" if need else f"{kind}"


# How the first words of an event's facts say what is told, so that `event_keys` can read it back from a saved event
NEWS: Final[dict[str, str]] = {
    "The plant was touched or shaken": _key(EventKind.TOUCHED),
    "Soil moisture rose from": _key(EventKind.WATERED),
    "The night began": _key(EventKind.NIGHT_BEGAN),
    "The night ended": _key(EventKind.NIGHT_ENDED),
    **{f"The need for {name} is not met": _key(EventKind.NEED_UNMET, need) for need, name in NEED_NAMES.items()},
    **{f"The need for {name} is still not met": _key(EventKind.NEED_UNMET, need) for need, name in NEED_NAMES.items()},
    **{f"The need for {name} is met again": _key(EventKind.NEED_MET, need) for need, name in NEED_NAMES.items()},
    **{f"{LABELS[SENSOR_OF[need]]} changed suddenly": _key(EventKind.SUDDEN_CHANGE, need) for need in VALUE_NEEDS},
}


def event_keys(event: Event) -> tuple[str, ...]:
    """Return the keys of `LifeState.event_times` under which the time of an event belongs."""
    keys = [key for fact in event.facts for start, key in NEWS.items() if fact.text.startswith(start)]
    if not any(key.partition(":")[0] == event.kind for key in keys):
        # An event that `notice` did not write
        needs = event.needs if event.kind in PER_NEED else ()
        keys = [*(_key(event.kind, need) for need in needs or (None,)), *keys]
    return tuple(dict.fromkeys(keys))


# ---------- time ----------


def _minutes(start: datetime, end: datetime) -> float:
    # In UTC, because two times in the same zone are otherwise subtracted without summer time
    return (end.astimezone(UTC) - start.astimezone(UTC)).total_seconds() / 60


def _is_between(hour: int, hours: tuple[int, int]) -> bool:
    start, end = hours
    return start <= hour < end if start <= end else hour >= start or hour < end


def _phase(time: datetime, comfort: Comfort) -> Phase:
    hour = time.astimezone(ZoneInfo(comfort.timezone)).hour
    if _is_between(hour, comfort.night_hours):
        return "night"
    return "day" if _is_between(hour, comfort.day_hours) else "twilight"


def _last_time_at(hour: int, now: datetime, comfort: Comfort) -> datetime:
    """Return when it was last this hour in the plant's own timezone, in UTC."""
    local = now.astimezone(ZoneInfo(comfort.timezone))
    found = local.replace(hour=hour, minute=0, second=0, microsecond=0, fold=0)
    if found.astimezone(UTC) > now.astimezone(UTC):
        found -= timedelta(days=1)  # by the clock on the wall, so also right when summer time starts or ends
    return found.astimezone(UTC)


# ---------- readings ----------


@dataclass(frozen=True)
class _Scene:
    """The latest reading with what is needed to understand it. Times are in UTC."""

    now: datetime
    reading: Reading
    recent: tuple[Reading, ...]  # the hour before the latest reading, oldest first
    history: ReadingHistory
    comfort: Comfort
    settings: Settings
    status: dict[Sensor, SensorStatus]

    @property
    def phase(self) -> Phase:
        return _phase(self.now, self.comfort)

    @property
    def age(self) -> float:
        return max(0.0, _minutes(self.reading.time, self.now))

    @property
    def stale(self) -> bool:
        return self.age > self.settings.stale_minutes

    def value(self, sensor: Sensor) -> float | None:
        """Return the latest value if it can be trusted."""
        return self.reading.values.get(sensor) if self.status[sensor] == SensorStatus.OK else None

    def reference(self, sensor: Sensor, since: datetime | None = None) -> Reading | None:
        """Return the oldest reading of the last `CHANGE_MINUTES` with a usable value, not older than `since`."""
        start = self.reading.time - timedelta(minutes=CHANGE_MINUTES)
        start = max(start, since) if since else start
        return next((old for old in self.recent if old.time >= start and _usable(old, sensor, self.comfort) is not None), None)


def _all_zero(reading: Reading) -> bool:
    """Whether every light value is exactly 0, which the board sends when its light sensor does not answer."""
    return reading.color is not None and not any(reading.color.model_dump().values()) and not reading.values.get(Sensor.LIGHT)


def _usable(reading: Reading, sensor: Sensor, comfort: Comfort) -> float | None:
    """Return a value of an earlier reading, None when it is missing or a failed light sensor by day."""
    if sensor == Sensor.LIGHT and _all_zero(reading) and _phase(reading.time, comfort) == "day":
        return None
    return reading.values.get(sensor)


def _light_failed(reading: Reading, history: ReadingHistory, comfort: Comfort) -> bool:
    """Recognise a light sensor that does not answer.

    By day even a dark room gives some counts at the board's highest gain, so four zeros mean no answer. In the dark they
    are honest, unless the values have been zero ever since it was certainly day.
    """
    if not _all_zero(reading):
        return False
    if _phase(reading.time, comfort) == "day":
        return True
    time = _last_time_at((comfort.day_hours[1] - SURE_DAYLIGHT_BEFORE_END) % 24, reading.time, comfort)
    seen = 0
    while time < reading.time.astimezone(UTC):
        old = history.latest(time)
        if old is not None and _minutes(old.time, time) < 60:
            if not _all_zero(old):
                return False
            seen += 1
        elif not seen:
            return False  # nothing is known from the time that it was day
        time += timedelta(hours=1)
    return seen > 0


def _is_stuck(sensor: Sensor, reading: Reading, history: ReadingHistory, comfort: Comfort) -> bool:
    value = reading.values[sensor]
    if sensor not in STUCK_AFTER or (sensor == Sensor.SOIL_MOISTURE and value in {0, 100}):
        return False
    count, step_hours = STUCK_AFTER[sensor]
    for number in range(count + 1):
        time = reading.time - timedelta(hours=number * step_hours)
        if sensor == Sensor.LIGHT and _phase(time, comfort) != "day":
            return False
        old = history.latest(time) if number else reading
        if old is None or _minutes(old.time, time) >= step_hours * 60 or old.values.get(sensor) != value:
            return False
    return True


def _status(sensor: Sensor, reading: Reading, history: ReadingHistory, comfort: Comfort) -> SensorStatus:
    has_value = sensor in reading.values
    status = reading.status.get(sensor, SensorStatus.OK if has_value else SensorStatus.MISSING)
    if status != SensorStatus.OK:
        return status
    if not has_value:
        return SensorStatus.MISSING
    if sensor == Sensor.LIGHT and _light_failed(reading, history, comfort):
        return SensorStatus.FAILED
    return SensorStatus.STUCK if _is_stuck(sensor, reading, history, comfort) else SensorStatus.OK


def _scene(now: datetime, reading: Reading, history: ReadingHistory, comfort: Comfort, settings: Settings) -> _Scene:
    recent = history.between(reading.time - timedelta(hours=1), reading.time)
    return _Scene(
        now=now.astimezone(UTC),
        reading=reading,
        recent=tuple(old for old in recent if old.time < reading.time),
        history=history,
        comfort=comfort,
        settings=settings,
        status={sensor: _status(sensor, reading, history, comfort) for sensor in SENSOR_NAMES},
    )


# ---------- needs ----------


def _within(value: float, limits: tuple[float, float], low_margin: float, high_margin: float) -> tuple[float, Side]:
    low, high = limits
    if value < low:
        return max(0.0, 1 - (low - value) / max(low_margin, 1e-9)), "too_little"
    if value > high:
        return max(0.0, 1 - (value - high) / max(high_margin, 1e-9)), "too_much"
    return 1.0, "right"


def _range(sensor: Sensor, comfort: Comfort) -> tuple[float, float]:
    return {Sensor.SOIL_MOISTURE: comfort.soil_moisture, Sensor.TEMPERATURE: comfort.temperature, Sensor.HUMIDITY: comfort.humidity}[sensor]


def _met(need: Need, value: float, phase: Phase, comfort: Comfort) -> tuple[float | None, Side]:
    """Return the comfort that a value gives and its side; None when the need does not apply in this part of the day."""
    if need == Need.CALM:
        calm = max(0.0, 1 - value / TAPS_FOR_NO_CALM)
        return calm, "too_much" if calm < 1 else "right"
    if need == Need.LIGHT:
        if phase != "day":
            return None, "right"
        # Light is perceived in ratios, so distances are logarithmic
        share = math.log1p(value) / math.log1p(comfort.day_light_lux)
        return min(1.0, share), "too_little" if share < 1 else "right"
    if need == Need.REST:
        if phase != "night":
            return None, "right"
        limit = comfort.night_light_lux
        if value <= limit:
            return 1.0, "right"
        return max(0.0, 1 - math.log(value / limit) / math.log(max(FULL_LIGHT / limit, 2.0))), "too_much"
    sensor = SENSOR_OF[need]
    low, high = _range(sensor, comfort)
    margins = (TEMPERATURE_MARGIN, TEMPERATURE_MARGIN) if need == Need.WARMTH else (low, 100 - high)
    return _within(value, (low, high), *margins)


def _taps(readings: Iterable[Reading], now: datetime) -> float:
    """Return the taps, each counting for less as time passes."""
    return sum(old.values.get(Sensor.SHOCKS, 0.0) * 0.5 ** (max(0.0, _minutes(old.time, now)) / TAP_HALF_LIFE_MINUTES) for old in readings)


def _comfort_before(need: Need, scene: _Scene, hours: float) -> float | None:
    """Return the comfort some hours ago, by what the need asks at this part of the day."""
    sensor, time = SENSOR_OF[need], scene.reading.time - timedelta(hours=hours)
    if need in DAILY_NEEDS and (asked := _asked_since(need, scene)) > time:
        time = min(asked, scene.reading.time)  # daybreak is no improvement, because nobody asked for light at night
    value = _value_near(scene, sensor, time)
    if value is None:
        oldest = next((old for old in scene.recent if _usable(old, sensor, scene.comfort) is not None), None)
        value = oldest.values[sensor] if oldest else None
    return None if value is None else _met(need, value, scene.phase, scene.comfort)[0]


def _value_near(scene: _Scene, sensor: Sensor, time: datetime) -> float | None:
    if sensor != Sensor.LIGHT:
        return scene.history.value_at(sensor, time)
    old = scene.history.latest(time)  # the whole reading, to leave out a failed light sensor
    return _usable(old, sensor, scene.comfort) if old and _minutes(old.time, time) <= CHANGE_MINUTES else None


def _trend(need: Need, comfort_now: float, scene: _Scene) -> Trend:
    if need == Need.CALM:
        if scene.reading.values[Sensor.SHOCKS]:
            return "worsening"
        return "improving" if comfort_now < MET_CALM else "steady"
    before = _comfort_before(need, scene, TREND_HOURS)
    if before is None or abs(comfort_now - before) < TREND_STEP:
        return "steady"
    return "improving" if comfort_now > before else "worsening"


def _asked_since(need: Need, scene: _Scene) -> datetime:
    """Return when light was last asked for in the morning, or darkness in the evening."""
    hours = scene.comfort.day_hours if need == Need.LIGHT else scene.comfort.night_hours
    return _last_time_at(hours[0], scene.now, scene.comfort)


def _looked_at(body: BodyState) -> datetime:
    return body.time + timedelta(minutes=body.readings_age_minutes)


def _unmet_hours(need: Need, comfort_now: float | None, side: Side, previous: BodyState | None, scene: _Scene) -> float:
    """Return how long a need has been unmet. While that is unknown, an unmet need is taken to last."""
    if previous is None:
        return 0.0
    before = previous.need(need)
    was_unmet = before.unmet_hours > 0 or (before.comfort is not None and before.comfort < UNMET_BELOW)
    # A value that hovers just outside the range keeps the time; inside the range the need is met
    is_met = comfort_now is not None and comfort_now >= 1
    turned = comfort_now is not None and before.comfort is not None and side != before.side
    if not was_unmet or is_met or turned:
        return 0.0
    hours = before.unmet_hours + max(0.0, _minutes(_looked_at(previous), scene.now)) / 60
    if need in DAILY_NEEDS:
        hours = min(hours, _minutes(_asked_since(need, scene), scene.now) / 60)
    return hours


def _need_state(need: Need, scene: _Scene, previous: BodyState | None) -> NeedState:
    sensor = SENSOR_OF[need]
    value = scene.value(sensor)
    applies = need not in DAILY_NEEDS or scene.phase == ("day" if need == Need.LIGHT else "night")
    if value is None or scene.age > scene.settings.unknown_minutes:
        hours = _unmet_hours(need, None, "right", previous, scene) if applies else 0.0
        return NeedState(need=need, comfort=None, unmet_hours=hours, reliable=False)
    if not applies:
        return NeedState(need=need, comfort=None)
    if need == Need.CALM:
        value = _taps((*scene.recent, scene.reading), scene.now)
    comfort_now, side = _met(need, value, scene.phase, scene.comfort)
    if comfort_now is None:
        return NeedState(need=need, comfort=None)
    if need == Need.CALM and comfort_now > 0.99:
        comfort_now, side = 1.0, "right"  # taps fade without ever reaching 0
    return NeedState(
        need=need,
        comfort=comfort_now,
        side=side,
        trend=_trend(need, comfort_now, scene),
        unmet_hours=_unmet_hours(need, comfort_now, side, previous, scene),
    )


# ---------- change ----------


class _Change(NamedTuple):
    sensor: Sensor
    now: float
    before: float
    minutes: float
    size: float  # 1 is just sudden


def _change(scene: _Scene, sensor: Sensor, since: datetime | None = None) -> _Change | None:
    """Return how much a value changed within `CHANGE_MINUTES`."""
    value, old = scene.value(sensor), scene.reference(sensor, since)
    if value is None or old is None:
        return None
    before = old.values[sensor]
    return _Change(sensor, value, before, _minutes(old.time, scene.reading.time), abs(_step(sensor, before, value)))


def _step(sensor: Sensor, before: float, value: float) -> float:
    """Return the size of a change with its direction; 1 is just sudden."""
    step = math.log10((value + DARK_LUX) / (before + DARK_LUX)) if sensor == Sensor.LIGHT else value - before
    return step / SUDDEN[sensor]


def _newness(change: _Change, scene: _Scene) -> float:
    """Return 1 for a new change down to 0 for one that came at this time on most of the last days, such as a lamp going off."""
    local = scene.reading.time.astimezone(ZoneInfo(scene.comfort.timezone))
    wanted = ROUTINE_SHARE * _step(change.sensor, change.before, change.now)
    span = int(CHANGE_MINUTES) // ROUTINE_STEP
    seen = 0
    for days in range(1, ROUTINE_DAYS + 1):
        middle = (local - timedelta(days=days)).astimezone(UTC)  # by the clock on the wall
        minutes = range(-ROUTINE_MINUTES - int(CHANGE_MINUTES), ROUTINE_MINUTES + 1, ROUTINE_STEP)
        values = [_value_near(scene, change.sensor, middle + timedelta(minutes=minute)) for minute in minutes]
        steps = [_step(change.sensor, a, b) for a, b in zip(values, values[span:], strict=False) if a is not None and b is not None]
        seen += any(step >= wanted if wanted > 0 else step <= wanted for step in steps)
    return max(0.0, 1 - seen / ROUTINE_AFTER)


def _touch_newness(scene: _Scene) -> float:
    """Return 1 for a touch out of nowhere down to 0 for one that came at this time on most of the last days."""
    local = scene.reading.time.astimezone(ZoneInfo(scene.comfort.timezone))
    span = timedelta(minutes=ROUTINE_MINUTES)
    middles = [(local - timedelta(days=days)).astimezone(UTC) for days in range(1, ROUTINE_DAYS + 1)]
    seen = sum(any(old.values.get(Sensor.SHOCKS) for old in scene.history.between(middle - span, middle + span)) for middle in middles)
    return max(0.0, 1 - seen / ROUTINE_AFTER)


def _last_soil_before(scene: _Scene, time: datetime) -> Reading | None:
    """Return the last reading with soil moisture before a time, also when the sensor gave nothing for hours since."""
    if known := [old for old in scene.recent if Sensor.SOIL_MOISTURE in old.values and old.time <= time]:
        return known[-1]
    for hours in range(1, WATER_GAP_HOURS):  # in steps, because a silent day has thousands of readings
        found = scene.history.latest(time - timedelta(hours=hours))
        if found is None:
            return None
        if _minutes(found.time, time) > WATER_GAP_HOURS * 60:
            return None
        if Sensor.SOIL_MOISTURE in found.values:
            later = scene.history.between(found.time, min(time, found.time + timedelta(hours=1)))
            return next((old for old in reversed(later) if Sensor.SOIL_MOISTURE in old.values), found)
    return None


def _watering(scene: _Scene, last: datetime | None) -> _Change | None:
    """Return the rise of soil moisture when it is large enough to be water, and not the rest of the last watering."""
    value = scene.value(Sensor.SOIL_MOISTURE)
    if value is None:
        return None
    soaked = last + timedelta(minutes=SOAK_MINUTES) if last else None
    old = scene.reference(Sensor.SOIL_MOISTURE, soaked)
    if old is None:
        old = _last_soil_before(scene, scene.reading.time - timedelta(microseconds=1))
        if old is None or (soaked and old.time < soaked):
            return None
    before = old.values[Sensor.SOIL_MOISTURE]
    if value - before < max(WATERED_RISE, WATERED_SHARE * before):
        return None
    return _Change(Sensor.SOIL_MOISTURE, value, before, _minutes(old.time, scene.reading.time), 1.0)


# ---------- gut feeling ----------


def _weight(need: Need, sensitivity: Mapping[Need, float]) -> float:
    """Return how much a need counts for this plant. The power keeps it below 1, however sensitive the plant is."""
    return 1 - (1 - NEED_WEIGHTS[need]) ** sensitivity[need] if need in sensitivity else NEED_WEIGHTS[need]


def _discomfort(comforts: dict[Need, float], sensitivity: Mapping[Need, float]) -> float:
    """Combine needs so that the worst one leads and the others add to it."""
    left = 1.0
    for need, comfort_now in comforts.items():
        left *= 1 - _weight(need, sensitivity) * (1 - comfort_now)
    return 1 - left


def discomfort_of(body: BodyState) -> float:
    """Return how much the needs that are known hurt together, 0 to 1, as a plant feels them that is not more sensitive than others."""
    return _discomfort({one.need: one.comfort for one in body.needs if one.reliable and one.comfort is not None}, {})


def _relief(now: dict[Need, float], scene: _Scene, previous: BodyState | None, sensitivity: Mapping[Need, float]) -> float:
    """Return how much discomfort went away: since half an hour ago, since the last look, or slowly in the last hours."""
    recently: dict[Need, float] = {}
    earlier: dict[Need, float] = {}
    for need in now:
        if need == Need.CALM:
            continue
        sensor = SENSOR_OF[need]
        old = scene.reference(sensor, _asked_since(need, scene) if need in DAILY_NEEDS else None)
        before = _met(need, old.values[sensor], scene.phase, scene.comfort)[0] if old else None
        if before is not None:
            recently[need] = before
        if (before := _comfort_before(need, scene, TREND_HOURS)) is not None:
            earlier[need] = before
    last_look = {state.need: state.comfort for state in previous.needs if state.reliable and state.comfort is not None} if previous else {}
    drops = [0.0]
    for before, share in ((recently, 1.0), (last_look, 1.0), (earlier, SLOW_RELIEF)):
        # In the order of Need, because a set would add up in a different order each run
        shared = [need for need in Need if need in now and need in before]
        then, still = ({need: comforts[need] for need in shared} for comforts in (before, now))
        drops.append(share * (_discomfort(then, sensitivity) - _discomfort(still, sensitivity)))
    return max(drops)


def _speed(scene: _Scene) -> float:
    """Return how fast things change, 0 to 1. What happens every day at this time counts for little or nothing."""
    speed = 0.0
    for sensor in SUDDEN:
        change = _change(scene, sensor)
        if change and change.size > CHANGE_NOISE:
            speed = max(speed, min(1.0, (change.size - CHANGE_NOISE) / (1 - CHANGE_NOISE)) * _newness(change, scene))
    return speed


def _gut(
    needs: Sequence[NeedState],
    scene: _Scene,
    previous: BodyState | None,
    sensitivity: Mapping[Need, float],
    dullness: float,
) -> tuple[Pad, float]:
    """Return what the reliable needs feel like and how strongly. Without any, that is nothing."""
    now = {state.need: state.comfort for state in needs if state.reliable and state.comfort is not None}
    if not now:
        return NEUTRAL, 0.0
    discomfort = _discomfort(now, sensitivity)
    relief = 0.0 if scene.stale else _relief(now, scene, previous, sensitivity)
    speed = 0.0 if scene.stale else _speed(scene)
    if Need.CALM in now and scene.reading.values.get(Sensor.SHOCKS) and not scene.stale:
        speed = max(speed, _touch_newness(scene))
    longest = max((state.unmet_hours for state in needs if state.need in now), default=0.0)
    wear = (1 - math.exp(-longest / WEAR_HOURS)) * min(1.0, 2 * discomfort)
    ease = 1 - min(1.0, 4 * discomfort)  # contentment gives way quickly once a need is unmet
    at_ease = AT_EASE.towards(AT_EASE_AND_BORED, dullness)  # comfort that never changes is felt less and less
    feeling = Pad.clipped(
        ease * at_ease.pleasure - discomfort + RELIEF_PLEASURE * relief,
        ease * at_ease.arousal + DISTRESS_AROUSAL * discomfort * (1 - wear / 2) + CHANGE_AROUSAL * speed,
        ease * at_ease.dominance - DISTRESS_DOMINANCE * discomfort - WEAR_DOMINANCE * wear + RELIEF_DOMINANCE * relief,
    )
    return feeling, min(1.0, max(EASE_STRENGTH, discomfort, relief, CHANGE_AROUSAL * speed))


# ---------- facts ----------


def _number(value: float, sensor: Sensor) -> str:
    rounded = round(value) if sensor == Sensor.LIGHT and value >= 10 else round(value, 1)
    return f"{rounded:.10g}{UNITS[sensor]}"


def _count(number: float, name: str) -> str:
    return f"{number:.10g} {name}{'' if number == 1 else 's'}"


def _span(minutes: float) -> str:
    if minutes < 1:
        return "less than a minute"
    return _count(round(minutes), "minute") if minutes < 90 else _count(round(minutes / 60), "hour")


def _usual(sensor: Sensor, scene: _Scene) -> str:
    if sensor == Sensor.LIGHT:
        return {
            "day": f" By day {scene.comfort.day_light_lux:g} lux or more is usual.",
            "night": f" At night up to {scene.comfort.night_light_lux:g} lux is usual.",
            "twilight": "",
        }[scene.phase]
    low, high = _range(sensor, scene.comfort)
    return f" The usual range is {low:g} to {high:g}{UNITS[sensor]}."


def _value_fact(sensor: Sensor, scene: _Scene) -> Fact | None:
    """State a value with its usual range, its trend and yesterday's value at this time."""
    value = scene.value(sensor)
    if value is None:
        return None
    text = f"{LABELS[sensor]} {'was' if scene.stale else 'is'} {_number(value, sensor)}.{_usual(sensor, scene)}"
    earlier = _value_near(scene, sensor, scene.reading.time - timedelta(hours=TREND_HOURS))
    if earlier is not None and _number(earlier, sensor) != _number(value, sensor):
        text += f" It was {_number(earlier, sensor)} {TREND_HOURS:g} hours before."
    local = scene.reading.time.astimezone(ZoneInfo(scene.comfort.timezone))
    yesterday = _value_near(scene, sensor, (local - timedelta(days=1)).astimezone(UTC))
    if yesterday is not None:
        text += f" It was {_number(yesterday, sensor)} at this time yesterday."
    return Fact(text=text, sensors=(sensor,))


def _fault_facts(scene: _Scene) -> list[tuple[float, Fact]]:
    faults = [sensor for sensor in SENSOR_NAMES if scene.status[sensor] != SensorStatus.OK]
    facts = []
    if known := [sensor for sensor in faults if sensor != Sensor.SHOCKS]:
        texts = [f"the {SENSOR_NAMES[sensor]} {FAULTS[scene.status[sensor]]}" for sensor in known]
        text = "; ".join(texts)
        text = f"{text[0].upper()}{text[1:]}."
        last = _last_soil_before(scene, scene.reading.time) if scene.status[Sensor.SOIL_MOISTURE] == SensorStatus.MISSING else None
        if last:
            value = _number(last.values[Sensor.SOIL_MOISTURE], Sensor.SOIL_MOISTURE)
            text += f" The last soil moisture measured was {value}, {_span(_minutes(last.time, scene.now))} ago."
        facts.append((75.0, Fact(text=text, sensors=tuple(known))))
    if Sensor.SHOCKS in faults:
        text = f"The {SENSOR_NAMES[Sensor.SHOCKS]} {FAULTS[scene.status[Sensor.SHOCKS]]}."
        facts.append((15.0, Fact(text=text, sensors=(Sensor.SHOCKS,))))
    return facts


def _air_facts(scene: _Scene) -> list[tuple[float, Fact]]:
    """Describe what temperature and air humidity mean together: drying power and drafts."""
    temperature, humidity = scene.value(Sensor.TEMPERATURE), scene.value(Sensor.HUMIDITY)
    if temperature is None or humidity is None:
        return []
    sensors = (Sensor.TEMPERATURE, Sensor.HUMIDITY)
    deficit = 0.61078 * math.exp(17.27 * temperature / (temperature + 237.3)) * (1 - humidity / 100)
    is_usual = DAMP_AIR_KPA <= deficit <= DRY_AIR_KPA
    speed = "at a moderate rate" if is_usual else "slowly" if deficit < DAMP_AIR_KPA else "quickly"
    text = f"The air draws water from the leaves {speed}: its vapour pressure deficit is {deficit:.1f} kPa."
    facts = [(25.0 if is_usual else 45.0, Fact(text=text, sensors=sensors))]
    cooling, moisture = _change(scene, Sensor.TEMPERATURE), _change(scene, Sensor.HUMIDITY)
    if cooling and moisture and cooling.before - cooling.now >= DRAFT_COOLING and abs(moisture.now - moisture.before) >= DRAFT_HUMIDITY:
        text = (
            f"The air cooled by {_number(cooling.before - cooling.now, Sensor.TEMPERATURE)} while its humidity went from "
            f"{_number(moisture.before, Sensor.HUMIDITY)} to {_number(moisture.now, Sensor.HUMIDITY)} in "
            f"{_span(max(cooling.minutes, moisture.minutes))}, as in a draft."
        )
        facts.append((70.0, Fact(text=text, sensors=sensors)))
    return facts


def _light_facts(scene: _Scene) -> list[tuple[float, Fact]]:
    """Describe the kind of light and the length of the day."""
    facts = []
    lux, kelvin = scene.value(Sensor.LIGHT), scene.reading.values.get(Sensor.COLOR_TEMPERATURE)
    if lux is not None and kelvin is not None:
        text = f"The light has a colour temperature of {round(kelvin, -2):g} K"
        is_lamp = kelvin <= WARM_LAMP_KELVIN and lux >= LAMP_LUX
        text += ", which is usual for a warm lamp or a low sun." if is_lamp else "."
        facts.append((42.0 if is_lamp else 22.0, Fact(text=text, sensors=(Sensor.COLOR_TEMPERATURE, Sensor.LIGHT))))
    if lux is not None and scene.phase == "night" and lux > scene.comfort.night_light_lux:
        text = "There is artificial light, or it is still light outside, in the hours of night."
        facts.append((65.0, Fact(text=text, sensors=(Sensor.LIGHT,))))
    color = scene.reading.color
    if lux is not None and color and (total := color.red + color.green + color.blue) >= COLOR_COUNTS:
        name, count = max((("red", color.red), ("green", color.green), ("blue", color.blue)), key=itemgetter(1))
        if count / total >= COLOR_SHARE:
            facts.append((38.0, Fact(text=f"The light is mostly {name}.", sensors=(Sensor.LIGHT_COLOR,))))
    if scene.phase == "night" and (hours := _day_length(scene)) is not None:
        text = f"The past day had about {_count(hours, 'hour')} with {scene.comfort.day_light_lux:g} lux or more."
        facts.append((35.0, Fact(text=text, sensors=(Sensor.LIGHT,))))
    return facts


def _day_length(scene: _Scene) -> float | None:
    """Return the hours of enough light in the last day, to the half hour; None when too little of it was measured."""
    comfort = scene.comfort
    end = _last_time_at(comfort.night_hours[0], scene.reading.time, comfort)
    start = _last_time_at(comfort.night_hours[1], end, comfort)
    values = []
    time, count = end, int(_minutes(start, end) / 30)
    for _ in range(count):
        values.append(_value_near(scene, Sensor.LIGHT, time))
        time -= timedelta(minutes=30)
    known = [value for value in values if value is not None]
    if not known or len(known) < 0.8 * count:
        return None
    return sum(value >= comfort.day_light_lux for value in known) / 2


def _facts(needs: Sequence[NeedState], scene: _Scene) -> tuple[Fact, ...]:
    """Return the facts that matter now, most relevant first."""
    if scene.age > scene.settings.unknown_minutes:
        return (Fact(text=f"The latest readings are {_span(scene.age)} old. The present state is unknown."),)
    ranked: list[tuple[float, Fact]] = []
    if scene.stale:
        ranked.append((100.0, Fact(text=f"The latest readings are {_span(scene.age)} old.")))
    lack = {state.need: NEED_WEIGHTS[state.need] * (1 - state.comfort) for state in needs if state.comfort is not None}
    ordinary = {Sensor.SOIL_MOISTURE: 40.0, Sensor.TEMPERATURE: 36.0, Sensor.LIGHT: 34.0, Sensor.HUMIDITY: 32.0}
    for sensor, rank in ordinary.items():
        worst = max((lack.get(need, 0.0) for need in Need if SENSOR_OF[need] == sensor), default=0.0)
        if fact := _value_fact(sensor, scene):
            ranked.append((80 + 10 * worst if worst else rank, fact))
    readings = (*scene.recent, scene.reading)
    if scene.status[Sensor.SHOCKS] == SensorStatus.OK and (taps := sum(old.values.get(Sensor.SHOCKS, 0.0) for old in readings)):
        ranked.append((72.0, Fact(text=f"The touch sensor counted {_count(taps, 'tap')} in the last hour.", sensors=(Sensor.SHOCKS,))))
    ranked += [*_fault_facts(scene), *_air_facts(scene), *_light_facts(scene)]
    ranked.sort(key=lambda item: -item[0])
    return tuple(fact for _, fact in ranked[:FACT_LIMIT])


def look(
    now: datetime,
    history: ReadingHistory,
    previous: BodyState | None,
    *,
    comfort: Comfort,
    settings: Settings,
    sensitivity: Mapping[Need, float] | None = None,
    dullness: float = 0.0,
) -> BodyState | None:
    """Describe the body as the readings show it.

    Args:
        now: The present, timezone-aware
        history: Past readings
        previous: The last known body, also from before a restart; it tells how long needs have been unmet
        comfort: Ranges in which the plant is well
        settings: When readings are old and when needs are unknown
        sensitivity: How strongly this plant feels each need, 1 when absent. It changes the gut feeling and nothing else
        dullness: How little changed lately, 0 to 1. It changes what being at ease feels like and nothing else

    Returns:
        The body, or None when nothing was ever measured
    """
    reading = history.latest(now)
    if reading is None:
        return None
    scene = _scene(now, reading, history, comfort, settings)
    needs = tuple(_need_state(need, scene, previous) for need in Need)
    gut, strength = _gut(needs, scene, previous, sensitivity or {}, dullness)
    return BodyState(
        time=reading.time,
        needs=needs,
        facts=_facts(needs, scene),
        gut=gut,
        gut_strength=strength,
        readings_age_minutes=scene.age,
    )


# ---------- events ----------


class _News(NamedTuple):
    """One thing that happened."""

    kind: EventKind
    facts: tuple[Fact, ...]
    causes: tuple[Cause, ...] = ()
    need: Need | None = None


def _cause_now(sensor: Sensor, scene: _Scene) -> tuple[Cause, ...]:
    """Name the latest value of a sensor, and the one before it."""
    value = scene.reading.values.get(sensor)
    if value is None:
        return ()
    before = next((old.values[sensor] for old in reversed(scene.recent) if sensor in old.values), None)
    return (Cause(sensor=sensor, value=value, previous=before),)


def _touch_news(scene: _Scene, times: dict[str, datetime]) -> list[_News]:
    last = times.get(EventKind.TOUCHED)
    if scene.status[Sensor.SHOCKS] != SensorStatus.OK or (last and _minutes(last, scene.now) < TOUCH_PAUSE_MINUTES):
        return []
    start = scene.now - timedelta(minutes=scene.settings.stale_minutes)
    start = max(start, last) if last else start
    readings = (*scene.recent, scene.reading)
    tapped = [place for place, old in enumerate(readings) if old.time > start and old.values.get(Sensor.SHOCKS)]
    if not tapped:
        return []
    place = tapped[-1]
    value = readings[place].values[Sensor.SHOCKS]
    before = readings[place - 1].values.get(Sensor.SHOCKS) if place else None
    text = f"The plant was touched or shaken: {_count(sum(readings[tap].values[Sensor.SHOCKS] for tap in tapped), 'tap')}."
    cause = Cause(sensor=Sensor.SHOCKS, value=value, previous=before)
    return [_News(EventKind.TOUCHED, (Fact(text=text, sensors=(Sensor.SHOCKS,)),), (cause,), Need.CALM)]


def _change_news(kind: EventKind, need: Need, change: _Change, text: str) -> _News:
    cause = Cause(sensor=change.sensor, value=change.now, previous=change.before)
    return _News(kind, (Fact(text=text, sensors=(change.sensor,)),), (cause,), need)


def _water_news(scene: _Scene, times: dict[str, datetime]) -> list[_News]:
    rise = _watering(scene, times.get(EventKind.WATERED))
    if rise is None:
        return []
    before, value = _number(rise.before, rise.sensor), _number(rise.now, rise.sensor)
    text = f"Soil moisture rose from {before} to {value} in {_span(rise.minutes)}, as after watering."
    return [_change_news(EventKind.WATERED, Need.WATER, rise, text)]


def _sudden_news(scene: _Scene, times: dict[str, datetime]) -> list[_News]:
    news = []
    for need in VALUE_NEEDS:
        sensor = SENSOR_OF[need]
        # Counted from the last time it was told, so that one change is told once
        change = _change(scene, sensor, times.get(_key(EventKind.SUDDEN_CHANGE, need)))
        if change is None or change.size < 1 or (sensor == Sensor.SOIL_MOISTURE and change.now > change.before):
            continue
        if not _newness(change, scene):
            continue
        before, value = _number(change.before, sensor), _number(change.now, sensor)
        text = f"{LABELS[sensor]} changed suddenly, from {before} to {value} in {_span(change.minutes)}."
        felt = Need.REST if sensor == Sensor.LIGHT and scene.phase == "night" else need
        news.append(_change_news(EventKind.SUDDEN_CHANGE, felt, change, text))
    return news


def _is_open(need: Need, times: dict[str, datetime], scene: _Scene) -> bool:
    """Whether the plant was told that a need is unmet and not yet that it is met again."""
    unmet, met = times.get(_key(EventKind.NEED_UNMET, need)), times.get(_key(EventKind.NEED_MET, need))
    if unmet is None or (met and met >= unmet):
        return False
    if need in DAILY_NEEDS:
        return unmet >= _asked_since(need, scene)
    return True


def _firmly_met(state: NeedState, scene: _Scene) -> bool:
    """Whether a need is met by enough of a margin that noise will not undo it."""
    if state.comfort is None or state.comfort < MET_CALM:
        return False
    if state.need == Need.CALM:
        return True
    value = scene.reading.values[SENSOR_OF[state.need]]
    if state.need == Need.LIGHT:
        return value >= scene.comfort.day_light_lux * MET_LIGHT_RATIO
    if state.need == Need.REST:
        return value <= scene.comfort.night_light_lux / MET_LIGHT_RATIO
    low, high = _range(SENSOR_OF[state.need], scene.comfort)
    margin = min(MET_MARGIN[state.need], (high - low) / 4)
    return low + margin <= value <= high - margin


def _need_news(body: BodyState, scene: _Scene, state: LifeState) -> tuple[list[_News], list[_News], list[_News]]:
    """Return the needs that are newly unmet, met again, and still unmet when it is time to repeat that."""
    unmet, met, ongoing = [], [], []
    times = state.event_times
    for need_state in body.needs:
        need, sensor = need_state.need, SENSOR_OF[need_state.need]
        if not need_state.reliable or need_state.comfort is None:
            continue
        is_open = _is_open(need, times, scene)
        told = [time for kind in (EventKind.NEED_UNMET, EventKind.NEED_MET) if (time := times.get(_key(kind, need)))]
        is_paused = need in JUMPY_NEEDS and any(_minutes(time, scene.now) < FLIP_PAUSE_MINUTES for time in told)
        start, causes = f"The need for {NEED_NAMES[need]} is", _cause_now(sensor, scene)
        value_fact = _value_fact(sensor, scene) if sensor in LABELS else None
        more = (value_fact,) if value_fact else ()
        side = {Need.REST: ": too much light", Need.CALM: ""}.get(need, SIDES[need_state.side])

        def tell(kind: EventKind, text: str, item: tuple = (need, sensor, causes, more)) -> _News:
            return _News(kind, (Fact(text=text, sensors=(item[1],)), *item[3]), item[2], item[0])

        if need_state.comfort < UNMET_BELOW:
            before = state.body.need(need) if state.body else None
            has_turned = before is not None and before.comfort is not None and {before.side, need_state.side} == {"too_little", "too_much"}
            if (not is_open and not is_paused) or has_turned:
                unmet.append(tell(EventKind.NEED_UNMET, f"{start} not met{side}."))
            elif is_open:
                span = f" after {_span(need_state.unmet_hours * 60)}" if need_state.unmet_hours >= 1 else ""
                ongoing.append(tell(EventKind.NEED_UNMET, f"{start} still not met{span}{side}."))
        elif is_open and not is_paused and _firmly_met(need_state, scene):
            met.append(tell(EventKind.NEED_MET, f"{start} met again."))
    # All problems are repeated together, and along with a new one, so that several do not each start their own moments
    last = max((time for need in Need if (time := times.get(_key(EventKind.NEED_UNMET, need)))), default=scene.now)
    is_due = _minutes(last, scene.now) >= scene.settings.repeat_hours * 60
    return unmet, met, ongoing if unmet or is_due else []


def _night_news(now: datetime, state: LifeState, comfort: Comfort) -> list[_News]:
    is_night = _phase(now, comfort) == "night"
    kind = EventKind.NIGHT_BEGAN if is_night else EventKind.NIGHT_ENDED
    turned = _last_time_at(comfort.night_hours[0 if is_night else 1], now, comfort)
    # Before the first night there is no key yet; the oldest sign of life then tells whether the plant was there
    told = state.event_times.get(kind) or min([*state.event_times.values(), state.mood.updated])
    if told >= turned or _minutes(turned, now) > NIGHT_NEWS_HOURS * 60:
        return []
    local = turned.astimezone(ZoneInfo(comfort.timezone))
    return [_News(kind, (Fact(text=f"The night {'began' if is_night else 'ended'} at {local:%H:%M}."),))]


def _joined(news: Sequence[_News], now: datetime) -> Event:
    """Make one event of the first kind of news, with the facts of all of it."""
    kind = news[0].kind
    causes = {cause.sensor: cause for item in reversed(news) for cause in item.causes}
    order = dict.fromkeys(cause.sensor for item in news for cause in item.causes)
    # Other unmet needs are named too, but not beside a need that is met again, where they would be misread
    kinds = {kind} if kind == EventKind.NEED_MET else {kind, EventKind.NEED_UNMET}
    return Event(
        kind=kind,
        time=now,
        facts=tuple({fact.text: fact for item in news for fact in item.facts}.values()),
        causes=tuple(causes[sensor] for sensor in order),
        needs=tuple(dict.fromkeys(item.need for item in news if item.kind in kinds and item.need)),
    )


def notice(
    now: datetime,
    body: BodyState | None,
    state: LifeState,
    history: ReadingHistory,
    *,
    comfort: Comfort,
    settings: Settings,
) -> Event | None:
    """Decide whether a moment starts, and which.

    Args:
        now: The present, timezone-aware
        body: What `look` returned for this `now`
        state: The life after its last moment; its `event_times` hold what was already told, see the top of this module
        history: The same readings that `look` used
        comfort: Ranges in which the plant is well
        settings: How often things are repeated and when readings are old

    Returns:
        One event with the facts of everything that happened, named after the most urgent; None when nothing did
    """
    news: list[_News] = []
    ongoing: list[_News] = []
    reading = history.latest(body.time) if body else None
    if body and reading and _minutes(body.time, now) <= settings.stale_minutes:
        scene = _scene(now, reading, history, comfort, settings)
        unmet, met, ongoing = _need_news(body, scene, state)
        news = [
            *_touch_news(scene, state.event_times),
            *_water_news(scene, state.event_times),
            *unmet,
            *met,
            *_sudden_news(scene, state.event_times),
        ]
    news += [*_night_news(now, state, comfort), *ongoing]
    if news:
        return _joined(news, now)
    last = max(state.event_times.values(), default=state.mood.updated)
    if (silence := lived(last, now, state.gaps) / timedelta(minutes=1)) >= settings.quiet_hours * 60:
        return Event(kind=EventKind.QUIET, time=now, facts=(Fact(text=f"Nothing has happened for {_span(silence)}."),))
    return None
