"""A simulated plant pot in a room: it holds the true state and sends what the real sensor board would send.

A scenario file plans causes only: weather, care, happenings and faults. What follows from them, such as dry
soil, is worked out here, so readings and events can never contradict each other. The format of a scenario is
explained in configs/scenarios/README.md, the message in _shared/sensor-message.md. How the board measures and
fails follows ../Hardware/Plant_adapter/src/sensors.cpp.

The room is one well-mixed volume of air. All constants are plausible starting values, not measurements.
Times inside this module are seconds since 1970; durations are hours.
"""

from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from pathlib import Path
import random
from typing import Annotated, Any, Final, Literal, NamedTuple, Self
from zoneinfo import ZoneInfo

from pydantic import (
    Field,
    NaiveDatetime,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationError,
    model_serializer,
    model_validator,
)
import yaml

from src.inner_life.config import Comfort
from src.inner_life.types import Need, Shape, Unit

HOUR: Final = 3600.0
DAY: Final = 24 * HOUR
LONGEST_TICK: Final = 300.0  # the physics is worked out at least this often, in seconds

# Soil. Moisture is on the scale of the soil probe: 0 bone dry, 100 as wet as its calibration in water
ML_PER_PERCENT: Final = 10.0  # a pot of about two litres
SOAK_HALF_LIFE: Final = 0.25  # poured water still has to sink in
FIELD_CAPACITY: Final = 80.0  # wetter soil drips into the saucer
DRAIN_HALF_LIFE: Final = 2.0
BRIM: Final = 125.0  # water stands on the soil; more runs over the edge
DRYING: Final = 0.25  # % per hour for each kPa that the air is short of saturation, in the dark
DRYING_BY_LIGHT: Final = 0.6  # bright light makes the plant drink up to this share more
BRIGHT_LUX: Final = 1500.0  # light with half of that effect
DRY_SLOWS: Final = 8.0  # soil this moist dries at half speed

# Room air
WALLS_HOURS: Final = 24.0  # the room follows the outdoor temperature this slowly
LIVING_HEAT: Final = 0.12  # K per hour from people and appliances
SUN_HEAT: Final = 0.7  # K per hour in full sun
HEATER_GAIN: Final = 2.0  # K per hour for each K too cold
HEATER_LIMIT: Final = 3.0  # K per hour
HEATING_DAY: Final = (7, 23)
AIR_HOURS: Final = 3.0  # the room's air is replaced by outdoor air this slowly
LIVING_VAPOUR: Final = 0.1  # kPa per hour from people, cooking and washing
VAPOUR_PER_ML: Final = 0.01  # kPa near the plant for each ml that evaporates
DRAFT_HOURS: Final = 1.5  # replaces both times above when a draft is at its strongest

# Sky
FULL_SUN_LUX: Final = 100_000.0
HORIZON_LUX: Final = 400.0  # with the sun on the horizon
CLOUD_SHADE: Final = 0.75  # share of the light that a closed cover takes away
WINDOW_SKY: Final = 0.6  # share of the light that comes through a window while the sun is not in front of it
WINDOW_SUN: Final = 1.6  # what a clear sun straight in front of it adds

# Calm
CALM_PER_TOUCH: Final = 0.25
MOVE_TOUCHES: Final = 3  # being moved shakes the plant this many times
CALM_HALF_LIFE: Final = 1.0

# Wellbeing. The ranges come from Comfort; these say how fast it gets worse outside them
TEMPERATURE_MARGIN: Final = 10.0
FULL_LIGHT_LUX: Final = 10_000.0
NEED_WEIGHTS: Final[Mapping[Need, float]] = {
    Need.WATER: 1.0,
    Need.WARMTH: 0.9,
    Need.LIGHT: 0.6,
    Need.AIR_MOISTURE: 0.5,
    Need.REST: 0.5,
    Need.CALM: 0.4,
}

# Sensors: a DHT11 for the air, a capacitive soil probe and a BH1745 for light. Noise is one standard deviation
TEMPERATURE_NOISE: Final = 0.15
HUMIDITY_NOISE: Final = 0.8
SOIL_NOISE: Final = 3.0  # raw counts, after the firmware's average of five
LIGHT_NOISE: Final = 0.015  # share of the value
SOIL_DRIFT: Final = 1.5  # percent, over weeks
SOIL_DRY_COUNTS: Final = 3250  # these three as in the firmware
SOIL_WET_COUNTS: Final = 2740
SOIL_VALID_COUNTS: Final = (SOIL_WET_COUNTS - 100, 3600)
LUX_PER_COUNT: Final = 40_000 / 65_535 * 5  # at gain 1
MOST_COUNTS: Final = 65_535
GAINS: Final = (1, 2, 16)

type Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
type PlanTime = Annotated[str, StringConstraints(pattern=r"^day [1-9]\d{0,3} ([01]\d|2[0-3]):[0-5]\d$")]
type ClockTime = Annotated[str, StringConstraints(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
type Temperature = Annotated[float, Field(ge=-40, le=60)]
type Percent = Annotated[float, Field(ge=0, le=100)]
type Amount = Annotated[float, Field(gt=0, le=5000)]
type Device = Literal["air", "soil", "light", "touch"]
type Side = Literal["north", "east", "south", "west"]
type FaultKind = Literal["failed", "missing", "stuck", "out_of_range"]


# ---------- scenario file ----------


class Place(Shape):
    """Where on Earth the window is, in degrees."""

    latitude: Annotated[float, Field(ge=-66, le=66)] = 52.4
    longitude: Annotated[float, Field(ge=-180, le=180)] = 4.9


class Outdoor(Shape):
    """The usual weather. The seed adds the variation from day to day."""

    year_mean: Temperature = 10.5
    year_swing: Annotated[float, Field(ge=0, le=30)] = 7.5  # warmest and coldest time of year differ twice this
    day_swing: Annotated[float, Field(ge=0, le=20)] = 4.0  # afternoon and night differ twice this
    humidity: Percent = 78.0
    clouds: Unit = 0.5


class Lamp(Shape):
    """A lamp near the plant and the hours it is normally on."""

    on: ClockTime
    off: ClockTime
    lux: Annotated[float, Field(gt=0, le=50_000)] = 300.0
    kelvin: Annotated[float, Field(ge=1800, le=8000)] = 2700.0


class Room(Shape):
    """What the thermostat is set to, the lamp if there is one, and the side that the window faces.

    Without `window` light depends on the height of the sun alone.
    """

    heating_day: Temperature = 20.5
    heating_night: Temperature = 17.0
    lamp: Lamp | None = None
    window: Side | None = None

    @model_serializer(mode="wrap")
    def _without_no_window(self, write: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave out a window that is not given, so that the digests of older scenarios stay as they were."""
        told = write(self)
        return told if self.window else {name: value for name, value in told.items() if name != "window"}


class PlantState(Shape):
    """The true state of the pot and the air around it. `light_share` is the part of outdoor light that gets there."""

    soil_moisture: Percent = 45.0
    temperature: Temperature = 20.0
    humidity: Percent = 50.0
    light_share: Unit = 0.05


class SharedDay(PlantState):
    """From this time the state is set to these values, so that different pasts end in the same present."""

    start: PlanTime = Field(alias="from")


class Planned(Shape):
    """Something done at a time, once or every so many days."""

    at: PlanTime
    every_days: Annotated[int, Field(ge=1)] | None = None
    until: PlanTime | None = None

    @model_validator(mode="after")
    def _until_repeats(self) -> Self:
        if self.until and not self.every_days:
            msg = "'until' needs 'every_days'"
            raise ValueError(msg)
        return self


class Pour(Planned):
    """Watering or misting."""

    ml: Amount


class Move(Planned):
    """The plant is put somewhere else."""

    light_share: Unit


class Touch(Planned):
    """Somebody or something touches the plant."""

    times: Annotated[int, Field(ge=1, le=100)] = 1


class ChatLine(Planned):
    """Something a person says to the plant."""

    text: Text


class Caretaker(Shape):
    """What the caretaker will do, whatever the plant says."""

    water: tuple[Pour, ...] = ()
    mist: tuple[Pour, ...] = ()
    move: tuple[Move, ...] = ()


class Span(Shape):
    """Something that lasts from one time to another."""

    start: PlanTime = Field(alias="from")
    end: PlanTime = Field(alias="to")


class Draft(Span):
    """A window or door stands open."""

    kind: Literal["draft"]
    strength: Annotated[float, Field(gt=0, le=1)] = 0.5


class Weather(Span):
    """The weather differs from the usual: degrees warmer (below 0: colder), or a fixed cloud cover."""

    kind: Literal["weather"]
    warmer: Annotated[float, Field(ge=-30, le=30)] = 0.0
    clouds: Unit | None = None


class HeatingFailure(Span):
    """The heating gives no heat."""

    kind: Literal["heating_failure"]


class LampLeftOn(Span):
    """The lamp is on outside its normal hours."""

    kind: Literal["lamp_left_on"]


class ConnectionLost(Span):
    """The board cannot send. It keeps nothing, so readings and taps of this time are gone."""

    kind: Literal["connection_lost"]


class SensorFault(Span):
    """A part of the board stops telling the truth, in the way the firmware shows it. It never says so itself.

    | Part | failed or missing (unplugged) | stuck | out_of_range |
    |---|---|---|---|
    | air | temperature and humidity null, and a comment | last values | impossible values |
    | soil | null | last value | null: the firmware rejects them |
    | light | 0 lux and no colour, exactly like darkness | last values | as bright as it can count |
    | touch | taps go unnoticed | the same | the same |
    """

    kind: Literal["sensor_fault"]
    sensor: Device
    fault: FaultKind


type Happening = Annotated[
    Draft | Weather | HeatingFailure | LampLeftOn | ConnectionLost | SensorFault,
    Field(discriminator="kind"),
]


class _PlainLoader(yaml.BaseLoader):
    """Reads YAML without guessing types, so 10:30 stays a time, and refuses a key that is given twice."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:  # noqa: FBT002 signature of PyYAML
        keys = [str(self.construct_object(key, deep=True)) for key, _ in node.value]
        if doubles := {key for key in keys if keys.count(key) > 1}:
            msg = f"given twice: {', '.join(sorted(doubles))}"
            raise yaml.constructor.ConstructorError(None, None, msg, node.start_mark)
        return super().construct_mapping(node, deep=deep)


class Scenario(Shape):
    """A plan for the surroundings of one plant. It names causes, never what the plant will notice."""

    name: Text
    purpose: Text
    start: NaiveDatetime  # local time in `timezone`
    days: Annotated[int, Field(ge=1, le=1000)]
    timezone: str = "Europe/Amsterdam"
    step_minutes: Annotated[float, Field(ge=1 / 6, le=60)] = 10.0  # the real board sends every 10 seconds
    plant_id: int = 1
    place: Place = Place()
    outdoor: Outdoor = Outdoor()
    room: Room = Room()
    plant: PlantState = PlantState()
    caretaker: Caretaker = Caretaker()
    touches: tuple[Touch, ...] = ()
    happenings: tuple[Happening, ...] = ()
    chat: tuple[ChatLine, ...] = ()
    test_day: SharedDay | None = None
    character: Literal["grows", "held"] = "grows"  # held: as born in every arm, so that only memory can carry the past

    @classmethod
    def load(cls, path: Path | str) -> Self:
        """Read a YAML scenario. Raises ValueError when anything in it is unknown, impossible or contradictory."""
        path = Path(path)
        try:
            raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_PlainLoader)  # noqa: S506 makes only text, lists and dicts
            return cls.model_validate(raw)
        except (yaml.YAMLError, ValidationError) as e:
            msg = f"{path}: {e}"
            raise ValueError(msg) from e

    @property
    def zone(self) -> ZoneInfo:
        """The local time zone."""
        return ZoneInfo(self.timezone)

    @property
    def starts_at(self) -> datetime:
        """First moment of the run."""
        return self.start.replace(tzinfo=self.zone)

    @property
    def ends_at(self) -> datetime:
        """End of the run; the last step comes just before it."""
        return (self.start + timedelta(days=self.days)).replace(tzinfo=self.zone)

    @property
    def test_day_starts_at(self) -> datetime | None:
        """First step of the test day, or None when the scenario has none."""
        return self.at(self.test_day.start) if self.test_day else None

    @property
    def step_seconds(self) -> int:
        """Time between messages."""
        return round(self.step_minutes * 60)

    def at(self, time: str) -> datetime:
        """Turn a plan time such as 'day 4 09:30' into a real one. Day 1 is the date of the start."""
        _, day, clock = time.split(" ")
        hour, minute = map(int, clock.split(":"))
        date = self.start.date() + timedelta(days=int(day) - 1)
        return datetime(date.year, date.month, date.day, hour, minute, tzinfo=self.zone)

    def times(self, planned: Planned) -> list[float]:
        """Return every time, in seconds since 1970, at which something planned happens."""
        if planned.every_days is None:
            return [self.at(planned.at).timestamp()]
        last = (self.at(planned.until) if planned.until else self.ends_at).timestamp()
        _, first_day, clock = planned.at.split(" ")
        days = range(int(first_day), self.days + 2, planned.every_days)
        return [time for day in days if (time := self.at(f"day {day} {clock}").timestamp()) < last]

    @model_validator(mode="after")
    def _refuse_impossible_plans(self) -> Self:
        try:
            first, last = self.starts_at.timestamp(), self.ends_at.timestamp()
        except (KeyError, ValueError, OSError) as e:
            msg = f"unknown timezone {self.timezone!r}"
            raise ValueError(msg) from e
        care = self.caretaker
        planned = [*care.water, *care.mist, *care.move, *self.touches, *self.chat]
        points = [text for item in planned for text in (item.at, item.until) if text]
        points += [text for span in self.happenings for text in (span.start, span.end)]
        points += [self.test_day.start] if self.test_day else []
        problems = [f"'{text}' is outside the run" for text in points if not first <= self.at(text).timestamp() <= last]
        problems += [
            f"{span.kind} ends before it starts, at '{span.end}'"
            for span in self.happenings
            if self.at(span.start).timestamp() >= self.at(span.end).timestamp()
        ]
        problems += [
            f"'{item.at}' never happens, because its 'until' is not later"
            for item in planned
            if item.until and self.at(item.until).timestamp() <= self.at(item.at).timestamp()
        ]
        last_step = first + (math.ceil((last - first) / self.step_seconds) - 1) * self.step_seconds
        problems += [f"'{item.at}' comes after the last step" for item in planned if max(self.times(item), default=first) > last_step]
        if self.room.lamp is None and any(isinstance(span, LampLeftOn) for span in self.happenings):
            problems.append("lamp_left_on needs a lamp in the room")
        problems += self._overlapping_faults()
        if self.test_day and (self.at(self.test_day.start).timestamp() - first) % self.step_seconds:
            problems.append("the test day has to begin at a step")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def _overlapping_faults(self) -> list[str]:
        faults = sorted((span for span in self.happenings if isinstance(span, SensorFault)), key=lambda span: self.at(span.start))
        return [
            f"two faults of {later.sensor} at once, at '{later.start}'"
            for index, later in enumerate(faults)
            for earlier in faults[:index]
            if earlier.sensor == later.sensor and self.at(later.start) < self.at(earlier.end)
        ]


# ---------- what a run gives ----------


@dataclass(frozen=True)
class Said:
    """A person's words to the plant."""

    time: datetime
    text: str


@dataclass(frozen=True)
class Truth:
    """What is really the case, which the plant never sees.

    Attributes:
        soil_moisture: On the scale of the soil probe; above 100 water stands on the soil
        temperature: Air at the plant, C
        humidity: Relative, percent
        light_lux: Daylight and lamp together
        color_temperature: Physical colour temperature in kelvin; None in the dark
        shocks: Touches since the previous step, noticed by the board or not
        wellbeing: How well each need is met, 0 to 1; None when it does not apply at this hour
        overall: All needs together, 0 to 1; the worst one weighs most
    """

    soil_moisture: float
    temperature: float
    humidity: float
    light_lux: float
    color_temperature: float | None
    shocks: int
    wellbeing: dict[Need, float | None]
    overall: float


@dataclass(frozen=True)
class Step:
    """One tick of the server's clock.

    The board measures once per step and its message arrives at once: `time` is both the time of measuring and
    the time of arrival. The message itself holds no time, as with the real board.

    Attributes:
        time: Time of measuring and arrival, in the time zone of the scenario
        message: What arrives on topic `sensors`, or None while the connection is lost; it does not come later
        truth: The true state now, also while the connection is lost
        shocks: Messages that arrived on topic `shock` since the previous step
        chat: What was said since the previous step
    """

    time: datetime
    message: dict[str, Any] | None
    truth: Truth
    shocks: int = 0
    chat: tuple[Said, ...] = ()


# ---------- physics ----------


def saturation(temperature: float) -> float:
    """Return the most water vapour that air can hold, in kPa (Magnus formula)."""
    return 0.6112 * math.exp(17.62 * temperature / (243.12 + temperature))


def sun_height(time: float, place: Place) -> float:
    """Return the sine of the height of the sun: 1 overhead, 0 on the horizon, below 0 at night."""
    days = time / DAY
    declination = math.radians(-23.44) * math.cos(math.tau * (days + 10) / 365.2425)
    hour_angle = math.tau * (days % 1 - 0.5) + math.radians(place.longitude)
    latitude = math.radians(place.latitude)
    return math.sin(latitude) * math.sin(declination) + math.cos(latitude) * math.cos(declination) * math.cos(hour_angle)


def daylight(height: float, clouds: float) -> tuple[float, float]:
    """Return outdoor light in lux and its colour temperature in kelvin."""
    lux = HORIZON_LUX + FULL_SUN_LUX * height**1.2 if height > 0 else HORIZON_LUX * math.exp(46 * height)
    clear = 3500 + 2200 * min(1.0, max(0.0, height) / 0.35)  # a low sun is warm
    return lux * (1 - CLOUD_SHADE * clouds**2), clear + (6600 - clear) * clouds


def sun_in_front(time: float, place: Place, side: Side) -> float:
    """Return how squarely the sun stands in front of a window: 1 straight in, 0 beside or behind it, or at night."""
    if sun_height(time, place) <= 0:
        return 0.0
    days = time / DAY
    declination = math.radians(-23.44) * math.cos(math.tau * (days + 10) / 365.2425)
    hour_angle = math.tau * (days % 1 - 0.5) + math.radians(place.longitude)
    latitude = math.radians(place.latitude)
    east = -math.cos(declination) * math.sin(hour_angle)
    north = math.cos(latitude) * math.sin(declination) - math.sin(latitude) * math.cos(declination) * math.cos(hour_angle)
    return max(0.0, {"north": north, "east": east, "south": -north, "west": -east}[side])


class Surroundings(NamedTuple):
    """Everything outside the pot and its air at one time."""

    outdoor_temperature: float
    outdoor_vapour: float  # kPa
    sun_lux: float  # outdoors
    sun_kelvin: float
    lamp_lux: float = 0.0
    lamp_kelvin: float = 2700.0
    heating_to: float | None = None  # None when the heating does not work
    draft: float = 0.0


@dataclass
class Hands:
    """What the plant itself does to its room. Any thread may set these; they act from the next step on.

    Attributes:
        lamp_lux: Light of its own lamp, on top of that of the scenario
        sun_share: How much sun the blind lets through
        pour: Water still to be poured, in ml
    """

    lamp_lux: float = 0.0
    sun_share: float = 1.0
    pour: deque[float] = field(default_factory=deque)


@dataclass
class Pot:
    """The true state of the pot and the air around it. The last two fields only keep the books."""

    soil: float
    temperature: float
    vapour: float  # kPa
    light_share: float
    soaking: float = 0.0  # poured, not in the soil yet, in percent of soil moisture
    disturbance: float = 0.0  # touches that are still felt
    evaporated: float = 0.0
    drained: float = 0.0

    @classmethod
    def of(cls, state: PlantState) -> Self:
        """Start in a given state."""
        vapour = saturation(state.temperature) * state.humidity / 100
        return cls(soil=state.soil_moisture, temperature=state.temperature, vapour=vapour, light_share=state.light_share)

    @property
    def humidity(self) -> float:
        """Relative humidity in percent."""
        return min(100.0, 100 * self.vapour / saturation(self.temperature))

    def light(self, around: Surroundings) -> tuple[float, float | None]:
        """Return the light on the plant in lux, and its colour temperature or None in the dark."""
        sun = around.sun_lux * self.light_share
        total = sun + around.lamp_lux
        if total < 0.1:
            return 0.0, None
        # Colours of light mix by the inverse of their temperature
        return total, total / (sun / around.sun_kelvin + around.lamp_lux / around.lamp_kelvin)

    def water(self, ml: float) -> None:
        """Pour water on the soil. It sinks in over the next hour."""
        self.soaking += ml / ML_PER_PERCENT

    def mist(self, ml: float) -> None:
        """Spray water into the air near the leaves."""
        self.vapour = min(self.vapour + ml * VAPOUR_PER_ML, saturation(self.temperature))

    def touch(self, times: int) -> None:
        """Shake the plant."""
        self.disturbance += times

    def advance(self, hours: float, around: Surroundings) -> None:
        """Let a short time pass; 5 minutes or less keeps it accurate."""
        self._advance_soil(hours, self.light(around)[0])
        self._advance_air(hours, around)
        self.disturbance *= 0.5 ** (hours / CALM_HALF_LIFE)

    def _advance_soil(self, hours: float, lux: float) -> None:
        sinking = self.soaking * (1 - 0.5 ** (hours / SOAK_HALF_LIFE))
        self.soaking -= sinking
        self.soil += sinking
        dripping = max(0.0, self.soil - FIELD_CAPACITY) * (1 - 0.5 ** (hours / DRAIN_HALF_LIFE))
        dripping = max(dripping, self.soil - BRIM)
        self.soil -= dripping
        self.drained += dripping
        shortage = max(0.0, saturation(self.temperature) - self.vapour)
        rate = DRYING * shortage * (1 + DRYING_BY_LIGHT * lux / (lux + BRIGHT_LUX))
        drying = self.soil * (1 - math.exp(-rate * hours / (self.soil + DRY_SLOWS)))  # so it never passes zero
        self.soil -= drying
        self.evaporated += drying
        self.vapour += drying * ML_PER_PERCENT * VAPOUR_PER_ML

    def _advance_air(self, hours: float, around: Surroundings) -> None:
        draft = around.draft / DRAFT_HOURS
        warming = LIVING_HEAT + SUN_HEAT * around.sun_lux / FULL_SUN_LUX
        if around.heating_to is not None:
            warming += min(HEATER_LIMIT, max(0.0, HEATER_GAIN * (around.heating_to - self.temperature)))
        warming += (around.outdoor_temperature - self.temperature) * (1 / WALLS_HOURS + draft)
        self.temperature += warming * hours
        self.vapour += hours * (LIVING_VAPOUR + (around.outdoor_vapour - self.vapour) * (1 / AIR_HOURS + draft))
        self.vapour = min(self.vapour, saturation(self.temperature))  # the rest settles on the window


# ---------- wellbeing ----------


def _within(hour: int, hours: tuple[int, int]) -> bool:
    first, last = hours
    return first <= hour < last if first <= last else hour >= first or hour < last


def _in_range(value: float, bounds: tuple[float, float], margins: tuple[float, float]) -> float:
    low, high = bounds
    if low <= value <= high:
        return 1.0
    distance = (low - value) / max(margins[0], 1e-9) if value < low else (value - high) / max(margins[1], 1e-9)
    return max(0.0, 1 - distance)


def wellbeing(pot: Pot, lux: float, hour: int, comfort: Comfort) -> dict[Need, float | None]:
    """Return how well each need is truly met, 0 to 1, or None when it does not apply at this hour."""

    def percent(value: float, bounds: tuple[float, float]) -> float:
        return _in_range(value, bounds, (bounds[0], 100 - bounds[1]))  # 0 only when bone dry or saturated

    # Light is perceived in ratios, so distances are logarithmic
    light = rest = None
    if _within(hour, comfort.day_hours):
        light = min(1.0, math.log1p(lux) / math.log1p(comfort.day_light_lux))
    if _within(hour, comfort.night_hours):
        limit = comfort.night_light_lux
        excess = math.log(max(lux, limit) / limit) / math.log(max(FULL_LIGHT_LUX / limit, 1.01))
        rest = max(0.0, 1 - excess)
    return {
        Need.WATER: percent(pot.soil, comfort.soil_moisture),
        Need.WARMTH: _in_range(pot.temperature, comfort.temperature, (TEMPERATURE_MARGIN, TEMPERATURE_MARGIN)),
        Need.AIR_MOISTURE: percent(pot.humidity, comfort.humidity),
        Need.LIGHT: light,
        Need.REST: rest,
        Need.CALM: max(0.0, 1 - CALM_PER_TOUCH * pot.disturbance),
    }


def overall(needs: Mapping[Need, float | None]) -> float:
    """Combine needs so that the worst one leads and the others add to it."""
    return math.prod(1 - NEED_WEIGHTS[need] * (1 - met) for need, met in needs.items() if met is not None)


# ---------- weather and sensors ----------


class Walk:
    """A slow random course around zero. Equal seeds and names give equal courses, on every machine."""

    def __init__(self, seed: int, name: str, *, spread: float, keep: float) -> None:
        # Text seeds go through SHA-512, not through hash(), which differs per process
        self._random = random.Random(f"{seed}/{name}")  # noqa: S311
        self._keep = keep
        self._change = spread * math.sqrt(1 - keep**2)
        self._values = [self._random.gauss(0, spread)]

    def at(self, place: float) -> float:
        """Return the value at a place from 0 on, in a straight line between whole numbers."""
        index = int(place)
        while len(self._values) < index + 2:
            self._values.append(self._keep * self._values[-1] + self._random.gauss(0, self._change))
        return self._values[index] + (self._values[index + 1] - self._values[index]) * (place - index)


class Board:
    """The real sensor board, imitated: what it measures, how it rounds and how its failures look."""

    def __init__(self, plant_id: int, seed: int) -> None:
        self._plant_id = plant_id
        self._noise = random.Random(f"{seed}/noise")  # noqa: S311
        self._drift = Walk(seed, "soil drift", spread=SOIL_DRIFT, keep=0.95)
        self._gain = len(GAINS) - 1
        self._last: dict[Device, dict[str, Any]] = {}

    def forget(self) -> None:
        """Lose what earlier light and values left behind. The noise goes on, because it depends on the seed alone."""
        self._gain = len(GAINS) - 1
        self._last.clear()

    def measure(self, days: float, truth: Truth, faults: Mapping[Device, FaultKind]) -> dict[str, Any]:
        """Return the message for one moment, `days` after the start of the run."""
        # Always the same number of draws, so that equal steps of different scenarios get equal noise
        noise = [self._noise.gauss(0, 1) for _ in range(4)]
        soil = truth.soil_moisture + self._drift.at(days)
        healthy: dict[Device, dict[str, Any]] = {
            "light": self._light(truth.light_lux * (1 + LIGHT_NOISE * noise[0]), truth.color_temperature),
            "soil": self._soil(SOIL_DRY_COUNTS - soil * (SOIL_DRY_COUNTS - SOIL_WET_COUNTS) / 100 + SOIL_NOISE * noise[1]),
            "air": {
                "temperature": round(truth.temperature + TEMPERATURE_NOISE * noise[2], 1),
                "humidity": round(min(100.0, max(0.0, truth.humidity + HUMIDITY_NOISE * noise[3]))),
            },
        }
        message: dict[str, Any] = {}
        for device, values in healthy.items():
            fault = faults.get(device)
            if fault is None:
                self._last[device] = values
            elif fault == "stuck":
                values = self._last.setdefault(device, values)  # noqa: PLW2901
            else:
                values = self._broken(device, fault)  # noqa: PLW2901
            message |= values
        return message | {"plant_id": self._plant_id}

    def _broken(self, device: Device, fault: FaultKind) -> dict[str, Any]:
        if device == "soil":
            return {"soil_moisture": None}
        if device == "light":
            # An unanswered read gives zeros
            return self._light_message(*((MOST_COUNTS,) * 4 if fault == "out_of_range" else (0,) * 4), gain=1)
        if fault == "out_of_range":
            return {"temperature": 125.0, "humidity": 140}
        # One chip measures both, so they fail together
        return {"temperature": None, "humidity": None, "comment": "Failed to read temperature and humidity"}

    @staticmethod
    def _soil(counts: float) -> dict[str, Any]:
        low, high = SOIL_VALID_COUNTS
        if not low <= counts <= high:
            return {"soil_moisture": None}  # also when the soil is far wetter than the calibration
        # The firmware's map() works in whole numbers and cuts off the rest
        percent = int((int(counts) - SOIL_DRY_COUNTS) * 100 / (SOIL_WET_COUNTS - SOIL_DRY_COUNTS))
        return {"soil_moisture": min(100, max(0, percent))}

    def _light(self, lux: float, kelvin: float | None) -> dict[str, Any]:
        def clear_counts() -> int:
            return min(MOST_COUNTS, int(lux * GAINS[self._gain] / LUX_PER_COUNT))

        while clear_counts() > 50_000 and self._gain > 0:
            self._gain -= 1
        while 0 < clear_counts() < 100 and self._gain < len(GAINS) - 1:
            self._gain += 1
        clear = clear_counts()
        # Shares of clear from lamplight (2700 K, 0) to an overcast sky (6500 K, 1), in steps that look equally large
        cool = min(1.2, max(-0.3, (1 / 2700 - 1 / (kelvin or 6500)) / (1 / 2700 - 1 / 6500)))
        shares = (0.62 - 0.2 * cool, 0.46 + 0.04 * cool, 0.2 + 0.23 * cool)
        return self._light_message(*(int(clear * share) for share in shares), clear, gain=GAINS[self._gain])

    @staticmethod
    def _light_message(red: int, green: int, blue: int, clear: int, *, gain: int) -> dict[str, Any]:
        lux = round(clear * LUX_PER_COUNT / gain, 3)
        kelvin, dominant, total = 0.0, "", red + green + blue
        if total > 300:
            if red > 100:
                # The firmware's formula. It gives 2000 to 2350 for any ordinary light, and less for cooler light
                kelvin = round(449 * (green / red + 1.1858) ** -2.718 * (blue / red + 0.044) ** -0.5 + 2000, 3)  # noqa: FURB152
            strongest = max(red, green, blue)
            if strongest >= 0.38 * total:
                dominant = "Red" if red == strongest else "Green" if green == strongest else "Blue"
            else:
                dominant = "Warm White" if kelvin < 3500 else "Natural White" if kelvin < 5500 else "Cool White"
        names = ((20_000, "Direct Sunlight"), (10_000, "Bright Indirect Light"), (2_000, "Medium Indirect Light"), (500, "Low Light"))
        return {
            "light_lux": lux,
            "light_rgb": {"red": red, "green": green, "blue": blue, "clear": clear},
            "color_temperature": kelvin,
            "dominant_color": dominant,
            "light_status": next((name for limit, name in names if lux >= limit), "Very Low Light"),
        }


# ---------- the run ----------


class _Action(NamedTuple):
    time: float
    order: int  # keeps the order of the file for things planned at the same time
    item: Planned
    is_mist: bool


@dataclass
class _Heard:
    """What happened between two steps: all touches, those that arrived as `shock`, and what was said."""

    touches: int
    shocks: int
    chat: list[Said]


class Simulator:
    """Runs a scenario. The same scenario and seed always give the same steps."""

    def __init__(self, scenario: Scenario, seed: int, *, comfort: Comfort | None = None, hands: Hands | None = None) -> None:
        """Prepare a run.

        Args:
            scenario: The plan
            seed: Chooses the weather and the noise, never the plan
            comfort: Ranges for wellbeing; without it those of configs/plant.json. Give the one that the plant uses.
            hands: What the plant itself changes; without it a run depends on scenario and seed alone
        """
        self.scenario = scenario
        self.seed = seed
        self._hands = hands or Hands()
        self.comfort = comfort or Comfort.from_plant_config().model_copy(update={"timezone": scenario.timezone})
        if self.comfort.timezone != scenario.timezone:
            msg = f"the plant lives in {self.comfort.timezone}, the scenario in {scenario.timezone}"
            raise ValueError(msg)
        self._zone = scenario.zone
        self._start = scenario.starts_at.timestamp()
        self._spans = [(scenario.at(span.start).timestamp(), scenario.at(span.end).timestamp(), span) for span in scenario.happenings]
        self._warmth = Walk(seed, "warmth", spread=2.0, keep=0.7)  # changes by the day
        self._clouds = Walk(seed, "clouds", spread=0.25, keep=0.8)  # changes by three hours
        self._damp = Walk(seed, "damp", spread=6.0, keep=0.6)  # changes by the day

    def run(self) -> Iterator[Step]:
        """Yield one step per message, from the start of the scenario up to its end."""
        scenario = self.scenario
        pot, board = Pot.of(scenario.plant), Board(scenario.plant_id, self.seed)
        actions = self._actions()
        test_day = scenario.test_day_starts_at.timestamp() if scenario.test_day_starts_at else None
        length = scenario.step_seconds
        for index in range(math.ceil((scenario.ends_at.timestamp() - self._start) / length)):
            time = self._start + index * length
            heard = self._pass_time(pot, time - length if index else time, time, actions)
            if time == test_day and scenario.test_day:
                pot = Pot.of(scenario.test_day)
                board.forget()
            truth = self._truth(pot, time, heard.touches)
            message = board.measure((time - self._start) / DAY, truth, self._faults(time))
            yield Step(
                time=datetime.fromtimestamp(time, self._zone),
                message=None if self._is_active(ConnectionLost, time) else message,
                truth=truth,
                shocks=heard.shocks,
                chat=tuple(heard.chat),
            )

    def _actions(self) -> list[_Action]:
        """Return everything planned, the last first, so that the next one can be popped."""
        care = self.scenario.caretaker
        others = [*care.water, *care.move, *self.scenario.touches, *self.scenario.chat]
        planned = [(item, False) for item in others] + [(item, True) for item in care.mist]
        actions = [
            _Action(time, order, item, is_mist) for order, (item, is_mist) in enumerate(planned) for time in self.scenario.times(item)
        ]
        return sorted(actions, key=lambda action: (action.time, action.order), reverse=True)

    def _pass_time(self, pot: Pot, since: float, until: float, actions: list[_Action]) -> _Heard:
        """Bring the pot from one time to another and carry out what is planned on the way."""
        heard = _Heard(touches=0, shocks=0, chat=[])
        while self._hands.pour:
            pot.water(self._hands.pour.popleft())
        while actions and actions[-1].time <= until:
            action = actions.pop()
            self._flow(pot, since, action.time)
            since = action.time
            touches = 0
            match action.item:
                case Pour(ml=ml):
                    (pot.mist if action.is_mist else pot.water)(ml)
                case Move(light_share=light_share):
                    pot.light_share = light_share
                    touches = MOVE_TOUCHES
                case Touch(times=times):
                    touches = times
                case ChatLine(text=text):
                    heard.chat.append(Said(datetime.fromtimestamp(since, self._zone), text))
            pot.touch(touches)
            heard.touches += touches
            if "touch" not in self._faults(since) and not self._is_active(ConnectionLost, since):
                heard.shocks += touches
        self._flow(pot, since, until)
        return heard

    def _flow(self, pot: Pot, since: float, until: float) -> None:
        """Let time pass in short ticks, with the surroundings of the middle of each."""
        ticks = math.ceil((until - since) / LONGEST_TICK)
        for tick in range(ticks):
            length = (until - since) / ticks
            pot.advance(length / HOUR, self._surroundings(since + (tick + 0.5) * length))

    def _active(self, time: float) -> list[Span]:
        return [span for start, end, span in self._spans if start <= time < end]

    def _is_active(self, kind: type[Span], time: float) -> bool:
        return any(isinstance(span, kind) for span in self._active(time))

    def _faults(self, time: float) -> dict[Device, FaultKind]:
        return {span.sensor: span.fault for span in self._active(time) if isinstance(span, SensorFault)}

    def _surroundings(self, time: float) -> Surroundings:
        scenario, active = self.scenario, self._active(time)
        outdoor, room, lamp = scenario.outdoor, scenario.room, scenario.room.lamp
        days = (time - self._start) / DAY
        shifts = [span for span in active if isinstance(span, Weather)]
        fixed_clouds = [span.clouds for span in shifts if span.clouds is not None]
        clouds = fixed_clouds[-1] if fixed_clouds else min(1.0, max(0.0, outdoor.clouds + self._clouds.at(days * 8)))
        lux, kelvin = daylight(sun_height(time, scenario.place), clouds)
        if room.window:
            lux *= WINDOW_SKY + WINDOW_SUN * (1 - clouds) * sun_in_front(time, scenario.place, room.window)

        # Coldest around 20 January, or half a year later in the south; warmest three hours after noon
        year = math.cos(math.tau * (time / DAY - 20) / 365.2425) * math.copysign(1, scenario.place.latitude)
        solar_day = time / DAY + scenario.place.longitude / 360
        usual = outdoor.year_mean - outdoor.year_swing * year + self._warmth.at(days)
        warmth = usual + outdoor.day_swing * math.cos(math.tau * (solar_day - 15 / 24)) + sum(span.warmer for span in shifts)
        damp = min(100.0, max(20.0, outdoor.humidity + self._damp.at(days)))

        local = datetime.fromtimestamp(time, self._zone)
        kinds = {type(span) for span in active}
        heating = room.heating_day if _within(local.hour, HEATING_DAY) else room.heating_night
        is_lit = lamp is not None and (LampLeftOn in kinds or self._is_lamp_time(lamp, local))
        return Surroundings(
            outdoor_temperature=warmth,
            outdoor_vapour=min(saturation(usual) * damp / 100, saturation(warmth)),  # so warm hours and warm spells are dry
            sun_lux=lux * self._hands.sun_share,
            sun_kelvin=kelvin,
            lamp_lux=(lamp.lux if lamp and is_lit else 0.0) + self._hands.lamp_lux,
            lamp_kelvin=lamp.kelvin if lamp else 2700.0,
            heating_to=None if HeatingFailure in kinds else heating,
            draft=max((span.strength for span in active if isinstance(span, Draft)), default=0.0),
        )

    @staticmethod
    def _is_lamp_time(lamp: Lamp, local: datetime) -> bool:
        clock = f"{local:%H:%M}"
        return lamp.on <= clock < lamp.off if lamp.on <= lamp.off else clock >= lamp.on or clock < lamp.off

    def _truth(self, pot: Pot, time: float, shocks: int) -> Truth:
        lux, kelvin = pot.light(self._surroundings(time))
        needs = wellbeing(pot, lux, datetime.fromtimestamp(time, self._zone).hour, self.comfort)
        # Rounded, because the last digits of exp and cos may differ between machines
        return Truth(
            soil_moisture=round(pot.soil, 6),
            temperature=round(pot.temperature, 6),
            humidity=round(pot.humidity, 6),
            light_lux=round(lux, 4),
            color_temperature=None if kelvin is None else round(kelvin, 3),
            shocks=shocks,
            wellbeing={need: None if met is None else round(met, 6) for need, met in needs.items()},
            overall=round(overall(needs), 6),
        )
