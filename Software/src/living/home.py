"""The home mode: a simulated pot, room and caretaker in which the real life goes on, at real speed, until the board is there.

The room lasts as the life does. Its state is kept in a file beside it, and after a pause weather, soil and caretaker go
on as if nobody had looked away; nothing is measured for that time. The caretaker decides by what the soil and the air
are like at each round, never by a plan alone, so water from somebody else only makes them give less. What happens on a
day follows from the seed and the date. The plant is told none of this: it has its sensors.
"""

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
import json
import logging
import os
from pathlib import Path
import random
import threading
from typing import Annotated, Any, Final, Literal, NamedTuple
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, Field, ValidationError

from src.inner_life.config import Comfort
from src.inner_life.types import Need, Reading, Sensor, Shape
from src.lab.simulator import (
    DAY,
    Board,
    ClockTime,
    Hands,
    Lamp,
    Outdoor,
    PlantState,
    Pot,
    Room,
    Scenario,
    Simulator,
    Surroundings,
    Truth,
)
from src.utils.logging_config import get_component_logger

from .recorder import Recorder
from .world import BLIND, SIP_ML, SimulatedRoom, WaterError

WARMEST: Final = 60.0  # degrees in which the simulator can begin; a sensor can tell more
STEP_SECONDS: Final = 60.0  # between two messages; the real board sends every 10 seconds, which fills the disk faster
SAVE_EVERY: Final = timedelta(minutes=5)
PAUSE: Final = timedelta(minutes=30)  # a longer step is a time in which nobody looked; its taps are not felt
CLOCK_BACK: Final = timedelta(hours=1)  # a clock that was set back further than this is believed
LONGEST_PAST: Final = timedelta(days=60)  # what was before that no longer shows

# The room: an east window, a grow lamp on a timer, curtains. What people can turn is in Knobs
LAMP_KELVIN: Final = 4000.0
CURTAIN: Final = ("20:45", "07:00")
CURTAIN_LIGHT: Final = 0.1  # share of the light that comes through

# The caretaker, by the true state. Comfort begins at 10% soil moisture and ends at 60%, for air at 30 and 80%
WATERS_UP_TO: Final = 44.0
MIST_ML: Final = 25.0
WET_ENOUGH: Final = 56.0  # nobody gives water that would bring the soil above this
AIRS: Final = 0.35  # chance on a working day
TOUCHES: Final = 0.3

FORECAST: Final = timedelta(hours=48)
FORECAST_STEP: Final = timedelta(minutes=30)

WELL: Final = 0.9  # a need that is met less than this is told as unmet

GIFT_ML: Final = 100.0
GIFTS_PER_DAY: Final = 2

type Finite = Annotated[float, Field(ge=-1000, le=1000)]


class Knobs(Shape):
    """What people can turn in the simulated room. The defaults are how it is when nobody touches them."""

    lamp_lux: Annotated[float, Field(ge=0, le=2000)] = 700.0  # of the grow lamp; 0 is no lamp
    lamp_on: ClockTime = "08:00"
    lamp_off: ClockTime = "20:00"
    daylight: Annotated[float, Field(ge=0, le=0.2)] = 0.05  # share of the light outside that gets to the plant
    own_lamp_lux: Annotated[float, Field(ge=100, le=4000)] = 4000.0  # of the lamp that the plant switches itself
    own_lamp_night_lux: Annotated[float, Field(ge=0, le=4000)] = 30.0  # the most that lamp gives while the curtains are closed
    heating_day: Annotated[float, Field(ge=5, le=30)] = 20.5
    heating_night: Annotated[float, Field(ge=5, le=30)] = 17.0
    warmer: Annotated[float, Field(ge=-20, le=20)] = 0.0  # degrees outside, on top of the season
    waters_below: Annotated[float, Field(ge=0, le=40)] = 26.0  # soil moisture; at 0 the caretaker never waters
    mists_below: Annotated[float, Field(ge=0, le=70)] = 42.0  # humidity; at 0 the caretaker never mists

    def room(self) -> Room:
        """Return the room as the simulator knows it."""
        lamp = Lamp(on=self.lamp_on, off=self.lamp_off, lux=self.lamp_lux, kelvin=LAMP_KELVIN) if self.lamp_lux else None
        return Room(window="east", lamp=lamp, heating_day=self.heating_day, heating_night=self.heating_night)


class Kept(Shape):
    """The true state of the room, as it is saved. Water that was poured and has not sunk in yet is in `soaking`."""

    version: Literal[1] = 1
    seed: int
    started: AwareDatetime
    time: AwareDatetime
    soil: Annotated[float, Field(ge=0, le=130)]
    soaking: Annotated[float, Field(ge=0, le=500)] = 0.0
    temperature: Annotated[float, Field(ge=-40, le=60)]
    vapour: Annotated[float, Field(ge=0, le=20)]
    disturbance: Annotated[float, Field(ge=0, le=1000)] = 0.0
    lamp_lux: Annotated[float, Field(ge=0, le=50_000)] = 0.0  # of the plant's own lamp
    blind: Literal["open", "half closed", "closed"] = "open"
    sips: tuple[AwareDatetime, ...] = ()
    gifts: tuple[AwareDatetime, ...] = ()
    knobs: Knobs = Knobs()


class Day(NamedTuple):
    """What people do in the room on one day. Times are seconds since 1970."""

    doings: tuple[tuple[float, str], ...]  # "round", "evening" or "touch", in order
    airing: tuple[float, float, float] | None  # from, to, strength


def day_of(seed: int, day: date, zone: ZoneInfo) -> Day:
    """Return what happens on a date: rounds of the caretaker, and on working days now and then fresh air or a touch."""
    chance = random.Random(f"{seed}/{day.isoformat()}")  # noqa: S311
    late, airs, touches, *parts = (chance.random() for _ in range(8))

    def at(hour: float) -> float:
        whole = datetime(day.year, day.month, day.day, tzinfo=zone) + timedelta(hours=hour)  # by the clock on the wall
        return whole.timestamp()

    is_free = day.weekday() >= 5
    morning = (9.75 if is_free else 8.25) + 0.5 * late
    doings = [(at(morning), "round"), (at(18.25 + 0.5 * parts[0]), "round"), (at(20.75), "evening")]
    if not is_free:
        doings.append((at(13 + 0.5 * parts[1]), "round"))
        if touches < TOUCHES:
            doings.append((at(10 + 7 * parts[2]), "touch"))
    begins = at(morning + 0.25)
    airing = None if is_free or airs >= AIRS else (begins, begins + 60 * (10 + 10 * parts[3]), 0.25 + 0.2 * parts[4])
    return Day(tuple(sorted(doings)), airing)


class HomeSimulator(Simulator):
    """The physics of the simulator without an end, with curtains, and with fresh air on the days that have it."""

    def __init__(self, seed: int, started: datetime, *, comfort: Comfort, plant_id: int, hands: Hands, knobs: Knobs) -> None:
        zone = ZoneInfo(comfort.timezone)
        start = started.astimezone(zone).replace(tzinfo=None, microsecond=0)
        plan = Scenario(name="home", purpose="A calm home.", start=start, days=1, timezone=comfort.timezone, plant_id=plant_id)
        super().__init__(plan, seed, comfort=comfort, hands=hands)
        self.board = Board(plant_id, seed)
        self._days: dict[date, Day] = {}
        self.turn(knobs)

    def turn(self, knobs: Knobs) -> None:
        """Change the room from now on. How much daylight gets to the plant belongs to the pot."""
        self.knobs = knobs
        usual = Outdoor()
        outdoor = usual.model_copy(update={"year_mean": usual.year_mean + knobs.warmer})
        self.scenario = self.scenario.model_copy(update={"room": knobs.room(), "outdoor": outdoor})

    def day(self, time: float) -> Day:
        """Return what happens on the day of a time."""
        day = datetime.fromtimestamp(time, self._zone).date()
        if day not in self._days:
            self._days = dict(list(self._days.items())[-2:]) | {day: day_of(self.seed, day, self._zone)}
        return self._days[day]

    def doings(self, since: float, until: float) -> list[tuple[float, str]]:
        """Return what people do after one time, up to and including another."""
        day, last = (datetime.fromtimestamp(time, self._zone).date() for time in (since, until))
        found: list[tuple[float, str]] = []
        while day <= last:
            noon = datetime(day.year, day.month, day.day, 12, tzinfo=self._zone).timestamp()
            found += [one for one in self.day(noon).doings if since < one[0] <= until]
            day += timedelta(days=1)
        return found

    def live(self, pot: Pot, since: float, until: float) -> int:
        """Let time pass, with what people do in it; return how often the pot was touched."""
        taps = 0
        for time, what in self.doings(since, until):
            self._flow(pot, since, time)
            since = time
            taps += self._do(pot, what)
        self._flow(pot, since, until)
        return taps

    def _do(self, pot: Pot, what: str) -> int:
        if what == "touch":
            pot.touch(1)
            return 1
        if what == "evening":
            self._hands.lamp_lux = 0.0  # so that the night is dark
            return 0
        self._hands.sun_share = BLIND["open"]
        soil = pot.soil + pot.soaking
        if soil < self.knobs.waters_below:
            pot.water(10 * (WATERS_UP_TO - soil))  # 10 ml for each percent
        if pot.humidity < self.knobs.mists_below:
            pot.mist(MIST_ML)
        return 0

    def truth(self, pot: Pot, time: float) -> Truth:
        """Return how it really is."""
        return self._truth(pot, time, 0)

    def measured(self, pot: Pot, time: float) -> dict[str, Any]:
        """Return the message that the board sends now."""
        return self.board.measure(max(0.0, time - self._start) / DAY, self.truth(pot, time), {})

    def _surroundings(self, time: float) -> Surroundings:
        around, airing = super()._surroundings(time), self.day(time).airing
        clock = f"{datetime.fromtimestamp(time, self._zone):%H:%M}"
        is_covered = clock >= CURTAIN[0] or clock < CURTAIN[1]
        return around._replace(
            sun_lux=around.sun_lux * (CURTAIN_LIGHT if is_covered else 1.0),
            lamp_lux=around.lamp_lux - (max(0.0, self._hands.lamp_lux - self.knobs.own_lamp_night_lux) if is_covered else 0.0),
            draft=airing[2] if airing and airing[0] <= time < airing[1] else around.draft,
        )


class HomeRoom(SimulatedRoom):
    """The room with the pot, what the plant and people can do in it, and its file. Safe to use from several threads."""

    def __init__(
        self, path: Path, clock: Callable[[], datetime], *, comfort: Comfort, plant_id: int = 1, seed: int | None = None,
        last: Reading | None = None,
    ) -> None:
        """Go on where the room stopped, up to now.

        Args:
            path: The file of its state
            clock: Tells the time
            comfort: Holds the time zone
            plant_id: Number that the board sends
            seed: Of a new room; without one it is drawn
            last: The last reading of this life. A new room begins with what that measured
        """
        super().__init__(Hands(), clock)
        self._path = path
        self._lock = threading.RLock()
        self._logger = get_component_logger(component="living", name="home", level=logging.INFO)
        now = clock().astimezone(UTC)
        kept = self._read() or _new(now, random.SystemRandom().randrange(2**31) if seed is None else seed, last)
        self.seed, self._started = kept.seed, kept.started
        self._time = max(kept.time, now - LONGEST_PAST)
        self._saved = kept.time
        self._gifts = list(kept.gifts)
        self._taps = 0  # that the board did not send yet
        self._pot = Pot(
            soil=kept.soil, soaking=kept.soaking, temperature=kept.temperature, vapour=kept.vapour, disturbance=kept.disturbance,
            light_share=kept.knobs.daylight,
        )
        super().use("blind", kept.blind)
        self.own_lamp_lux = kept.knobs.own_lamp_lux
        self._hands.lamp_lux, self.sips = self.own_lamp_lux if kept.lamp_lux else 0.0, list(kept.sips)
        self._comfort, self._plant_id = comfort, plant_id
        self._physics = self._simulator(kept.knobs, self._hands)
        self.pass_time()
        self.save()

    # ---------- time ----------

    @property
    def soil(self) -> float:
        """The true soil moisture, with the water that still sinks in."""
        return self._pot.soil + self._pot.soaking

    def pass_time(self) -> None:
        """Bring the room to the present, and keep the taps to feel. After a pause those are gone, as with a board that was off."""
        with self._lock:
            now = self._clock().astimezone(UTC)
            if now <= self._time:
                self._time = now if self._time - now > CLOCK_BACK else self._time
                return
            is_pause = now - self._time > PAUSE
            taps = self._physics.live(self._pot, self._time.timestamp(), now.timestamp())
            self.blind = next(state for state, share in BLIND.items() if share == self._hands.sun_share)  # the caretaker opens it
            self._time = now
            self._taps = 0 if is_pause else self._taps + taps
            if now - self._saved >= SAVE_EVERY:
                self.save()

    def take_taps(self) -> int:
        """Return the taps that were not told yet, once."""
        with self._lock:
            taps, self._taps = self._taps, 0
            return taps

    def measure(self) -> dict[str, Any]:
        """Return what the board sends now."""
        with self._lock:
            return self._physics.measured(self._pot, self._time.timestamp())

    # ---------- the knobs ----------

    @property
    def knobs(self) -> Knobs:
        """How they stand now."""
        return self._physics.knobs

    def turn(self, knobs: Knobs) -> None:
        """Change the room from now on, not the time before."""
        with self._lock:
            self.pass_time()
            self._physics.turn(knobs)
            self._pot.light_share, self.own_lamp_lux = knobs.daylight, knobs.own_lamp_lux
            if self._hands.lamp_lux:
                self._hands.lamp_lux = self.own_lamp_lux
            self.save()

    def forecast(self, knobs: Knobs | None = None) -> list[dict[str, Any]]:
        """Return how the coming days go with these knobs, or as they stand, if the plant and people do nothing but the usual.

        It works on a copy, so the room stays as it is. The first point is now.
        """
        with self._lock:
            self.pass_time()
            knobs, time = knobs or self.knobs, self._time
            pot = replace(self._pot, light_share=knobs.daylight)
            hands = Hands(lamp_lux=knobs.own_lamp_lux if self._hands.lamp_lux else 0.0, sun_share=self._hands.sun_share)
        physics, end = self._simulator(knobs, hands), time + FORECAST
        points = [self._point(physics, pot, time)]
        while time < end:
            physics.live(pot, time.timestamp(), (time + FORECAST_STEP).timestamp())
            time += FORECAST_STEP
            points.append(self._point(physics, pot, time))
        return points

    def _simulator(self, knobs: Knobs, hands: Hands) -> HomeSimulator:
        return HomeSimulator(self.seed, self._started, comfort=self._comfort, plant_id=self._plant_id, hands=hands, knobs=knobs)

    @staticmethod
    def _point(physics: HomeSimulator, pot: Pot, time: datetime) -> dict[str, Any]:
        truth = physics.truth(pot, time.timestamp())
        return {
            "time": time,
            "light": round(truth.light_lux, 1),
            "soil_moisture": round(truth.soil_moisture, 1),
            "temperature": round(truth.temperature, 1),
            "humidity": round(truth.humidity, 1),
            "unmet": [need for need, met in truth.wellbeing.items() if met is not None and met < WELL and need != Need.CALM],
        }

    # ---------- what the plant and people do ----------

    def use(self, name: str, state: str) -> tuple[bool, str]:
        """Change the room for the plant. A sip that would make the soil too wet is left out."""
        with self._lock:
            self.pass_time()
            if name == "water" and self._would_be_wet(SIP_ML):
                return False, "The soil is moist enough, so no water came."
            answer = super().use(name, state)
            self._pour()
            self.save()
            return answer

    def give(self) -> None:
        """Pour what a person gives from the page.

        Raises:
            WaterError: The soil is wet, or there was enough today
        """
        with self._lock:
            self.pass_time()
            if self._would_be_wet(GIFT_ML):
                msg = "the soil is wet enough; more water would harm it"
                raise WaterError(msg)
            today = self._local(self._time)
            self._gifts = [time for time in self._gifts if self._local(time) == today]
            if len(self._gifts) >= GIFTS_PER_DAY:
                msg = "it had enough water from people today"
                raise WaterError(msg)
            self._gifts.append(self._time)
            self._hands.pour.append(GIFT_ML)
            self._pour()
            self.save()

    def _would_be_wet(self, ml: float) -> bool:
        return self.soil + ml / 10 > WET_ENOUGH

    def _pour(self) -> None:
        while self._hands.pour:
            self._pot.water(self._hands.pour.popleft())

    def _local(self, time: datetime) -> date:
        return time.astimezone(self._physics.scenario.zone).date()

    # ---------- its file ----------

    def save(self) -> None:
        """Replace the file as a whole, so that a crash leaves the old one or the new one. A full disk is tried again later."""
        with self._lock:
            pot, partial = self._pot, self._path.with_name(f"{self._path.name}.partial")
            kept = Kept(
                seed=self.seed, started=self._started, time=self._time, soil=pot.soil, soaking=pot.soaking, temperature=pot.temperature,
                vapour=pot.vapour, disturbance=pot.disturbance, lamp_lux=self._hands.lamp_lux, blind=self.blind, sips=tuple(self.sips),
                gifts=tuple(self._gifts), knobs=self.knobs,
            )
            try:
                with partial.open("w", encoding="utf-8") as file:
                    file.write(kept.model_dump_json(indent=1))
                    file.flush()
                    os.fsync(file.fileno())
                partial.replace(self._path)
            except OSError as error:
                self._logger.warning("the simulated room is not saved: %s", error)
            self._saved = self._time

    def _read(self) -> Kept | None:
        """Return the saved state. A damaged file is kept aside, and the room begins again."""
        try:
            return Kept.model_validate_json(self._path.read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, ValidationError) as error:
            aside = self._path.with_name(f"{self._path.name}.damaged")
            try:
                self._path.replace(aside)
            except OSError:
                aside = self._path
            self._logger.warning("the simulated room cannot be read, so it begins again; the old file is %s: %s", aside, str(error)[:300])
            return None


def _new(now: datetime, seed: int, last: Reading | None) -> Kept:
    """Begin a room: with what was measured last in this life, or as a pot that was watered a few days ago."""
    known = {} if last is None or now - last.time > LONGEST_PAST or last.time > now else dict(last.values)
    if (warmth := known.get(Sensor.TEMPERATURE)) is not None:
        known[Sensor.TEMPERATURE] = min(warmth, WARMEST)
    state = PlantState.model_validate({
        "soil_moisture": 38, "temperature": 20, "humidity": 48,
        **{str(one): known[one] for one in (Sensor.SOIL_MOISTURE, Sensor.TEMPERATURE, Sensor.HUMIDITY) if one in known},
    })
    pot, began = Pot.of(state), last.time if last and known else now
    return Kept(seed=seed, started=began, time=began, soil=pot.soil, temperature=pot.temperature, vapour=pot.vapour)


class HomeBoard:
    """Sends what the room measures through the recorder, as the board would, for as long as the program runs."""

    def __init__(self, room: HomeRoom, recorder: Recorder) -> None:
        """Join them; nothing is sent yet."""
        self.state = "not started"
        self._room = room
        self._recorder = recorder
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._send, name="home", daemon=True)
        self._logger = get_component_logger(component="living", name="home", level=logging.INFO)

    def start(self) -> None:
        """Begin to send."""
        self.state = "connected"
        self._thread.start()

    def stop(self) -> None:
        """Stop sending, and keep the room as it is now."""
        self._stopping.set()
        if self._thread.ident is not None:
            self._thread.join(5)
        self._room.save()
        self.state = "stopped"

    def send(self) -> None:
        """Let the room come to the present and send one message."""
        self._room.pass_time()
        for _ in range(self._room.take_taps()):
            self._recorder.on_shock()
        self._recorder.on_message(json.dumps(self._room.measure()).encode())

    def _send(self) -> None:
        while not self._stopping.is_set():
            try:
                self.send()
                self.state = "connected"
            except Exception as error:  # the life must not end with one bad step
                self.state = f"the simulated room failed: {type(error).__name__}"
                self._logger.exception("the simulated room failed")
            self._stopping.wait(STEP_SECONDS)
