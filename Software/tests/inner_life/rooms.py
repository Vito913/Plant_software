"""Rooms of which the truth is known: the lab's simulator, with a window that faces some way and people who are not exact."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, timedelta
import math
import random
from typing import Any

from src.inner_life.room import with_day_that_ended
from src.inner_life.senses import read_message, with_shocks
from src.inner_life.types import OwnTurn, Reading, RoomPicture
from src.lab.simulator import HORIZON_LUX, Hands, Lamp, Scenario, Simulator, Surroundings, daylight, sun_height

PLAIN: dict[str, Any] = {
    "name": "room", "purpose": "a room of which the truth is known", "start": "2026-03-02 00:00", "days": 21, "step_minutes": 2,
    "room": {"heating_day": 19, "heating_night": 19},
    # Moist enough to need no water, because a watering is something to notice
    "plant": {"soil_moisture": 60, "temperature": 19, "humidity": 50, "light_share": 0.05},
}


def scenario(**changes: Any) -> Scenario:
    """A room in which nothing happens, changed by key."""
    return Scenario.model_validate({**PLAIN, **changes})


class House(Simulator):
    """The simulator with a window in one wall, and a lamp that is switched by hand. `faces` is in degrees: 90 is east."""

    def __init__(self, plan: Scenario, seed: int, *, faces: Callable[[datetime], float | None] | None = None,
                 late_by: float = 0.0, hands: Hands | None = None) -> None:
        super().__init__(plan, seed, hands=hands)
        self._faces = faces or (lambda _: None)
        self._late_by = late_by  # spread of the lamp's times in minutes
        self._name = f"{seed}/lamp"

    def _surroundings(self, time: float) -> Surroundings:
        around = super()._surroundings(time)
        faces = self._faces(datetime.fromtimestamp(time, self._zone))
        height = sun_height(time, self.scenario.place)
        if faces is None or height <= 0:
            return around
        return around._replace(sun_lux=_through_window(around.sun_lux, height, faces - _azimuth(time, height, self.scenario.place)))

    def _is_lamp_time(self, lamp: Lamp, local: datetime) -> bool:  # type: ignore[override]
        if not self._late_by:
            return super()._is_lamp_time(lamp, local)
        by = random.Random(f"{self._name}/{local:%j}").gauss(0, self._late_by)  # noqa: S311
        return super()._is_lamp_time(lamp, local - timedelta(minutes=max(-90.0, min(90.0, by))))


def _azimuth(time: float, height: float, place: Any) -> float:
    """Return where the sun stands, in degrees from the north over the east."""
    days = time / 86_400
    declination = math.radians(-23.44) * math.cos(math.tau * (days + 10) / 365.2425)
    latitude, up = math.radians(place.latitude), math.asin(height)
    cosine = (math.sin(declination) - math.sin(up) * math.sin(latitude)) / (math.cos(up) * math.cos(latitude))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    is_morning = (days % 1 + place.longitude / 360) % 1 < 0.5
    return angle if is_morning else 360 - angle


def _through_window(lux: float, height: float, turned: float) -> float:
    """Split the light of the sky into that of the sun itself, which needs a window on its side, and the rest."""
    open_sky = daylight(height, 0.0)[0]
    clouds = math.sqrt(max(0.0, (1 - lux / open_sky) / 0.75))
    beam = min(100_000.0, 0.85 * (lux - min(lux, HORIZON_LUX)) / max(height, 0.05)) * (1 - clouds)
    falls_in = max(0.0, math.cos(math.radians(turned))) * math.cos(math.asin(height))
    return 0.5 * lux * (0.15 + 0.85 * clouds) + beam * falls_in


class Past:
    """A stored life of readings that are made while they are asked for, so that months fit in little memory."""

    def __init__(self, readings: Iterable[Reading], turns: Iterable[OwnTurn] = ()) -> None:
        self._coming: Iterator[Reading] = iter(readings)
        self._held: list[Reading] = []
        self._turns = list(turns)
        self.most_asked = timedelta(0)

    def between(self, start: datetime, end: datetime) -> list[Reading]:
        self.most_asked = max(self.most_asked, end - start)
        self.make_until(end)
        times = [one.time for one in self._held]
        found = self._held[bisect_left(times, start) : bisect_right(times, end)]
        self._held = self._held[bisect_left(times, start) :]
        return found

    def make_until(self, end: datetime) -> None:
        """Make the readings up to a time."""
        while not self._held or self._held[-1].time <= end:
            if (new := next(self._coming, None)) is None:
                return
            self._held.append(new)

    def turns(self, limit: int) -> list[OwnTurn]:
        return self._turns[-limit:]


def readings_of(house: Simulator) -> Iterator[Reading]:
    """What the board of a house sends, as the plant reads it."""
    for step in house.run():
        if step.message is not None:
            yield with_shocks(read_message(step.message, received_at=step.time), step.shocks)


def lived(house: Simulator, turns: Iterable[OwnTurn] = (), room: RoomPicture | None = None) -> list[RoomPicture]:
    """Return the picture after each day in a house."""
    plan = house.scenario
    past, pictures = Past(readings_of(house), turns), []
    room = room or RoomPicture(until=plan.start.date())
    for number in range(1, plan.days):
        now = (plan.start + timedelta(days=number, hours=5)).replace(tzinfo=plan.zone)
        room = with_day_that_ended(room, now, past, plan.zone)
        pictures.append(room)
    return pictures


def held(room: RoomPicture) -> dict[str, str]:
    """Return the guesses by topic."""
    return {one.topic: one.value or one.text for one in room.guesses}


def date_of(plan: Scenario, number: int) -> date:
    """Return the date of a day of the plan; the first is 1."""
    return plan.start.date() + timedelta(days=number - 1)
