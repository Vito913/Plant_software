"""The body's side of emotion: how the plant's needs feel before anything is judged.

Everything here is deterministic and keeps no state. The caller passes the earlier readings and the
hours each need has been unmet, and gets the new hours back in the result.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Final, TypedDict

from src.used_types import PadValues

type Conditions = Mapping[str, float | None]

PLANT_CONFIG: Final = Path("configs/plant.json")
CONDITIONS: Final = ("soil_moisture", "temperature", "humidity", "light_level")

# How much a fully unmet need matters, 0 to 1
NEED_WEIGHTS: Final = {"soil_moisture": 1.0, "temperature": 0.9, "light_level": 0.6, "humidity": 0.5}
# Degrees outside the comfortable range at which temperature is fully unmet
TEMPERATURE_MARGIN: Final = 10.0
# Change per hour that is as fast as it can feel; light is in tenfold steps of lux
FAST_CHANGE: Final = {"soil_moisture": 20.0, "temperature": 5.0, "humidity": 20.0, "light_level": 3.0}
# Shorter gaps count as this long, so sensor noise between close readings is not a fast change
SHORTEST_GAP_HOURS: Final = 0.25

# Daylight is needed from 9 to 18 and darkness from 21 to 6; dawn and dusk ask for neither
DAY_HOURS: Final = range(9, 18)
TWILIGHT_HOURS: Final = (*range(6, 9), *range(18, 21))
ENOUGH_LIGHT: Final = 400.0
DARK_ENOUGH: Final = 150.0
FULL_LIGHT: Final = 10_000.0

COMFORT_PAD: Final = PadValues(pleasure=0.2, arousal=-0.1, dominance=0.1)
COMFORT_INTENSITY: Final = 0.1
RELIEF_PLEASURE: Final = 0.8
RELIEF_DOMINANCE: Final = 0.3
DISTRESS_AROUSAL: Final = 0.5
CHANGE_AROUSAL: Final = 0.6
DISTRESS_DOMINANCE: Final = 0.3
WEAR_DOMINANCE: Final = 0.6
# Hours of unmet need after which about two thirds of the wear has set in
WEAR_HOURS: Final = 12.0

UNITS: Final = {"soil_moisture": "%", "temperature": "C", "humidity": "%", "light_level": "lux"}
NAMES: Final = {"soil_moisture": "soil moisture", "temperature": "temperature", "humidity": "air humidity", "light_level": "light"}


class ComfortLimits(TypedDict):
    """The comfortable range of the plant, as in configs/plant.json."""

    min_temp: float
    max_temp: float
    humidity_min: float
    humidity_max: float
    soil_moisture_min: float
    soil_moisture_max: float


@dataclass(frozen=True)
class BodilyFeeling:
    """How the body feels, before any judgement.

    Attributes:
        pad: Direction of the feeling, each value -1 to 1
        intensity: Strength of the feeling, 0 to 1
        discomfort: How unmet the needs are now, 0 to 1
        reason: Neutral description of the readings behind the feeling
        unmet_hours: Hours each unmet need has lasted; pass it to the next call
    """

    pad: PadValues
    intensity: float
    discomfort: float
    reason: str
    unmet_hours: dict[str, float]


def load_comfort_limits(path: Path = PLANT_CONFIG) -> ComfortLimits:
    """Read the comfortable range from the plant configuration."""
    config = json.loads(path.read_text(encoding="utf-8"))
    return ComfortLimits(
        min_temp=config["min_temp"],
        max_temp=config["max_temp"],
        humidity_min=config["humidity_min"],
        humidity_max=config["humidity_max"],
        soil_moisture_min=config["soil_moisture_min"],
        soil_moisture_max=config["soil_moisture_max"],
    )


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    """Keep a value between two bounds."""
    return max(low, min(high, value))


def known_readings(conditions: Conditions | None) -> dict[str, float]:
    """Return the known conditions that hold a usable number."""
    if not conditions:
        return {}
    values = {name: conditions.get(name) for name in CONDITIONS}
    return {name: float(value) for name, value in values.items() if value is not None and math.isfinite(value)}


def _outside(value: float, low: float, high: float, low_margin: float, high_margin: float) -> float:
    """Return the signed distance from a range: -1 far below, 0 inside, 1 far above."""
    if value < low:
        return -clamp((low - value) / max(low_margin, 1e-9), 0.0)
    if value > high:
        return clamp((value - high) / max(high_margin, 1e-9), 0.0)
    return 0.0


def _light_need(lux: float, hour: int) -> float:
    lux = max(lux, 0.0)
    if hour in TWILIGHT_HOURS:
        return 0.0
    # Light is perceived in ratios, so distances are logarithmic
    if hour in DAY_HOURS:
        return -clamp(1 - math.log10(1 + lux) / math.log10(1 + ENOUGH_LIGHT), 0.0)
    return clamp(math.log10(max(lux, DARK_ENOUGH) / DARK_ENOUGH) / math.log10(FULL_LIGHT / DARK_ENOUGH), 0.0)


def _unmet_needs(readings: dict[str, float], limits: ComfortLimits, hour: int) -> dict[str, float]:
    """Return how far each reading is outside its comfortable range, from -1 to 1."""
    needs: dict[str, float] = {}
    for name, value in readings.items():
        if name == "temperature":
            needs[name] = _outside(value, limits["min_temp"], limits["max_temp"], TEMPERATURE_MARGIN, TEMPERATURE_MARGIN)
        elif name == "light_level":
            needs[name] = _light_need(value, hour)
        else:
            low, high = (
                (limits["humidity_min"], limits["humidity_max"])
                if name == "humidity"
                else (limits["soil_moisture_min"], limits["soil_moisture_max"])
            )
            needs[name] = _outside(value, low, high, low, 100 - high)
    return needs


def _discomfort(needs: dict[str, float]) -> float:
    """Combine needs so that the worst one leads and the others add to it."""
    comfort = 1.0
    for name, need in needs.items():
        comfort *= 1 - NEED_WEIGHTS[name] * abs(need)
    return 1 - comfort


def _change_speed(now: dict[str, float], before: dict[str, float], elapsed_hours: float) -> float:
    """Return the speed of the fastest change, 0 to 1."""
    hours = max(elapsed_hours, SHORTEST_GAP_HOURS)
    speeds = [0.0]
    for name in now.keys() & before.keys():
        change = now[name] - before[name]
        if name == "light_level":
            change = math.log10(1 + max(now[name], 0.0)) - math.log10(1 + max(before[name], 0.0))
        speeds.append(abs(change) / hours / FAST_CHANGE[name])
    return min(max(speeds), 1.0)


def _update_unmet_hours(
    needs: dict[str, float],
    earlier_needs: dict[str, float],
    earlier_hours: Mapping[str, float] | None,
    elapsed_hours: float,
) -> dict[str, float]:
    if earlier_hours is None:
        earlier_hours = {name: 0.0 for name, need in earlier_needs.items() if need}
    # A need without a reading is taken to last until a reading says otherwise
    unmet = {name: hours + elapsed_hours for name, hours in earlier_hours.items() if needs.get(name, 1.0)}
    return {**{name: 0.0 for name, need in needs.items() if need}, **unmet}


def _describe(readings: dict[str, float], needs: dict[str, float], before: dict[str, float], unmet_hours: dict[str, float]) -> str:
    parts = []
    for name, value in readings.items():
        need = needs[name]
        if not need:
            parts.append(f"{NAMES[name]} is within the comfortable range")
            continue
        size = "far" if abs(need) >= 0.6 else "clearly" if abs(need) >= 0.25 else "slightly"
        text = f"{NAMES[name]} is {size} {'below' if need < 0 else 'above'} the comfortable range ({value:g} {UNITS[name]})"
        if unmet_hours.get(name, 0.0) >= 1:
            text += f" and has been outside it for {unmet_hours[name]:.0f} hours"
        parts.append(text)
    for name in readings.keys() & before.keys():
        if abs(readings[name] - before[name]) > 0.1 * max(abs(before[name]), 1.0):
            direction = "rose" if readings[name] > before[name] else "fell"
            parts.append(f"{NAMES[name]} {direction} from {before[name]:g} to {readings[name]:g} {UNITS[name]}")
    # Set order is not stable between runs, so the changes are sorted
    return "; ".join([*parts[: len(readings)], *sorted(parts[len(readings) :])])


def feel_body(
    conditions: Conditions,
    previous: Conditions | None = None,
    elapsed_hours: float = 0.0,
    *,
    limits: ComfortLimits,
    hour: int,
    unmet_hours: Mapping[str, float] | None = None,
) -> BodilyFeeling:
    """Turn sensor readings into a bodily feeling.

    Args:
        conditions: Current temperature, humidity, soil_moisture and light_level; any may be missing
        previous: The readings before these
        elapsed_hours: Hours between the two
        limits: The comfortable range
        hour: Hour of the day, 0 to 23, which decides what light is needed
        unmet_hours: Result of the last call; when None it is worked out from the previous readings

    Returns:
        The feeling; intensity 0 when there are no readings
    """
    elapsed_hours = max(elapsed_hours, 0.0)
    readings, before = known_readings(conditions), known_readings(previous)
    needs = _unmet_needs(readings, limits, hour)
    # Judged at the current hour, so nightfall alone is not felt as relief
    earlier_needs = _unmet_needs(before, limits, hour)
    still_unmet = _update_unmet_hours(needs, earlier_needs, unmet_hours, elapsed_hours)

    if not readings:
        return BodilyFeeling(
            pad=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
            intensity=0.0,
            discomfort=0.0,
            reason="no sensor readings",
            unmet_hours=still_unmet,
        )

    discomfort = _discomfort(needs)
    shared = needs.keys() & earlier_needs.keys()
    relief = max(0.0, _discomfort({n: earlier_needs[n] for n in shared}) - _discomfort({n: needs[n] for n in shared}))
    speed = _change_speed(readings, before, elapsed_hours)
    longest = max((hours for name, hours in still_unmet.items() if needs.get(name)), default=0.0)
    wear = (1 - math.exp(-longest / WEAR_HOURS)) * min(1.0, 2 * discomfort)

    comfort = 1 - min(1.0, 4 * discomfort)  # contentment gives way quickly once a need is unmet
    pad = PadValues(
        pleasure=clamp(comfort * COMFORT_PAD["pleasure"] - discomfort + RELIEF_PLEASURE * relief),
        arousal=clamp(comfort * COMFORT_PAD["arousal"] + DISTRESS_AROUSAL * discomfort * (1 - wear / 2) + CHANGE_AROUSAL * speed),
        dominance=clamp(
            comfort * COMFORT_PAD["dominance"] - DISTRESS_DOMINANCE * discomfort - WEAR_DOMINANCE * wear + RELIEF_DOMINANCE * relief,
        ),
    )
    return BodilyFeeling(
        pad=pad,
        intensity=clamp(max(COMFORT_INTENSITY, discomfort, relief, CHANGE_AROUSAL * speed), 0.0),
        discomfort=discomfort,
        reason=_describe(readings, needs, before, still_unmet),
        unmet_hours=still_unmet,
    )
