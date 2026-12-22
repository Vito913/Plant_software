"""Reads a message of the sensor board. What the board could not measure is left out, with a status that says why.

The real board sends no time, message number, shocks or status; see _shared/sensor-message.md. Taps arrive on a topic
of their own, so the service that receives them adds them to the next reading with `with_shocks`.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
import json
import math
from typing import Final

from .types import LightColor, Reading, Sensor, SensorStatus

type Message = Mapping[str, object] | str | bytes

# What the sensors can measure at all. Humidity 0 is a failed DHT11: air in a room is never that dry.
POSSIBLE: Final[dict[Sensor, tuple[float, float]]] = {
    Sensor.TEMPERATURE: (-40.0, 80.0),
    Sensor.HUMIDITY: (1.0, 100.0),
    Sensor.SOIL_MOISTURE: (0.0, 100.0),
    Sensor.LIGHT: (0.0, 200_000.0),
    Sensor.COLOR_TEMPERATURE: (1000.0, 20_000.0),
    Sensor.SHOCKS: (0.0, 100_000.0),
}
COUNT_LIMIT: Final = 65_535.0  # raw colour counts have 16 bits
COLORS: Final = ("red", "green", "blue", "clear")
CLOCK_IS_SET: Final = datetime(2020, 1, 1, tzinfo=UTC)  # earlier times come from a board that does not know the time


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{name} must be a number or null, not {value!r}"
        raise ValueError(msg)  # noqa: TRY004
    try:
        return float(value)
    except OverflowError:
        return math.inf


def _whole(message: Mapping[str, object], name: str) -> int | None:
    value = message.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{name} must be a whole number from 0, not {value!r}"
        raise ValueError(msg)
    return value


def _statuses(message: Mapping[str, object]) -> dict[Sensor, SensorStatus]:
    given = message.get("status")
    if given is None:
        return {}
    if not isinstance(given, Mapping):
        msg = f"status must be an object, not {given!r}"
        raise ValueError(msg)  # noqa: TRY004
    statuses = {}
    for sensor in Sensor:
        if sensor.value not in given:
            continue
        try:
            statuses[sensor] = SensorStatus(given[sensor.value])
        except ValueError as e:
            msg = f"status of {sensor} is unknown: {given[sensor.value]!r}"
            raise ValueError(msg) from e
    return statuses


def _check(sensor: Sensor, raw: object) -> tuple[float | None, SensorStatus]:
    """Return a usable value, or why there is none."""
    if raw is None:
        return None, SensorStatus.MISSING
    value = _number(raw, sensor.value)
    if math.isnan(value):
        return None, SensorStatus.FAILED
    if sensor == Sensor.COLOR_TEMPERATURE and value == 0:
        return None, SensorStatus.MISSING  # the board sends 0 when it is too dark to measure colour
    low, high = POSSIBLE[sensor]
    if not low <= value <= high:
        return None, SensorStatus.OUT_OF_RANGE
    return value, SensorStatus.OK


def _check_color(raw: object) -> tuple[LightColor | None, SensorStatus]:
    if raw is None:
        return None, SensorStatus.MISSING
    if not isinstance(raw, Mapping):
        msg = f"{Sensor.LIGHT_COLOR} must be an object, not {raw!r}"
        raise ValueError(msg)  # noqa: TRY004
    if any(raw.get(name) is None for name in COLORS):
        return None, SensorStatus.MISSING
    counts = {name: _number(raw[name], f"{Sensor.LIGHT_COLOR}.{name}") for name in COLORS}
    if not all(0 <= count <= COUNT_LIMIT for count in counts.values()):
        return None, SensorStatus.OUT_OF_RANGE
    return LightColor(**counts), SensorStatus.OK


def _measured_at(message: Mapping[str, object], received_at: datetime) -> datetime:
    raw = message.get("time")
    if raw is None:
        return received_at
    seconds = _number(raw, "time")
    # Nothing is measured after it arrived; a board that says so, or that lives in 1970, has a wrong clock
    if not CLOCK_IS_SET.timestamp() <= seconds <= received_at.timestamp():
        return received_at
    return datetime.fromtimestamp(seconds, UTC)


def _as_mapping(message: Message) -> Mapping[str, object]:
    if isinstance(message, str | bytes):
        try:
            message = json.loads(message)
        except ValueError as e:
            msg = f"the message is not JSON: {e}"
            raise ValueError(msg) from e
    if not isinstance(message, Mapping):
        msg = f"the message must be a JSON object, not {type(message).__name__}"
        raise ValueError(msg)  # noqa: TRY004 - callers catch one error for every malformed message
    if not any(sensor.value in message for sensor in Sensor):
        msg = "the message holds none of the sensors"
        raise ValueError(msg)
    return message


def read_message(message: Message, *, received_at: datetime) -> Reading:
    """Turn a message into a reading.

    Args:
        message: The JSON text, or the object in it
        received_at: Time of arrival, timezone-aware; also the time of the reading when the board gives none

    Returns:
        The reading. Impossible values are left out, never changed into possible ones

    Raises:
        ValueError: When the message is malformed; the text says what is wrong
    """
    if received_at.tzinfo is None:
        msg = "received_at needs a timezone"
        raise ValueError(msg)
    message = _as_mapping(message)
    reported = _statuses(message)

    values: dict[Sensor, float] = {}
    status: dict[Sensor, SensorStatus] = {}
    for sensor in POSSIBLE:
        value, found = _check(sensor, message.get(sensor.value))
        said = reported.get(sensor, SensorStatus.OK)
        status[sensor] = found if said == SensorStatus.OK else said
        if value is not None and status[sensor] == SensorStatus.OK:
            values[sensor] = value

    color, found = _check_color(message.get(Sensor.LIGHT_COLOR.value))
    said = reported.get(Sensor.LIGHT_COLOR, SensorStatus.OK)
    status[Sensor.LIGHT_COLOR] = found if said == SensorStatus.OK else said
    return Reading(
        time=_measured_at(message, received_at),
        received_at=received_at,
        values=values,
        status=status,
        color=color if status[Sensor.LIGHT_COLOR] == SensorStatus.OK else None,
        sequence=_whole(message, "seq"),
        boot=_whole(message, "boot"),
    )


def with_shocks(reading: Reading, count: int) -> Reading:
    """Add the taps received since the previous reading. Pass 0 when there were none, or calm stays unknown."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        msg = f"count must be a whole number from 0, not {count!r}"
        raise ValueError(msg)
    total = reading.values.get(Sensor.SHOCKS, 0.0) + count
    return reading.model_copy(
        update={
            "values": {**reading.values, Sensor.SHOCKS: total},
            "status": {**reading.status, Sensor.SHOCKS: SensorStatus.OK},
        },
    )
