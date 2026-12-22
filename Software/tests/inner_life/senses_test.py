"""Messages of the board become readings, and nothing impossible gets through."""

from datetime import UTC, datetime, timedelta
import json

import pytest

from src.inner_life.senses import read_message, with_shocks
from src.inner_life.types import Sensor, SensorStatus

ARRIVED = datetime(2025, 6, 1, 10, tzinfo=UTC)
REAL = {
    "light_lux": 420.5,
    "light_rgb": {"red": 300, "green": 500, "blue": 250, "clear": 900},
    "color_temperature": 4800.0,
    "dominant_color": "Green",
    "light_status": "Very Low Light",
    "soil_moisture": 35,
    "temperature": 22.0,
    "humidity": 55.0,
    "plant_id": 1,
}


def read(**changes):
    return read_message({**REAL, **changes}, received_at=ARRIVED)


def test_the_message_of_the_real_board():
    reading = read()
    assert reading.time == reading.received_at == ARRIVED
    assert reading.values == {
        Sensor.TEMPERATURE: 22,
        Sensor.HUMIDITY: 55,
        Sensor.SOIL_MOISTURE: 35,
        Sensor.LIGHT: 420.5,
        Sensor.COLOR_TEMPERATURE: 4800,
    }
    assert reading.color.green == 500
    assert reading.status[Sensor.LIGHT_COLOR] == SensorStatus.OK
    assert reading.status[Sensor.SHOCKS] == SensorStatus.MISSING
    assert (reading.sequence, reading.boot) == (None, None)
    assert read_message(json.dumps(REAL), received_at=ARRIVED) == reading
    assert read_message(json.dumps(REAL).encode(), received_at=ARRIVED) == reading


def test_the_optional_keys():
    measured = ARRIVED - timedelta(hours=1)
    reading = read(time=int(measured.timestamp()), seq=7, boot=2, uptime_ms=5, shocks=3, status={"temperature": "ok"})
    assert reading.time == measured
    assert reading.received_at == ARRIVED
    assert (reading.sequence, reading.boot) == (7, 2)
    assert reading.values[Sensor.SHOCKS] == 3


@pytest.mark.parametrize("time", [None, 0, 12.5, ARRIVED.timestamp() + 3600, 1e300, float("nan")])
def test_a_clock_that_cannot_be_right_gives_way_to_the_time_of_arrival(time):
    assert read(time=time).time == ARRIVED


@pytest.mark.parametrize(
    ("sensor", "value", "status"),
    [
        ("temperature", None, "missing"),
        ("temperature", 85, "out_of_range"),
        ("temperature", float("nan"), "failed"),
        ("temperature", float("inf"), "out_of_range"),
        ("humidity", 0, "out_of_range"),
        ("humidity", 101, "out_of_range"),
        ("soil_moisture", -1, "out_of_range"),
        ("light_lux", -5, "out_of_range"),
        ("light_lux", 10**400, "out_of_range"),
        ("color_temperature", 0, "missing"),
        ("shocks", -1, "out_of_range"),
    ],
)
def test_unusable_values_are_dropped_with_a_status(sensor, value, status):
    reading = read(**{sensor: value})
    assert Sensor(sensor) not in reading.values
    assert reading.status[Sensor(sensor)] == status


def test_values_at_the_limits_are_kept():
    reading = read(soil_moisture=0, light_lux=0, humidity=100)
    assert reading.values[Sensor.SOIL_MOISTURE] == 0
    assert reading.values[Sensor.LIGHT] == 0
    assert reading.values[Sensor.HUMIDITY] == 100


def test_the_status_of_the_board_wins_over_its_value():
    reading = read(status={"light_lux": "failed", "light_rgb": "failed", "humidity": "missing", "other": "?"}, light_lux=0)
    assert reading.status[Sensor.LIGHT] == SensorStatus.FAILED
    assert Sensor.LIGHT not in reading.values
    assert Sensor.HUMIDITY not in reading.values
    assert reading.color is None
    assert read(status={"temperature": "ok"}, temperature=None).status[Sensor.TEMPERATURE] == SensorStatus.MISSING


def test_impossible_colours_are_dropped():
    reading = read(light_rgb={"red": -1, "green": 0, "blue": 0, "clear": 0})
    assert reading.color is None
    assert reading.status[Sensor.LIGHT_COLOR] == SensorStatus.OUT_OF_RANGE
    assert read(light_rgb={"red": 1}).status[Sensor.LIGHT_COLOR] == SensorStatus.MISSING


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("{", "not JSON"),
        (b"\xff", "not JSON"),
        ("[1]", "JSON object"),
        ({}, "none of the sensors"),
        ({"plant_id": 1}, "none of the sensors"),
        ({"temperature": "warm"}, "temperature must be a number"),
        ({"temperature": True}, "temperature must be a number"),
        ({"temperature": 20, "time": "now"}, "time must be a number"),
        ({"temperature": 20, "seq": 1.5}, "seq must be"),
        ({"temperature": 20, "boot": -1}, "boot must be"),
        ({"temperature": 20, "status": "ok"}, "status must be"),
        ({"temperature": 20, "status": {"temperature": "fine"}}, "status of temperature"),
        ({"light_rgb": [1, 2, 3, 4]}, "light_rgb must be"),
        ({"light_rgb": {"red": "a", "green": 1, "blue": 1, "clear": 1}}, "light_rgb.red"),
    ],
)
def test_malformed_messages_are_refused_with_a_reason(message, reason):
    with pytest.raises(ValueError, match=reason):
        read_message(message, received_at=ARRIVED)


def test_arrival_needs_a_timezone():
    with pytest.raises(ValueError, match="timezone"):
        read_message(REAL, received_at=ARRIVED.replace(tzinfo=None))


def test_taps_are_added_to_a_reading():
    reading = read()
    tapped = with_shocks(reading, 2)
    assert tapped.values[Sensor.SHOCKS] == 2
    assert tapped.status[Sensor.SHOCKS] == SensorStatus.OK
    assert Sensor.SHOCKS not in reading.values
    assert with_shocks(tapped, 1).values[Sensor.SHOCKS] == 3
    assert with_shocks(reading, 0).values[Sensor.SHOCKS] == 0
    for wrong in (-1, 1.5, True):
        with pytest.raises(ValueError, match="count"):
            with_shocks(reading, wrong)
