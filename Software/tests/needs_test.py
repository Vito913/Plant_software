import json
from pathlib import Path

import pytest

from src.emotionality.needs import BodilyFeeling, ComfortLimits, feel_body, load_comfort_limits

LIMITS = ComfortLimits(min_temp=14, max_temp=31, humidity_min=30, humidity_max=80, soil_moisture_min=10, soil_moisture_max=60)
FINE: dict[str, float | None] = {"temperature": 22, "humidity": 55, "soil_moisture": 35, "light_level": 600}
NOON = 12
NIGHT = 23


def feel(
    now: dict[str, float | None],
    before: dict[str, float | None] | None = None,
    elapsed: float = 1.0,
    hour: int = NOON,
    unmet: dict[str, float] | None = None,
) -> BodilyFeeling:
    return feel_body(now, before, elapsed, limits=LIMITS, hour=hour, unmet_hours=unmet)


def test_comfort_is_mildly_pleasant_and_weak() -> None:
    feeling = feel(FINE, FINE)
    assert 0 < feeling.pad["pleasure"] < 0.4
    assert feeling.intensity < 0.2
    assert feeling.discomfort == 0


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 3},
        {"temperature": 40},
        {"humidity": 5},
        {"humidity": 98},
        {"soil_moisture": 2},
        {"soil_moisture": 95},
        {"light_level": 0},
    ],
)
def test_each_unmet_need_is_unpleasant(change: dict[str, float | None]) -> None:
    feeling = feel({**FINE, **change})
    assert feeling.pad["pleasure"] < 0
    assert feeling.discomfort > 0
    assert next(iter(change)).replace("_level", "").replace("_", " ") in feeling.reason


def test_worse_need_feels_worse() -> None:
    mild = feel({**FINE, "soil_moisture": 8})
    severe = feel({**FINE, "soil_moisture": 1})
    assert severe.pad["pleasure"] < mild.pad["pleasure"]
    assert severe.intensity > mild.intensity


def test_improvement_brings_relief() -> None:
    dry = {**FINE, "soil_moisture": 1}
    relieved = feel(FINE, dry)
    assert relieved.pad["pleasure"] > feel(FINE, FINE).pad["pleasure"]
    assert relieved.intensity > 0.3
    partly = {**FINE, "soil_moisture": 6}
    assert feel(partly, dry).pad["pleasure"] > feel(partly, partly).pad["pleasure"]


def test_fast_change_raises_arousal() -> None:
    before = {**FINE, "temperature": 16}
    after = {**FINE, "temperature": 26}
    assert feel(after, before, 0.25).pad["arousal"] > feel(after, before, 12).pad["arousal"]


def test_prolonged_need_lowers_dominance() -> None:
    dry = {**FINE, "soil_moisture": 4}
    new = feel(dry, dry, 1.0, unmet={"soil_moisture": 0.0})
    old = feel(dry, dry, 1.0, unmet={"soil_moisture": 48.0})
    assert old.pad["dominance"] < new.pad["dominance"]
    assert old.unmet_hours["soil_moisture"] == 49.0


def test_unmet_hours_follow_from_previous_and_reset_when_met() -> None:
    dry = {**FINE, "soil_moisture": 4}
    assert feel(dry, dry, 5.0).unmet_hours == {"soil_moisture": 5.0}
    assert feel(FINE, dry, 5.0, unmet={"soil_moisture": 9.0}).unmet_hours == {}


def test_missing_reading_does_not_forget_a_need() -> None:
    gone: dict[str, float | None] = {"temperature": 22, "soil_moisture": None}
    assert feel(gone, {**FINE, "soil_moisture": 4}, 2.0, unmet={"soil_moisture": 3.0}).unmet_hours == {"soil_moisture": 5.0}


def test_light_depends_on_the_time_of_day() -> None:
    dark = {**FINE, "light_level": 0}
    bright = {**FINE, "light_level": 2000}
    assert feel(dark, hour=NOON).discomfort > 0
    assert feel(dark, hour=NIGHT).discomfort == 0
    assert feel(bright, hour=NOON).discomfort == 0
    assert feel(bright, hour=NIGHT).discomfort > 0


def test_nightfall_alone_is_not_relief() -> None:
    dark = {**FINE, "light_level": 0}
    assert feel(dark, dark, 4.0, hour=NIGHT).pad == feel(dark, None, 4.0, hour=NIGHT).pad


@pytest.mark.parametrize("empty", [{}, {"temperature": None}, {"temperature": float("nan")}])
def test_no_readings_means_no_feeling(empty: dict[str, float | None]) -> None:
    feeling = feel(empty)
    assert feeling.intensity == 0
    assert feeling.pad == {"pleasure": 0, "arousal": 0, "dominance": 0}


@pytest.mark.parametrize("elapsed", [-1.0, 0.0, 1e6])
def test_values_stay_in_range_and_repeat_exactly(elapsed: float) -> None:
    worst: dict[str, float | None] = {"temperature": 90, "humidity": 0, "soil_moisture": 0, "light_level": 0}
    for now, before in ((worst, FINE), (FINE, worst), (worst, worst)):
        feeling = feel(now, before, elapsed)
        assert all(-1 <= value <= 1 for value in feeling.pad.values())
        assert 0 <= feeling.intensity <= 1
        assert feeling == feel(now, before, elapsed)


def test_default_loader_reads_plant_config(tmp_path: Path) -> None:
    assert load_comfort_limits()["min_temp"] == json.loads(Path("configs/plant.json").read_text(encoding="utf-8"))["min_temp"]
    path = tmp_path / "plant.json"
    path.write_text(json.dumps({**LIMITS, "min_temp": 5, "other": "x"}), encoding="utf-8")
    assert load_comfort_limits(path) == {**LIMITS, "min_temp": 5}
