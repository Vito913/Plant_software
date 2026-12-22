"""The simulated environment: physics, sensors, scenarios. No network, no models."""

from dataclasses import replace
from datetime import datetime, timedelta
from itertools import pairwise
import json
import math
import os
from pathlib import Path
import subprocess  # noqa: S404
import sys
import time

from pydantic import ValidationError
import pytest

from src.inner_life.config import Comfort
from src.inner_life.types import Need
from src.lab.simulator import Pot, Scenario, Simulator, Step, Surroundings, daylight, overall, sun_height, wellbeing

FOLDER = Path("configs/scenarios")
NAMES = (
    "good_week",
    "bad_week",
    "bad_then_recovery",
    "two_pasts_good",
    "two_pasts_bad",
    "long_months",
    "upbringing_good",
    "upbringing_neglected",
    "upbringing_helped",
    "neglect_then_care",
)
MESSAGE_KEYS = {
    "plant_id",
    "temperature",
    "humidity",
    "soil_moisture",
    "light_lux",
    "color_temperature",
    "light_rgb",
    "dominant_color",
    "light_status",
}
INDOORS = Surroundings(outdoor_temperature=20.0, outdoor_vapour=1.2, sun_lux=0.0, sun_kelvin=6000.0, heating_to=20.0)


def make(**changes) -> Scenario:
    base = {"name": "test", "purpose": "test", "start": "2026-04-13 00:00", "days": 1}
    return Scenario.model_validate(base | changes)


def steps(scenario: Scenario | str, seed: int = 1) -> list[Step]:
    scenario = Scenario.load(FOLDER / f"{scenario}.yaml") if isinstance(scenario, str) else scenario
    return list(Simulator(scenario, seed).run())


def mean_wellbeing(run: list[Step]) -> float:
    return sum(step.truth.overall for step in run) / len(run)


def pot(**changes) -> Pot:
    return replace(Pot(soil=40.0, temperature=20.0, vapour=1.2, light_share=0.05), **changes)


def after(start: Pot, hours: float, around: Surroundings = INDOORS) -> Pot:
    for _ in range(round(hours * 12)):
        start.advance(1 / 12, around)
    return start


def fault(sensor: str, kind: str) -> list[Step]:
    """A day with a fault from 12:00 to 14:00."""
    return steps(make(happenings=[{"kind": "sensor_fault", "sensor": sensor, "fault": kind, "from": "day 1 12:00", "to": "day 1 14:00"}]))


# ---------- determinism ----------


def test_same_seed_gives_the_same_steps_and_a_run_can_be_repeated():
    simulator = Simulator(Scenario.load(FOLDER / "bad_week.yaml"), 5)
    assert list(simulator.run()) == list(simulator.run()) == steps("bad_week", 5)


def test_same_steps_in_other_processes_whatever_the_hash_seed():
    code = (
        "import hashlib;from src.lab.simulator import *;"
        "print(hashlib.sha256(repr(list(Simulator(Scenario.load('configs/scenarios/good_week.yaml'),3).run())).encode()).hexdigest())"
    )
    command = [sys.executable, "-c", code]
    digests = {
        subprocess.run(command, env=os.environ | {"PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True).stdout  # noqa: S603
        for seed in ("1", "2")
    }
    assert len(digests) == 1
    assert digests.pop().strip()


def test_other_seeds_change_the_weather_a_little_but_not_the_plan():
    one, two = steps("good_week", 1), steps("good_week", 2)
    assert [step.message for step in one] != [step.message for step in two]
    assert [(step.time, step.shocks, step.chat) for step in one] == [(step.time, step.shocks, step.chat) for step in two]
    assert max(abs(a.truth.temperature - b.truth.temperature) for a, b in zip(one, two, strict=True)) < 5
    assert abs(mean_wellbeing(one) - mean_wellbeing(two)) < 0.05


# ---------- physics ----------


def test_water_is_neither_made_nor_lost():
    tub = pot(soil=70.0)
    tub.water(700)
    after(tub, 72)
    assert tub.drained > 0
    assert tub.soil + tub.soaking + tub.evaporated + tub.drained == pytest.approx(70 + 70)


def test_dry_soil_stays_dry_until_watered_and_never_drops_below_zero():
    dry = after(pot(soil=5.0), 24 * 30)
    assert 0 <= dry.soil < 0.5
    dry.water(300)
    assert after(dry, 0.25).soil == pytest.approx(15, abs=0.5)  # half has sunk in
    assert after(dry, 3).soil == pytest.approx(30, abs=1.5)


def test_warm_dry_and_bright_air_each_dry_the_soil_faster():
    def dried(start: Pot, **around: float) -> float:
        return after(start, 1, INDOORS._replace(**around)).evaporated

    usual = dried(pot())
    assert dried(pot(temperature=28.0), heating_to=28.0) > usual
    assert dried(pot(vapour=0.6), outdoor_vapour=0.6) > usual
    assert dried(pot(), sun_lux=60_000.0) > usual


def test_a_watered_pot_dries_in_five_to_nine_days_in_a_normal_home():
    for start in ("2026-01-12 00:00", "2026-04-13 00:00", "2026-10-05 00:00"):
        run = steps(make(start=start, days=14, plant={"soil_moisture": 45}))
        dry_after = next(index for index, step in enumerate(run) if step.truth.soil_moisture < 10) / 144
        assert 5 <= dry_after <= 9, start


def test_room_follows_outdoors_heating_and_sun_with_lag():
    cold = INDOORS._replace(outdoor_temperature=0.0, heating_to=None)
    assert 18 < after(pot(), 1, cold).temperature < 20
    assert after(pot(), 24, cold).temperature < 12
    assert after(pot(), 24, cold._replace(heating_to=20.0)).temperature == pytest.approx(20, abs=0.6)
    assert after(pot(), 5, INDOORS._replace(sun_lux=80_000.0)).temperature > after(pot(), 5).temperature + 1
    assert after(pot(), 1, cold._replace(draft=0.8)).temperature < 14


def test_misting_and_wet_soil_moisten_the_air_and_warmth_lowers_relative_humidity():
    misted = pot()
    before = misted.humidity
    misted.mist(20)
    assert before + 5 < misted.humidity <= 100
    assert after(misted, 12).humidity == pytest.approx(after(pot(), 12).humidity, abs=0.5)
    assert after(pot(soil=60.0), 12).humidity > after(pot(soil=1.0), 12).humidity
    assert pot(temperature=25.0).humidity < pot().humidity


def test_sun_follows_date_latitude_and_clouds():
    place = make().place
    noon = {month: datetime.fromisoformat(f"2026-{month}-21T12:00+00:00").timestamp() for month in ("06", "12")}
    assert sun_height(noon["06"], place) == pytest.approx(math.sin(math.radians(90 - 52.4 + 23.4)), abs=0.01)
    assert sun_height(noon["12"], place) == pytest.approx(math.sin(math.radians(90 - 52.4 - 23.4)), abs=0.01)
    assert sun_height(noon["06"] + 12 * 3600, place) < 0
    assert daylight(0.8, 0.0)[0] > 2 * daylight(0.8, 1.0)[0]
    assert daylight(0.05, 0.2)[1] < daylight(0.8, 0.2)[1] < daylight(0.8, 1.0)[1]
    assert daylight(-0.4, 0.0)[0] < 0.01


# ---------- wellbeing ----------


def test_wellbeing_uses_the_ranges_of_comfort():
    comfort = Comfort(temperature=(14, 31), humidity=(30, 80), soil_moisture=(10, 60))
    at_noon = wellbeing(pot(soil=10.0), 400, 12, comfort)
    assert at_noon == {Need.WATER: 1, Need.WARMTH: 1, Need.AIR_MOISTURE: 1, Need.LIGHT: 1, Need.REST: None, Need.CALM: 1}
    assert overall(at_noon) == 1
    assert wellbeing(pot(soil=5.0), 0, 12, comfort)[Need.WATER] == pytest.approx(0.5)
    assert wellbeing(pot(soil=80.0), 0, 12, comfort)[Need.WATER] == pytest.approx(0.5)
    assert wellbeing(pot(), 0, 12, comfort)[Need.LIGHT] == 0
    at_night = wellbeing(pot(disturbance=2.0), 900, 2, comfort)
    assert at_night[Need.LIGHT] is None
    assert at_night[Need.REST] < 0.7
    assert at_night[Need.CALM] == pytest.approx(0.5)
    narrower = comfort.model_copy(update={"soil_moisture": (50, 60)})
    assert wellbeing(pot(), 0, 12, narrower)[Need.WATER] < 1


def test_a_plant_in_another_time_zone_than_its_scenario_is_refused():
    comfort = Comfort(temperature=(14, 31), humidity=(30, 80), soil_moisture=(10, 60), timezone="Asia/Tokyo")
    with pytest.raises(ValueError, match="Tokyo"):
        Simulator(make(), 1, comfort=comfort)


@pytest.mark.parametrize("sensor", ["air", "soil", "light", "touch"])
def test_broken_sensors_do_not_change_the_truth(sensor):
    assert [step.truth for step in fault(sensor, "failed")] == [step.truth for step in steps(make())]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bad_week_is_clearly_worse_than_good_week(seed):
    good, bad = steps("good_week", seed), steps("bad_week", seed)
    assert mean_wellbeing(good) > 0.95
    assert mean_wellbeing(bad) < mean_wellbeing(good) - 0.3
    for need in Need:
        lowest = [min(met for step in run if (met := step.truth.wellbeing[need]) is not None) for run in (good, bad)]
        assert lowest[1] < lowest[0], need


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_recovery_follows_the_bad_days(seed):
    run = steps("bad_then_recovery", seed)
    assert mean_wellbeing(run[: 5 * 144]) < 0.6
    assert mean_wellbeing(run[6 * 144 :]) > 0.95


# ---------- two pasts ----------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_twins_live_an_identical_last_day_after_different_pasts(seed):
    good, bad = steps("two_pasts_good", seed), steps("two_pasts_bad", seed)
    scenario = Scenario.load(FOLDER / "two_pasts_good.yaml")
    first = next(index for index, step in enumerate(good) if step.time == scenario.test_day_starts_at)
    assert len(good) - first == 144
    assert good[first:] == bad[first:]
    assert mean_wellbeing(good[:first]) > mean_wellbeing(bad[:first]) + 0.3
    for run in (good, bad):  # setting the state must not look like an event
        before, now = run[first - 1].truth, run[first].truth
        assert abs(before.soil_moisture - now.soil_moisture) < 3.5
        assert abs(before.temperature - now.temperature) < 2
        assert abs(before.humidity - now.humidity) < 10


# ---------- messages ----------


@pytest.mark.parametrize("name", NAMES)
def test_every_scenario_sends_exactly_what_the_real_board_sends(name):
    for step in steps(name):
        if step.message is None:
            continue
        keys = set(step.message)
        assert keys == MESSAGE_KEYS or (keys == MESSAGE_KEYS | {"comment"} and step.message["temperature"] is None)
        assert set(step.message["light_rgb"]) == {"red", "green", "blue", "clear"}
        assert json.loads(json.dumps(step.message, allow_nan=False)) == step.message


def test_good_week_looks_real_all_day_long():
    for step in steps("good_week"):
        message = step.message
        assert 14 <= message["temperature"] <= 26
        assert 30 <= message["humidity"] <= 80
        assert 25 <= message["soil_moisture"] <= 62
        assert message["temperature"] == pytest.approx(step.truth.temperature, abs=1)
        assert message["humidity"] == pytest.approx(step.truth.humidity, abs=5)
        assert message["soil_moisture"] == pytest.approx(step.truth.soil_moisture, abs=8)
        assert message["light_lux"] == pytest.approx(step.truth.light_lux, rel=0.1, abs=2)
        if step.time.hour in {0, 1, 2, 3, 23}:
            assert message["light_lux"] == 0
        if 11 <= step.time.hour < 16:
            assert 500 < message["light_lux"] < 10_000


def test_times_are_regular_and_local():
    run = steps("good_week")
    assert len(run) == 7 * 144
    assert run[0].time.isoformat() == "2026-04-13T00:00:00+02:00"
    assert all(later.time - earlier.time == timedelta(minutes=10) for earlier, later in pairwise(run))


def test_a_run_over_the_change_of_the_clock_keeps_local_midnights():
    run = steps(make(start="2026-03-28 00:00", days=2, chat=[{"at": "day 2 12:00", "text": "hello"}]))
    assert len(run) == 47 * 6
    assert next(step for step in run if step.chat).time.isoformat() == "2026-03-29T12:00:00+02:00"


def test_light_tells_a_lamp_from_the_sun():
    run = steps(make(room={"lamp": {"on": "20:30", "off": "23:30", "lux": 800}}))
    noon, evening, night = run[72], run[22 * 6], run[12]
    assert noon.truth.color_temperature > 4500
    assert evening.truth.color_temperature < 3000
    assert night.truth.color_temperature is None
    share = [step.message["light_rgb"]["red"] / step.message["light_rgb"]["blue"] for step in (noon, evening)]
    assert share[0] < 1.4
    assert share[1] > 2
    assert evening.message["dominant_color"] == "Red"
    assert night.message["light_rgb"] == {"red": 0, "green": 0, "blue": 0, "clear": 0}
    assert night.message["color_temperature"] == 0
    for step in (noon, evening):  # what the firmware's formula makes of it, as in the thesis data
        assert 2000 < step.message["color_temperature"] < 2350


def test_very_bright_light_is_measured_at_a_lower_gain():
    run = steps(make(start="2026-06-15 00:00", plant={"light_share": 0.9}, outdoor={"clouds": 0}))
    brightest = max(run, key=lambda step: step.truth.light_lux)
    assert brightest.truth.light_lux > 40_000
    assert brightest.message["light_lux"] == pytest.approx(brightest.truth.light_lux, rel=0.1)
    assert brightest.message["light_rgb"]["clear"] <= 65_535
    assert brightest.message["light_status"] == "Direct Sunlight"


def test_far_too_much_water_makes_the_probe_fail_as_on_the_real_board():
    run = steps(make(plant={"soil_moisture": 78}, caretaker={"water": [{"at": "day 1 10:00", "ml": 1500}]}))
    values = [step.message["soil_moisture"] for step in run]
    assert None not in values[:60]
    assert None in values[61:72]
    assert 100 in values[61:]
    assert values[-1] is not None
    assert max(step.truth.soil_moisture for step in run) <= 125


# ---------- faults ----------


@pytest.mark.parametrize("kind", ["failed", "missing"])
def test_failed_and_unplugged_sensors_look_as_the_firmware_shows_them(kind):
    during = slice(72, 84)
    for step in fault("air", kind)[during]:
        assert step.message["temperature"] is step.message["humidity"] is None
        assert step.message["comment"] == "Failed to read temperature and humidity"
    assert all(step.message["soil_moisture"] is None for step in fault("soil", kind)[during])
    run = fault("light", kind)
    dark = run[0].message
    for step in run[during]:
        assert step.truth.light_lux > 500
        for key in ("light_lux", "light_rgb", "color_temperature", "dominant_color", "light_status"):
            assert step.message[key] == dark[key]


@pytest.mark.parametrize(
    ("sensor", "keys"),
    [("air", ["temperature", "humidity"]), ("soil", ["soil_moisture"]), ("light", ["light_lux", "light_rgb"])],
)
def test_a_stuck_sensor_repeats_its_last_value_and_then_recovers(sensor, keys):
    run, healthy = fault(sensor, "stuck"), steps(make())
    for key in keys:
        assert {json.dumps(step.message[key]) for step in run[71:84]} == {json.dumps(healthy[71].message[key])}
    assert run[84:] == healthy[84:]
    assert run[:72] == healthy[:72]


def test_out_of_range_values_are_impossible_and_the_firmware_rejects_those_of_the_soil():
    during = slice(72, 84)
    assert all(step.message["temperature"] > 80 and step.message["humidity"] > 100 for step in fault("air", "out_of_range")[during])
    assert all(step.message["soil_moisture"] is None for step in fault("soil", "out_of_range")[during])
    assert all(step.message["light_lux"] > 150_000 for step in fault("light", "out_of_range")[during])


def test_taps_are_counted_outside_the_message_and_can_go_unnoticed():
    touches = [{"at": "day 1 12:05", "times": 2}, {"at": "day 1 12:10"}, {"at": "day 1 15:00"}]
    run = steps(make(touches=touches))
    assert [(index, step.shocks) for index, step in enumerate(run) if step.shocks] == [(73, 3), (90, 1)]
    lost = {"kind": "sensor_fault", "sensor": "touch", "fault": "failed", "from": "day 1 12:00", "to": "day 1 13:00"}
    unnoticed = steps(make(touches=touches, happenings=[lost]))
    assert unnoticed[73].shocks == 0
    assert unnoticed[73].truth == run[73].truth
    assert unnoticed[73].truth.shocks == 3


def test_nothing_of_a_lost_connection_arrives_later():
    lost = {"kind": "connection_lost", "from": "day 1 10:00", "to": "day 1 12:00"}
    touches = [{"at": "day 1 11:05"}]
    run, connected = steps(make(happenings=[lost], touches=touches)), steps(make(touches=touches))
    assert [index for index, step in enumerate(run) if step.message is None] == list(range(60, 72))
    assert sum(step.shocks for step in run) == 0
    assert [step.truth for step in run] == [step.truth for step in connected]
    assert run[72:] == connected[72:]


# ---------- scenario files ----------


def test_all_scenarios_are_there_and_named_after_their_file():
    assert {path.stem for path in FOLDER.glob("*.yaml")} == set(NAMES)
    assert all(Scenario.load(FOLDER / f"{name}.yaml").name == name for name in NAMES)


def test_moving_care_and_chat_happen_at_their_time():
    scenario = make(
        days=5,
        caretaker={
            "water": [{"at": "day 1 08:00", "every_days": 2, "until": "day 4 00:00", "ml": 100}],
            "move": [{"at": "day 2 12:00", "light_share": 0}],
        },
        chat=[{"at": "day 1 10:03", "text": "hello: 10:30"}],
    )
    run = steps(scenario)
    rises = [index for index, (a, b) in enumerate(pairwise(run)) if b.truth.soil_moisture > a.truth.soil_moisture + 2]
    assert {index // 144 for index in rises} == {0, 2}
    assert run[144 + 71].truth.light_lux > 0
    assert run[144 + 73].truth.light_lux == 0
    assert run[144 + 72].shocks == 3
    assert [(said.text, said.time.minute) for said in run[61].chat] == [("hello: 10:30", 3)]


@pytest.mark.parametrize(
    "changes",
    [
        {"events": ["dry soil"]},
        {"happenings": [{"kind": "dry_soil", "from": "day 1 01:00", "to": "day 1 02:00"}]},
        {"happenings": [{"kind": "draft", "from": "day 1 03:00", "to": "day 1 02:00"}]},
        {"happenings": [{"kind": "lamp_left_on", "from": "day 1 01:00", "to": "day 1 02:00"}]},
        {"happenings": [{"kind": "sensor_fault", "sensor": "soil", "fault": "tired", "from": "day 1 01:00", "to": "day 1 02:00"}]},
        {
            "happenings": [
                {"kind": "sensor_fault", "sensor": "soil", "fault": "stuck", "from": "day 1 01:00", "to": "day 1 03:00"},
                {"kind": "sensor_fault", "sensor": "soil", "fault": "failed", "from": "day 1 02:00", "to": "day 1 04:00"},
            ],
        },
        {"caretaker": {"water": [{"at": "day 3 01:00", "ml": 100}]}},
        {"caretaker": {"water": [{"at": "day 1 25:00", "ml": 100}]}},
        {"caretaker": {"water": [{"at": "day 1 10:00", "ml": -5}]}},
        {"caretaker": {"water": [{"at": "day 1 10:00", "until": "day 1 12:00", "ml": 5}]}},
        {"plant": {"soil_moisture": 101}},
        {"plant": {"soil_moisture": "nan"}},
        {"timezone": "Mars/Olympus"},
        {"start": "2026-04-13T00:00+02:00"},
        {"test_day": {"from": "day 1 00:05"}},
        {"days": 0},
    ],
)
def test_impossible_scenarios_are_refused(changes):
    with pytest.raises(ValidationError):
        make(**changes)


@pytest.mark.parametrize("text", ["", "- a list", "name: [", "name: x\nname: y\npurpose: z\nstart: 2026-04-13 00:00\ndays: 1"])
def test_unreadable_files_are_refused_and_named(tmp_path, text):
    path = tmp_path / "broken.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.yaml"):
        Scenario.load(path)


# ---------- speed ----------


def test_long_runs_are_fast():
    begin = time.perf_counter()
    steps("long_months")
    assert time.perf_counter() - begin < 15  # about 1.5 seconds; generous for a busy machine


def test_the_board_forgets_its_past_at_the_shared_day():
    def day(clouds: float, light_share: float) -> list[dict]:
        scenario = make(
            days=2,
            plant={"light_share": light_share},
            room={"lamp": {"on": "00:00", "off": "23:59", "lux": 900}},
            happenings=[
                {"kind": "weather", "from": "day 1 00:00", "to": "day 1 23:50", "clouds": clouds},
                {"kind": "sensor_fault", "sensor": "soil", "fault": "stuck", "from": "day 1 23:00", "to": "day 2 06:00"},
            ],
            test_day={"from": "day 2 00:00", "soil_moisture": 30, "light_share": 0.05},
        )
        return [step.message for step in steps(scenario)[144:]]

    assert day(0.0, 1.0) == day(1.0, 0.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"chat": [{"at": "day 1 23:55", "text": "good night"}]},
        {"touches": [{"at": "day 1 23:55", "every_days": 1}], "days": 3},
        {"caretaker": {"water": [{"at": "day 2 00:00", "ml": 100}]}},
    ],
)
def test_what_comes_after_the_last_step_is_refused(changes: dict):
    with pytest.raises(ValidationError, match="after the last step"):
        make(**changes)


@pytest.mark.parametrize("until", ["day 2 10:00", "day 2 09:59"])
def test_a_repetition_that_ends_before_it_begins_is_refused(until: str):
    with pytest.raises(ValidationError, match="never happens"):
        make(days=3, touches=[{"at": "day 2 10:00", "every_days": 1, "until": until}])
    assert make(days=3, chat=[{"at": "day 1 23:50", "text": "good night", "every_days": 1, "until": "day 3 00:00"}])
