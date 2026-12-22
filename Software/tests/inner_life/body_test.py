"""Tables of readings give the expected needs, facts, gut feeling and events."""

from datetime import UTC, datetime, timedelta
import random
import re
from zoneinfo import ZoneInfo

import pytest

from src.inner_life import body as body_module
from src.inner_life.body import event_keys, look, notice
from src.inner_life.config import Comfort, Settings
from src.inner_life.senses import read_message, with_shocks
from src.inner_life.types import NEUTRAL, Event, EventKind, Fact, LifeState, LightColor, Need, Sensor, SensorStatus

from .fakes import NOON, FakeStore, make_reading

COMFORT = Comfort(temperature=(14, 31), humidity=(30, 80), soil_moisture=(10, 60))
SETTINGS = Settings()
MIDNIGHT = datetime(2025, 6, 1, 22, tzinfo=UTC)  # in Amsterdam
DARK = LightColor(red=0, green=0, blue=0, clear=0)
JUDGING = re.compile(
    r"\b(nice|sad|sadly|good|bad|lovely|poor|terrible|happy|unfortunately|should|must|please|need(s)? to|thirsty|"
    r"suffer\w*|refreshing|pleasant|unpleasant|too bad|better|worse|feel\w*|danger\w*|healthy|help)\b",
    re.IGNORECASE,
)


def ago(time=NOON, **span):
    return time - timedelta(**span)


def look_at(readings, now=NOON, previous=None, comfort=COMFORT):
    return look(now, FakeStore(readings), previous, comfort=comfort, settings=SETTINGS)


def dark(time):
    """What the real board sends when its light sensor does not answer, and in complete darkness."""
    return make_reading(time, light_lux=0).model_copy(update={"color": DARK})


def told(born=NOON, **times):
    keys = {name.replace("__", ":"): time for name, time in times.items()}
    return LifeState.newborn(born).model_copy(update={"event_times": keys})


def happens(readings, state, now=NOON, previous=None):
    store = FakeStore(readings)
    body = look(now, store, previous or state.body, comfort=COMFORT, settings=SETTINGS)
    return notice(now, body, state, store, comfort=COMFORT, settings=SETTINGS)


class Life:
    """Feeds readings one by one and keeps the state as the joining code does."""

    def __init__(self, start=NOON):
        self.store = FakeStore()
        self.state = LifeState.newborn(start)
        self.body = None
        self.events = []

    def feel(self, reading, now=None):
        now = now or reading.time
        self.store.readings.append(reading)
        self.body = look(now, self.store, self.body, comfort=COMFORT, settings=SETTINGS)
        event = notice(now, self.body, self.state, self.store, comfort=COMFORT, settings=SETTINGS)
        if event:
            self.events.append(event)
            times = {**self.state.event_times, **dict.fromkeys(event_keys(event), now)}
            self.state = self.state.model_copy(update={"event_times": times, "body": self.body})
        return event


# ---------- needs ----------


def test_nothing_measured_is_no_body():
    assert look_at([]) is None
    assert look_at([make_reading(NOON + timedelta(minutes=1))]) is None


@pytest.mark.parametrize(
    ("need", "now", "values", "comfort", "side"),
    [
        (Need.WATER, NOON, {"soil_moisture": 0}, 0, "too_little"),
        (Need.WATER, NOON, {"soil_moisture": 5}, 0.5, "too_little"),
        (Need.WATER, NOON, {"soil_moisture": 10}, 1, "right"),
        (Need.WATER, NOON, {"soil_moisture": 60}, 1, "right"),
        (Need.WATER, NOON, {"soil_moisture": 80}, 0.5, "too_much"),
        (Need.WARMTH, NOON, {"temperature": 9}, 0.5, "too_little"),
        (Need.WARMTH, NOON, {"temperature": -9}, 0, "too_little"),
        (Need.WARMTH, NOON, {"temperature": 22}, 1, "right"),
        (Need.WARMTH, NOON, {"temperature": 36}, 0.5, "too_much"),
        (Need.AIR_MOISTURE, NOON, {"humidity": 15}, 0.5, "too_little"),
        (Need.AIR_MOISTURE, NOON, {"humidity": 55}, 1, "right"),
        (Need.AIR_MOISTURE, NOON, {"humidity": 90}, 0.5, "too_much"),
        (Need.LIGHT, NOON, {"light_lux": 0}, 0, "too_little"),
        (Need.LIGHT, NOON, {"light_lux": 19}, 0.5, "too_little"),
        (Need.LIGHT, NOON, {"light_lux": 90_000}, 1, "right"),
        (Need.REST, MIDNIGHT, {"light_lux": 0}, 1, "right"),
        (Need.REST, MIDNIGHT, {"light_lux": 1225}, 0.5, "too_much"),
        (Need.REST, MIDNIGHT, {"light_lux": 20_000}, 0, "too_much"),
        (Need.CALM, NOON, {"shocks": 0}, 1, "right"),
        (Need.CALM, NOON, {"shocks": 6}, 0.5, "too_much"),
        (Need.CALM, NOON, {"shocks": 50}, 0, "too_much"),
    ],
)
def test_comfort_of_each_need(need, now, values, comfort, side):
    state = look_at([make_reading(now, **values)], now).need(need)
    assert state.reliable
    assert state.comfort == pytest.approx(comfort, abs=0.01)
    assert state.side == side


def test_light_by_day_and_rest_at_night_in_the_plants_own_time():
    def applies(time, comfort=COMFORT):
        body = look_at([make_reading(time)], time, comfort=comfort)
        assert body.need(Need.LIGHT).reliable
        assert body.need(Need.REST).reliable
        return tuple(body.need(need).comfort is not None for need in (Need.LIGHT, Need.REST))

    assert applies(NOON) == (True, False)
    assert applies(MIDNIGHT) == (False, True)
    assert applies(datetime(2025, 6, 1, 5, tzinfo=UTC)) == (False, False)  # 7:00, dawn
    # 9:00 on the wall is 7:00 UTC in summer and 8:00 UTC in winter
    assert applies(datetime(2025, 7, 1, 7, tzinfo=UTC)) == (True, False)
    assert applies(datetime(2025, 1, 1, 7, tzinfo=UTC)) == (False, False)
    assert applies(datetime(2025, 1, 1, 8, tzinfo=UTC)) == (True, False)
    tokyo = COMFORT.model_copy(update={"timezone": "Asia/Tokyo"})
    assert applies(datetime(2025, 6, 1, 14, tzinfo=UTC), tokyo) == (False, True)


def test_trend_follows_comfort():
    def trend(before, now):
        return look_at([make_reading(ago(hours=3), soil_moisture=before), make_reading(soil_moisture=now)]).need(Need.WATER).trend

    assert trend(9, 3) == "worsening"
    assert trend(3, 9) == "improving"
    assert trend(5, 5) == trend(40, 20) == "steady"
    assert look_at([make_reading(ago(minutes=20), shocks=9), make_reading()]).need(Need.CALM).trend == "improving"


# ---------- time unmet ----------


def test_unmet_hours_grow_across_a_restart_and_end_when_the_need_is_met():
    first = look_at([make_reading(ago(hours=20), soil_moisture=3)], ago(hours=20))
    assert first.need(Need.WATER).unmet_hours == 0
    second = look_at([make_reading(ago(hours=10), soil_moisture=3)], ago(hours=10), first)
    assert second.need(Need.WATER).unmet_hours == pytest.approx(10)
    third = look_at([make_reading(soil_moisture=2)], NOON, second)
    assert third.need(Need.WATER).unmet_hours == pytest.approx(20)
    assert look_at([make_reading()], NOON, second).need(Need.WATER).unmet_hours == 0
    assert look_at([make_reading(soil_moisture=90)], NOON, second).need(Need.WATER).unmet_hours == 0  # another problem


def test_old_readings_do_not_count_time_twice():
    start = ago(hours=1)
    readings = [make_reading(start, soil_moisture=3)]
    body = look_at(readings, start)
    for minute in range(1, 61):
        body = look_at(readings, start + timedelta(minutes=minute), body)
    assert body.need(Need.WATER).unmet_hours == pytest.approx(1)
    assert not body.need(Need.WATER).reliable


def test_unmet_time_goes_on_while_the_sensor_is_silent():
    first = look_at([make_reading(ago(hours=2), soil_moisture=3)], ago(hours=2))
    silent = look_at([make_reading(ago(hours=1), soil_moisture=None)], ago(hours=1), first)
    assert look_at([make_reading(soil_moisture=3)], NOON, silent).need(Need.WATER).unmet_hours == pytest.approx(2)


def test_summer_time_does_not_add_or_lose_an_hour():
    zone = ZoneInfo("Europe/Amsterdam")
    before, after = datetime(2025, 3, 30, 1, tzinfo=zone), datetime(2025, 3, 30, 4, tzinfo=zone)
    first = look_at([make_reading(before, soil_moisture=3)], before)
    assert look_at([make_reading(after, soil_moisture=3)], after, first).need(Need.WATER).unmet_hours == pytest.approx(2)


def test_too_little_light_starts_afresh_each_day():
    evening = datetime(2025, 6, 1, 15, tzinfo=UTC)
    first = look_at([make_reading(evening, light_lux=5)], evening)
    morning = evening + timedelta(hours=18)  # 11:00
    assert look_at([make_reading(morning, light_lux=5)], morning, first).need(Need.LIGHT).unmet_hours == pytest.approx(2)


# ---------- trust ----------


def test_old_readings():
    readings = [make_reading(ago(minutes=12), soil_moisture=3)]
    body = look_at(readings)
    assert body.need(Need.WATER).comfort == pytest.approx(0.3)
    assert body.readings_age_minutes == 12
    assert body.time == ago(minutes=12)
    assert "12 minutes old" in body.facts[0].text
    assert any("Soil moisture was 3%" in fact.text for fact in body.facts)
    unknown = look_at(readings, NOON + timedelta(minutes=20))
    assert all(state.comfort is None and not state.reliable for state in unknown.needs)
    assert (unknown.gut, unknown.gut_strength) == (NEUTRAL, 0)
    assert "unknown" in unknown.facts[0].text


@pytest.mark.parametrize(
    ("sensor", "needs"),
    [
        ("temperature", {Need.WARMTH}),
        ("humidity", {Need.AIR_MOISTURE}),
        ("soil_moisture", {Need.WATER}),
        ("light_lux", {Need.LIGHT, Need.REST}),
        ("shocks", {Need.CALM}),
    ],
)
def test_a_failed_sensor_is_told_and_not_felt(sensor, needs):
    body = look_at([make_reading(**{sensor: None})])
    assert {state.need for state in body.needs if not state.reliable} == needs
    assert all(body.need(need).comfort is None for need in needs)
    assert any("failed" in fact.text and Sensor(sensor) in fact.sensors for fact in body.facts)
    assert body.gut == look_at([make_reading()]).gut


def test_the_real_board_without_taps_topic_or_time():
    raw = {"temperature": None, "humidity": None, "soil_moisture": 3, "light_lux": 800, "color_temperature": 5000}
    reading = read_message(raw, received_at=NOON)
    body = look_at([reading])
    assert {state.need for state in body.needs if not state.reliable} == {Need.WARMTH, Need.AIR_MOISTURE, Need.CALM}
    assert look_at([with_shocks(reading, 0)]).need(Need.CALM).comfort == 1


def test_wet_soil_that_the_board_rejects_is_unknown_not_guessed():
    body = look_at([make_reading(ago(minutes=5), soil_moisture=95), make_reading().model_copy(update=missing_soil())])
    assert body.need(Need.WATER).comfort is None
    assert any("gives no value. The last soil moisture measured was 95%, 5 minutes ago." in fact.text for fact in body.facts)


def missing_soil():
    fine = make_reading()
    values = {sensor: value for sensor, value in fine.values.items() if sensor != Sensor.SOIL_MOISTURE}
    return {"values": values, "status": {**fine.status, Sensor.SOIL_MOISTURE: SensorStatus.MISSING}}


def hourly(count, time=NOON, **values):
    return [make_reading(ago(time, hours=hour), **values) for hour in range(count, -1, -1)]


def test_only_what_cannot_be_honest_is_called_stuck():
    def unreliable(readings, now=NOON):
        return {state.need for state in look_at(readings, now).needs if not state.reliable}

    def varied(count, **fixed):
        random_ = random.Random(1)  # noqa: S311
        base = {"temperature": 20, "humidity": 50, "soil_moisture": 30, "light_lux": 900}
        return [
            make_reading(ago(minutes=30 * step), **({name: value + random_.random() for name, value in base.items()} | fixed))
            for step in range(count, -1, -1)
        ]

    assert unreliable(varied(300)) == set()
    assert unreliable(varied(300, temperature=21)) == {Need.WARMTH}
    assert unreliable(varied(40, temperature=21)) == set()
    assert unreliable(varied(100, humidity=50)) == {Need.AIR_MOISTURE}
    assert unreliable(varied(48, soil_moisture=30)) == set()  # a day of equal soil is honest
    assert unreliable(varied(300, soil_moisture=30)) == {Need.WATER}
    assert unreliable(varied(300, soil_moisture=0)) == set()  # dry soil stays at 0
    assert unreliable(varied(6, light_lux=700)) == {Need.LIGHT, Need.REST}
    assert unreliable([make_reading(ago(MIDNIGHT, minutes=30 * step), light_lux=3) for step in range(4, -1, -1)], MIDNIGHT) == set()


def test_a_light_sensor_that_does_not_answer():
    by_day = look_at([dark(NOON)])
    assert not by_day.need(Need.LIGHT).reliable
    assert any("light sensor seems to have failed" in fact.text for fact in by_day.facts)
    assert by_day.gut.pleasure > 0
    # dark, but the sensor still counts something
    dim = make_reading(light_lux=0.2).model_copy(update={"color": LightColor(red=0, green=0, blue=0, clear=1)})
    assert look_at([dim]).need(Need.LIGHT).comfort < 0.1


def test_honest_darkness_at_night_is_no_failure():
    lit = [make_reading(ago(MIDNIGHT, hours=hour)) for hour in range(12, 5, -1)]
    night = [dark(ago(MIDNIGHT, hours=hour)) for hour in range(3, -1, -1)]
    assert look_at([dark(MIDNIGHT)], MIDNIGHT).need(Need.REST).comfort == 1
    assert look_at([*lit, *night], MIDNIGHT).need(Need.REST).comfort == 1
    zero_all_day = [dark(ago(MIDNIGHT, hours=hour)) for hour in range(12, -1, -1)]
    assert not look_at(zero_all_day, MIDNIGHT).need(Need.REST).reliable


# ---------- gut feeling ----------


def test_a_comfortable_steady_plant_feels_mildly_well_and_calm():
    body = look_at([make_reading(ago(minutes=10)), make_reading()])
    assert body.gut.values == pytest.approx((0.2, -0.1, 0.1))
    assert body.gut_strength == pytest.approx(0.1)


def test_discomfort_relief_change_and_wear():
    dry = look_at([make_reading(soil_moisture=3)])
    assert dry.gut.pleasure == pytest.approx(-0.595)
    assert dry.gut_strength == pytest.approx(0.595)
    less_dry = look_at([make_reading(soil_moisture=7)])
    assert dry.gut.pleasure < less_dry.gut.pleasure < 0

    relieved = look_at([make_reading(ago(minutes=10), soil_moisture=3), make_reading(soil_moisture=35)])
    assert relieved.gut.pleasure > 0.6
    after_restart = look_at([make_reading()], NOON, look_at([make_reading(ago(hours=9), soil_moisture=3)], ago(hours=9)))
    assert after_restart.gut.pleasure > 0.6

    sudden = look_at([make_reading(ago(minutes=10), temperature=27), make_reading()])
    assert sudden.gut.arousal > 0.4

    early = look_at([make_reading(ago(hours=30), soil_moisture=3)], ago(hours=30))
    worn = look_at([make_reading(soil_moisture=3)], NOON, early)
    assert worn.gut.dominance < dry.gut.dominance - 0.4


def test_nightfall_is_no_relief():
    dull = [make_reading(ago(MIDNIGHT, hours=5), light_lux=2)]
    before = look_at(dull, ago(MIDNIGHT, hours=5))
    assert look_at([make_reading(MIDNIGHT, light_lux=2)], MIDNIGHT, before).gut.pleasure == pytest.approx(0.2)


def test_worse_is_felt_as_worse_and_a_met_need_as_relief_in_the_deepest_drought():
    def gut(now, *before):
        return look_at([*(make_reading(ago(minutes=minutes), soil_moisture=0, **values) for minutes, values in before), now]).gut.pleasure

    only_dry = gut(make_reading(soil_moisture=0))
    dry_and_cold = gut(make_reading(soil_moisture=0, temperature=4))
    assert only_dry - dry_and_cold > 0.08
    warm_at_once = gut(make_reading(soil_moisture=0), (20, {"temperature": 4}))
    warm_slowly = gut(make_reading(soil_moisture=0), (180, {"temperature": 4}), (30, {"temperature": 21}))
    assert only_dry + 0.03 < warm_slowly < warm_at_once < -0.5  # noticeable, and the drought is not hidden


def test_daybreak_and_dusk_are_no_improvement_by_themselves():
    morning = datetime(2025, 6, 2, 7, 10, tzinfo=UTC)  # 9:10 in Amsterdam; light is asked for since 9:00
    day = [make_reading(ago(morning, minutes=10 * step), light_lux=0 if step > 6 else 380) for step in range(30, -1, -1)]
    assert look_at(day, morning).need(Need.LIGHT).trend == "steady"
    night = [make_reading(ago(MIDNIGHT, minutes=170), light_lux=2768), make_reading(ago(MIDNIGHT, hours=1), light_lux=912)]
    dusk = [*night, make_reading(ago(MIDNIGHT, minutes=59), light_lux=912)]  # 21:01
    assert look_at(dusk, ago(MIDNIGHT, minutes=59)).need(Need.REST).trend == "steady"


def test_one_step_of_the_soil_sensor_is_no_trend():
    assert look_at([make_reading(ago(hours=3), soil_moisture=2), make_reading(soil_moisture=3)]).need(Need.WATER).trend == "steady"


# ---------- facts ----------


def test_the_example_of_the_design():
    readings = [make_reading(ago(days=1), soil_moisture=14), make_reading(ago(hours=3), soil_moisture=10), make_reading(soil_moisture=8)]
    first = look_at(readings).facts[0]
    assert first.text == (
        "Soil moisture is 8%. The usual range is 10 to 60%. It was 10% 3 hours before. It was 14% at this time yesterday."
    )
    assert first.sensors == (Sensor.SOIL_MOISTURE,)


def test_yesterday_is_by_the_clock_on_the_wall():
    now = datetime(2025, 3, 30, 10, tzinfo=UTC)  # 12:00 in summer time; yesterday 12:00 was 11:00 UTC
    readings = [make_reading(datetime(2025, 3, 29, hour, tzinfo=UTC), soil_moisture=hour) for hour in (10, 11)]
    assert "It was 11% at this time yesterday." in look_at([*readings, make_reading(now, soil_moisture=8)], now).facts[0].text


def texts(body):
    return " | ".join(fact.text for fact in body.facts)


def test_facts_from_every_sensor_and_from_them_together():
    warm = make_reading().model_copy(update={"values": {**make_reading().values, Sensor.COLOR_TEMPERATURE: 2700.0}})
    assert "2700 K, which is usual for a warm lamp" in texts(look_at([warm]))
    blue = make_reading().model_copy(update={"color": LightColor(red=100, green=100, blue=800, clear=900)})
    assert "mostly blue" in texts(look_at([blue]))
    assert "artificial light" in texts(look_at([make_reading(MIDNIGHT, light_lux=500)], MIDNIGHT))
    assert "quickly: its vapour pressure deficit is 3.4 kPa" in texts(look_at([make_reading(temperature=30, humidity=20)]))
    draft = look_at([make_reading(ago(minutes=10), temperature=22, humidity=55), make_reading(temperature=17, humidity=40)])
    assert "as in a draft" in texts(draft)
    assert "2 taps in the last hour" in texts(look_at([make_reading(ago(minutes=40), shocks=2), make_reading()]))
    lit = [make_reading(ago(MIDNIGHT, minutes=30 * step), light_lux=1000 if 10 <= step <= 17 else 5) for step in range(48, -1, -1)]
    assert "about 4 hours with 400 lux or more" in texts(look_at(lit, MIDNIGHT))


def test_facts_are_few_and_hold_no_judging_words():
    random_ = random.Random(3)  # noqa: S311
    life = Life()
    seen = set()
    for step in range(700):
        time = NOON + timedelta(minutes=7 * step)
        life.feel(
            make_reading(
                time,
                temperature=random_.choice([None, 5, 20, 24, 40]),
                humidity=random_.choice([None, 10, 40, 60, 95]),
                soil_moisture=random_.choice([None, 0, 9, 30, 90]),
                light_lux=random_.choice([None, 0, 100, 1000, 20_000]),
                shocks=random_.choice([None, 0, 0, 1, 7]),
            ),
        )
        assert 0 < len(life.body.facts) <= 6
        seen |= {fact.text for fact in (*life.body.facts, *(life.events[-1].facts if life.events else ()))}
    assert {event.kind for event in life.events} >= {EventKind.TOUCHED, EventKind.WATERED, EventKind.NEED_UNMET, EventKind.NEED_MET}
    assert not [text for text in seen if JUDGING.search(text)]


# ---------- events ----------


def test_nothing_happens_to_a_steady_plant_until_it_is_quiet():
    readings = [make_reading(ago(minutes=5)), make_reading()]
    assert happens(readings, told(born=ago(hours=1))) is None
    quiet = happens(readings, told(born=ago(hours=9), touched=ago(hours=4)))
    assert quiet.kind == EventKind.QUIET
    assert event_keys(quiet) == ("quiet",)
    assert happens(readings, told(born=ago(hours=9), chat=ago(hours=1))) is None


@pytest.mark.parametrize(
    ("before", "now", "kind", "need"),
    [
        ({}, {"shocks": 1}, EventKind.TOUCHED, Need.CALM),
        ({"soil_moisture": 20}, {"soil_moisture": 40}, EventKind.WATERED, Need.WATER),
        ({"soil_moisture": 9}, {"soil_moisture": 7}, EventKind.NEED_UNMET, Need.WATER),
        ({"temperature": 33}, {"temperature": 33}, EventKind.NEED_UNMET, Need.WARMTH),
        ({"temperature": 20}, {"temperature": 26}, EventKind.SUDDEN_CHANGE, Need.WARMTH),
        ({"light_lux": 20_000}, {"light_lux": 450}, EventKind.SUDDEN_CHANGE, Need.LIGHT),
        ({"soil_moisture": 40}, {"soil_moisture": 20}, EventKind.SUDDEN_CHANGE, Need.WATER),
    ],
)
def test_each_sensor_event_names_the_readings_that_caused_it(before, now, kind, need):
    old, new = make_reading(ago(minutes=10), **before), make_reading(**now)
    event = happens([old, new], told())
    assert event.kind == kind
    assert event.needs[0] == need
    assert event.causes
    for cause in event.causes:
        assert cause.value == new.values[cause.sensor]
        assert cause.previous == old.values[cause.sensor]


def lamp_goes_off(days, lux=500):
    """An hour around noon for each day, in which the light goes from `lux` to 9."""
    return [
        make_reading(ago(days=day, minutes=minutes), light_lux=9 if minutes < 10 else lux) for day in days for minutes in range(60, -1, -10)
    ]


def test_what_happens_every_day_stops_being_news():
    night = COMFORT.model_copy(update={"day_hours": (1, 2)})  # so that dark is no unmet need

    def evening(*days, lux=500):
        store = FakeStore([*lamp_goes_off(days), *lamp_goes_off([0], lux)])
        body = look(NOON, store, None, comfort=night, settings=SETTINGS)
        return body.gut.arousal, notice(NOON, body, told(), store, comfort=night, settings=SETTINGS)

    first, second, third = evening(), evening(1), evening(2, 1)
    assert first[1].kind == second[1].kind == EventKind.SUDDEN_CHANGE
    assert first[0] > second[0] + 0.2 > third[0] + 0.4
    assert third[1] is None
    assert evening(3, 1)[1] is None  # one odd day does not make it news again
    assert evening(2, 1, lux=60_000)[1].kind == EventKind.SUDDEN_CHANGE  # but much more than usual is


def test_a_need_is_told_once_repeated_after_hours_and_then_met():
    dry = [make_reading(soil_moisture=3)]
    assert happens(dry, told()).kind == EventKind.NEED_UNMET
    assert happens(dry, told(need_unmet__water=ago(hours=2))) is None
    again = happens(dry, told(need_unmet__water=ago(hours=3)))
    assert again.kind == EventKind.NEED_UNMET
    assert "still not met" in again.facts[0].text
    met = happens([make_reading()], told(need_unmet__water=ago(hours=2)))
    assert (met.kind, met.needs, event_keys(met)) == (EventKind.NEED_MET, (Need.WATER,), ("need_met:water",))
    assert happens([make_reading()], told(need_unmet__water=ago(hours=2), need_met__water=ago(hours=1))) is None


def test_several_problems_are_repeated_together():
    readings = [make_reading(soil_moisture=3, temperature=5)]
    assert happens(readings, told(need_unmet__water=ago(hours=5), need_unmet__warmth=ago(hours=1))) is None
    both = happens(readings, told(need_unmet__water=ago(hours=5), need_unmet__warmth=ago(hours=3)))
    assert both.needs == (Need.WATER, Need.WARMTH)
    new = happens(readings, told(need_unmet__water=ago(hours=1)))
    assert event_keys(new) == ("need_unmet:warmth", "need_unmet:water")


def test_from_too_dry_to_too_wet_is_new():
    state = told(need_unmet__water=ago(hours=1), watered=ago(minutes=5))
    state = state.model_copy(update={"body": look_at([make_reading(ago(hours=1), soil_moisture=3)], ago(hours=1))})
    event = happens([make_reading(soil_moisture=90)], state)
    assert "not met: too much" in event.facts[0].text


def test_old_readings_start_no_sensor_event():
    old = [make_reading(ago(minutes=20), soil_moisture=30), make_reading(ago(minutes=6), soil_moisture=3, shocks=5, temperature=40)]
    assert happens(old, told()) is None
    assert happens(old, told(born=ago(hours=5))).kind == EventKind.QUIET


def test_late_taps_start_nothing():
    assert happens([make_reading(ago(minutes=20), shocks=5), make_reading()], told(need_unmet__calm=ago(minutes=20))) is None


def test_unreliable_sensors_start_nothing():
    assert happens([make_reading(ago(minutes=5)), make_reading(soil_moisture=None, temperature=None, shocks=None)], told()) is None
    # the light sensor stops answering by day, and comes back
    assert happens([make_reading(ago(minutes=5)), dark(NOON)], told()) is None
    assert happens([dark(ago(minutes=5)), make_reading()], told()) is None


def test_simultaneous_events_become_one_with_the_facts_of_all():
    state = told(need_unmet__water=ago(hours=4))
    event = happens([make_reading(ago(minutes=5), soil_moisture=3), make_reading(soil_moisture=40, shocks=1, temperature=36)], state)
    assert event.kind == EventKind.TOUCHED
    assert set(event_keys(event)) == {"touched", "watered", "need_met:water", "need_unmet:warmth", "sudden_change:warmth"}
    assert event.needs == (Need.CALM, Need.WARMTH)
    assert [cause.sensor for cause in event.causes] == [Sensor.SHOCKS, Sensor.SOIL_MOISTURE, Sensor.TEMPERATURE]
    assert event_keys(Event.model_validate_json(event.model_dump_json())) == event_keys(event)


def test_what_a_chat_covered_up_is_noticed_later():
    dry = make_reading(ago(minutes=1), soil_moisture=3)
    state = told(chat=ago(minutes=1)).model_copy(update={"body": look_at([dry], ago(minutes=1))})
    assert happens([dry, make_reading(soil_moisture=3)], state).kind == EventKind.NEED_UNMET


def test_keys_of_events_made_elsewhere():
    assert event_keys(Event(kind=EventKind.CHAT, time=NOON, message="hi")) == ("chat",)
    assert event_keys(Event(kind=EventKind.REFLECTION, time=NOON)) == ("reflection",)
    dry = Event(kind=EventKind.NEED_UNMET, time=NOON, needs=(Need.WATER,), facts=(Fact(text="Soil moisture is 3%."),))
    assert event_keys(dry) == ("need_unmet:water",)


@pytest.mark.parametrize(
    "name_and_values",
    [("soil_moisture", (8, 10)), ("temperature", (12, 14)), ("humidity", (26, 31)), ("light_lux", (100, 900)), ("light_lux", (180, 420))],
)
def test_hovering_around_a_limit_does_not_start_an_event_each_time(name_and_values):
    name, values = name_and_values
    life = Life()
    for step in range(360):  # an hour, one reading in ten seconds
        life.feel(make_reading(NOON + timedelta(seconds=10 * step), **{name: values[step % 2]}))
    assert 1 <= len(life.events) <= 3


def test_one_touch_and_one_watering_are_each_told_once():
    life = Life()
    for step in range(180):
        life.feel(make_reading(NOON + timedelta(seconds=10 * step), soil_moisture=min(15 + step, 50), shocks=1 if 3 <= step < 9 else 0))
    kinds = [event.kind for event in life.events]
    assert kinds.count(EventKind.TOUCHED) == 1
    assert kinds.count(EventKind.WATERED) == 1


def test_watering_is_seen_after_the_board_was_away_or_rejected_the_soil():
    away = happens([make_reading(ago(hours=5), soil_moisture=5), make_reading(soil_moisture=50)], told())
    assert away.kind == EventKind.WATERED
    assert away.causes[0].previous == 5
    silent = [make_reading(ago(minutes=10 * step), soil_moisture=None) for step in range(30, 0, -1)]
    rejected = happens([make_reading(ago(hours=6), soil_moisture=5), *silent, make_reading(soil_moisture=58)], told())
    assert rejected.kind == EventKind.WATERED


def test_night_begins_and_ends_once_by_the_clock_of_the_plant():
    life = Life()
    random_ = random.Random(2)  # noqa: S311
    for step in range(3 * 24 * 6):
        time = NOON + timedelta(minutes=10 * step)
        by_day = 7 <= time.astimezone(ZoneInfo("Europe/Amsterdam")).hour < 21
        lux = 800 + random_.random() if by_day else 1
        life.feel(make_reading(time, light_lux=lux, temperature=20 + random_.random(), humidity=50 + random_.random()))
    nights = [event for event in life.events if {"night_began", "night_ended"} & set(event_keys(event))]
    assert [event.time.hour for event in nights] == [19, 4] * 3  # 21:00 and 6:00 in summer time
    assert "The night began at 21:00." in [fact.text for fact in nights[0].facts]
    assert happens([make_reading()], told(born=NOON)) is None  # born at noon: the last night is no news


def test_night_works_without_any_reading():
    start = datetime(2025, 6, 1, 19, 1, tzinfo=UTC)
    event = notice(start, None, LifeState.newborn(NOON), FakeStore(), comfort=COMFORT, settings=SETTINGS)
    assert event.kind == EventKind.NIGHT_BEGAN


def test_nothing_is_lost_or_invented_in_a_stormy_week():
    random_ = random.Random(5)  # noqa: S311
    life = Life()
    soil = 30.0
    for step in range(7 * 24 * 12):
        soil = 45.0 if step % 900 == 899 else max(0.0, soil - 0.05)
        reading = make_reading(
            NOON + timedelta(minutes=5 * step),
            soil_moisture=round(soil),
            temperature=round(22 + 12 * random_.random() ** 6),
            humidity=round(50 + 6 * random_.random()),
            light_lux=random_.choice([300, 600, 5000]),
            shocks=1 if random_.random() < 0.01 else 0,
        )
        event = life.feel(reading)
        for cause in event.causes if event else ():
            previous = {old.values[cause.sensor] for old in life.store.readings[-200:]}
            assert cause.value == reading.values[cause.sensor]
            assert cause.previous is None or cause.previous in previous
        for state in life.body.needs:
            told_ = life.state.event_times.get(f"need_unmet:{state.need}")
            if state.comfort is not None and state.comfort < 0.9 and state.need not in body_module.JUMPY_NEEDS:
                assert told_ is not None
                assert reading.time - told_ <= timedelta(hours=6)  # one that hovers can miss a repeat
    assert sum(event.kind == EventKind.WATERED for event in life.events) == 2


def test_a_touch_at_the_same_hour_every_day_startles_less() -> None:
    def startled(days: int) -> float:
        earlier = [make_reading(ago(days=day, minutes=20), shocks=1) for day in range(1, days + 1)]
        return look_at([*earlier, make_reading(shocks=1)]).gut.arousal

    assert startled(0) > startled(1) > startled(2) == startled(3)
    other_hour = [make_reading(ago(days=day, hours=5), shocks=1) for day in (1, 2, 3)]
    assert look_at([*other_hour, make_reading(shocks=1)]).gut.arousal == startled(0)
