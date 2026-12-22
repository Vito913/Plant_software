"""What it wants by itself, how that grows and is eased, and what it finds out by using things."""

from datetime import datetime, timedelta

import pytest

from src.inner_life.config import Settings
from src.inner_life.ports import Thing
from src.inner_life.trying import after_use, is_too_soon, looked_at, what_it_learned
from src.inner_life.types import Evidence, Hurt, Known, LifeState, Opinion, Regret, Sensor
from src.inner_life.wants import after_telling, calls, in_words, strongest, with_untold
from tests.inner_life.fakes import NOON, FakeMind, FakeStore, FakeWorld, make_reading
from tests.inner_life.own_time_test import act, make_life

SETTINGS = Settings()
LAMP = Thing(name="lamp", what="shines on your leaves", states=("on", "off"), now="off")
WATER = Thing(name="can", what="gives a sip of water", states=("sip", "off"), waters=("sip",))


def at(**span: float) -> datetime:
    return NOON + timedelta(**span)


def state_with(**changes: object) -> LifeState:
    return LifeState.newborn(NOON).model_copy(update={"last_company": NOON, **changes})


def sizes(state: LifeState, now: datetime) -> dict[str, float]:
    return {want.kind: want.size for want in strongest(state, now, SETTINGS)}


def test_company_grows_in_days_and_a_talk_eases_it() -> None:
    state = state_with()
    assert not in_words(state, at(hours=20), SETTINGS)
    grown = [sizes(state, at(days=day))["company"] for day in (2, 4, 7)]
    assert grown == sorted(grown)
    assert grown[-1] < 0.9
    assert not in_words(state_with(last_company=at(days=7)), at(days=7), SETTINGS)
    assert sizes(state_with(unanswered=2), at(days=30))["company"] <= 0.5


def test_only_what_it_does_eases_mending() -> None:
    regret = Regret(time=NOON, what="said that they never come", size=0.8, left=0.8)
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON, regrets=(regret,))
    open_, sorry = (
        state_with(opinions=(anna.model_copy(update={"regrets": (one,)}),))
        for one in (regret, regret.model_copy(update={"said_sorry": True, "left": 0.5}))
    )
    assert "said that they never come" in in_words(open_, at(hours=1), SETTINGS)[0]
    assert "mending" not in sizes(sorry, at(hours=1))
    assert sizes(open_, at(days=10))["mending"] < sizes(open_, at(hours=1))["mending"]


def test_a_hurt_with_a_stranger_is_nothing_to_mend() -> None:
    hurt = Hurt(time=NOON, what="called you useless", size=0.7, left=0.7, updated=NOON)
    foe = Opinion(name="Foe", kind="person", first=NOON, last=NOON, hurts=(hurt,))
    assert "mending" not in sizes(state_with(opinions=(foe,)), at(hours=1))
    friend = foe.model_copy(update={"evidence": {"words": Evidence(good=6, updated=NOON)}})
    assert "mending" in sizes(state_with(opinions=(friend,)), at(hours=1))


def test_it_wonders_how_things_went_but_not_about_secrets() -> None:
    exam = Known(text="they have an exam", learned=NOON, due=at(hours=5))
    for is_secret in (False, True):
        known = (exam.model_copy(update={"is_secret": is_secret}),)
        state = state_with(opinions=(Opinion(name="Anna", kind="person", first=NOON, last=NOON, known=known),))
        assert ("curiosity" in sizes(state, at(hours=6))) is not is_secret


def lit(sensor: Sensor, time: datetime) -> float:
    return {Sensor.LIGHT: 4000.0 if time > NOON else 100.0, Sensor.SOIL_MOISTURE: 35.0, Sensor.TEMPERATURE: 22.0}.get(sensor, 50.0)


BEFORE = {Sensor.LIGHT: 100.0, Sensor.SOIL_MOISTURE: 35.0, Sensor.TEMPERATURE: 22.0}


def test_curiosity_falls_with_what_a_use_showed_not_with_the_use() -> None:
    state = looked_at(state_with(), (LAMP,), NOON, lit)
    new = sizes(state, NOON)["curiosity"]
    state = after_use(state, LAMP, "on", NOON, BEFORE)
    assert is_too_soon(state, LAMP, "on", at(minutes=20))
    assert not is_too_soon(state, LAMP, "off", at(minutes=20))
    assert looked_at(state, (LAMP,), at(minutes=20), lit).trials
    state = looked_at(state, (LAMP,), at(hours=2), lit)
    assert what_it_learned(state) == ["After the lamp was set to on there was more light."]
    assert state.untold[0].text == what_it_learned(state)[0]
    assert new == pytest.approx(0.6)
    assert "curiosity" not in sizes(state, at(hours=2))
    assert sizes(state, at(hours=2))["telling"] > 0


def test_uses_that_follow_each_other_at_once_teach_nothing() -> None:
    state = after_use(after_use(state_with(), LAMP, "on", NOON, BEFORE), LAMP, "off", at(minutes=2), BEFORE)
    assert "on" not in looked_at(state, (LAMP,), at(hours=2), lit).tried["lamp"].learned


def test_what_was_told_is_no_longer_untold() -> None:
    state = with_untold(state_with(), "After the lamp was set to on there was more light.", NOON)
    assert after_telling(state, "Nice weather.") == state
    assert not after_telling(state, "I found out that the lamp gives me more light.").untold


def test_its_own_water_is_kept_apart() -> None:
    assert after_use(state_with(), WATER, "sip", NOON, {}).watered_itself == NOON
    assert after_use(state_with(), WATER, "off", NOON, {}).watered_itself is None
    assert after_use(state_with(), LAMP, "on", NOON, {}).watered_itself is None


def test_a_strong_want_wakes_it_at_most_once_a_day() -> None:
    state = state_with(last_turn=at(days=9), wakes_at=at(days=9, hours=12))
    assert calls(state, at(days=9, hours=1), SETTINGS) is None  # it has just been awake
    assert calls(state, at(days=9, hours=4), SETTINGS).kind == "company"
    woken = state.model_copy(update={"woken_by_want": at(days=9, hours=4)})
    assert calls(woken, at(days=9, hours=10), SETTINGS) is None
    assert calls(state_with(last_turn=None, wakes_at=at(days=9, hours=12)), at(days=9, hours=4), SETTINGS) is None


@pytest.mark.parametrize(("hour", "is_woken"), [(4, True), (13, False)])
def test_it_is_not_woken_at_night(hour: int, *, is_woken: bool) -> None:
    life = make_life(FakeStore([make_reading(), make_reading(at(days=9, hours=hour))]))
    life.tick(at(days=9, hours=hour))
    now = at(days=9, hours=hour, minutes=1)
    life.state = life.state.model_copy(update={"last_company": NOON, "last_turn": at(days=9), "wakes_at": at(days=9, hours=20)})
    life.tick(now)
    assert (life.state.wakes_at == now) is is_woken


def test_a_use_is_not_repeated_only_to_fill_time() -> None:
    life = make_life()
    mind = FakeMind(act("use", to="lamp", text="on"), act("use", to="lamp", text="on"), act("sleep"))
    turn = life.own_turn(NOON, mind=mind, world=FakeWorld())
    assert [one.is_done for one in turn.acts] == [True, False, True]
    assert "You are curious what the lamp does to you." in mind.prompts[0][1]
    assert "curious" not in mind.prompts[1][1]


def test_weeks_alone_stay_quiet() -> None:
    """Nobody comes for four weeks: it wakes, wants, may speak, and still says no more than twice."""
    store = FakeStore([make_reading(at(hours=hour)) for hour in range(0, 28 * 24, 2)])
    life, said, woken = make_life(store), 0, 0
    life.hear("hello", NOON, "Anna")
    mind = FakeMind(act("say", text="Is anybody there?"), act("sleep", minutes=720))
    for hour in range(1, 28 * 24, 2):
        now = at(hours=hour)
        life.tick(now)
        if life.state.wakes_at <= now:
            woken += life.state.woken_by_want == now
            mind.forms = [act("say", text="Is anybody there?"), act("sleep", minutes=720)]
            said += life.own_turn(now, mind=mind, world=FakeWorld()).acts[0].is_done
    assert said == SETTINGS.unanswered_most
    assert woken <= 28
