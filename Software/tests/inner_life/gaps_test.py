"""Times that were not lived, and the mild boredom that comes from quiet ones."""

from datetime import datetime, timedelta

import pytest

from src.inner_life.boredom import after_event, dullness, reason
from src.inner_life.config import Comfort, Settings
from src.inner_life.gaps import after_gap, lived
from src.inner_life.judges import RulesJudge
from src.inner_life.moment import Life
from src.inner_life.types import Event, EventKind, Freshness, LifeState, Need, Span
from src.inner_life.wants import strongest

from .fakes import NOON, FakeModel, FakeStore, WordEmbedder, make_reading


def at(**span: float) -> datetime:
    return NOON + timedelta(**span)


def bored(hours: float, **changes: object) -> float:
    state = LifeState.newborn(NOON).model_copy(update={"fresh": Freshness(updated=NOON), **changes})
    return dullness(state, at(hours=hours))


def make_life(store: FakeStore) -> Life:
    return Life(store, judge=RulesJudge(), model=FakeModel(), embedder=WordEmbedder(), comfort=Comfort.from_plant_config())


def test_only_what_overlaps_a_gap_is_not_lived() -> None:
    gaps = (Span(start=at(hours=1), end=at(hours=3)), Span(start=at(hours=5), end=at(hours=9)))
    assert lived(NOON, at(hours=6), gaps) == timedelta(hours=3)
    assert lived(at(hours=6), at(hours=8), gaps) == timedelta(0)
    assert lived(at(hours=2), NOON, gaps) == timedelta(0)


def test_boredom_grows_in_quiet_and_ends_with_something_new() -> None:
    assert dullness(LifeState.newborn(NOON), at(days=9)) == 0  # to a newborn everything is new
    grown = [bored(hours) for hours in (0, 12, 48, 200)]
    assert grown == sorted(grown)
    assert grown[0] == 0
    assert 0.6 < grown[2] < 0.7
    state = LifeState.newborn(NOON).model_copy(update={"fresh": Freshness(updated=NOON)})
    now = at(days=5)
    assert reason(state, now)[1] == pytest.approx(-0.3 * dullness(state, now))
    for kind, left in ((EventKind.QUIET, 0.94), (EventKind.WATERED, 0.79), (EventKind.CHAT, 0.44)):
        after = state.model_copy(update={"fresh": after_event(state, Event(kind=kind, time=now), now)})
        assert dullness(after, now) == pytest.approx(left, abs=0.01)


def test_boredom_never_calls_and_blames_nobody() -> None:
    state = LifeState.newborn(NOON).model_copy(update={"fresh": Freshness(updated=NOON)})
    want = next(one for one in strongest(state, at(days=60), Settings()) if one.kind == "change")
    assert want.size < Settings().want_wakes
    assert "nobody has to" in want.text


def test_a_gap_bores_nobody() -> None:
    assert bored(120, gaps=(Span(start=at(hours=10), end=at(hours=120)),)) == bored(10)


def test_a_thirst_before_a_gap_is_not_longer_for_it() -> None:
    store = FakeStore()
    life = make_life(store)
    for hour in range(4):
        store.add_reading(make_reading(at(hours=hour), soil_moisture=3))
        life.tick(at(hours=hour))
    life.sleep_through(at(hours=3), at(hours=123))
    assert store.state == life.state
    store.add_reading(make_reading(at(hours=123), soil_moisture=3))
    life.tick(at(hours=123))
    assert life._body.need(Need.WATER).unmet_hours == pytest.approx(3)
    store.add_reading(make_reading(at(hours=124), soil_moisture=35))
    life.tick(at(hours=124))
    ended = next(one for one in store.kept.values() if one.kind == "episode")
    assert ended.facts[-1].startswith("It ended after about 4 hours")


def test_a_gap_before_the_first_moment_changes_nothing() -> None:
    life = make_life(FakeStore())
    life.sleep_through(NOON, at(days=1))
    assert life.state is None
    state = after_gap(LifeState.newborn(NOON), Span(start=NOON, end=at(days=3)), exchanges_kept=0)
    assert state.exchanges == ()
