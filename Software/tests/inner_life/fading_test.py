"""How memories fade, and how being recalled keeps them."""

from datetime import timedelta
from zoneinfo import ZoneInfo

import pytest

from src.inner_life.config import Settings
from src.inner_life.fading import refreshed, softened, strength_now
from src.inner_life.types import Pad

from .fakes import NOON, make_memory

SETTINGS = Settings()
DAY = timedelta(days=1)
MILD = make_memory("mild", feeling=Pad(), importance=0.0)
INTENSE = make_memory("intense", feeling=Pad(pleasure=-1, arousal=1, dominance=-1), importance=1.0)


def test_half_lives_follow_the_settings() -> None:
    assert strength_now(MILD, NOON + 30 * DAY, SETTINGS) == pytest.approx(0.5)
    assert strength_now(INTENSE, NOON + 365 * DAY, SETTINGS) == pytest.approx(0.5)


def test_size_and_importance_both_slow_the_fading() -> None:
    later = NOON + 60 * DAY
    felt = make_memory(feeling=Pad(pleasure=-1), importance=0.0)
    important = make_memory(feeling=Pad(), importance=1.0)
    assert strength_now(MILD, later, SETTINGS) < strength_now(felt, later, SETTINGS) < strength_now(INTENSE, later, SETTINGS)
    assert strength_now(MILD, later, SETTINGS) < strength_now(important, later, SETTINGS) < strength_now(INTENSE, later, SETTINGS)


def test_a_simulated_year() -> None:
    """Without recall a mild memory stops surfacing within months and an intense one lasts; recall keeps a mild one alive."""
    kept = MILD
    strengths = []
    for day in range(1, 366):
        now = NOON + day * DAY
        strengths.append(strength_now(MILD, now, SETTINGS))
        if day % 7 == 0:
            kept = refreshed(kept, now, SETTINGS)
    assert strengths == sorted(strengths, reverse=True)
    assert 90 < next(day for day, strength in enumerate(strengths, 1) if strength < SETTINGS.strength_floor) < 110
    year = NOON + 365 * DAY
    assert strength_now(INTENSE, year, SETTINGS) == pytest.approx(0.5)
    assert 1 < strength_now(kept, year, SETTINGS) <= SETTINGS.strength_ceiling
    assert kept.times_recalled == 52


def test_recall_strengthens_the_faded_strength() -> None:
    again = refreshed(MILD, NOON + 30 * DAY, SETTINGS)
    assert again.strength == pytest.approx(0.7)
    assert again.last_recalled == NOON + 30 * DAY
    assert again.times_recalled == 1
    assert again.model_copy(update={"strength": 1.0, "last_recalled": NOON, "times_recalled": 0}) == MILD


def test_recalls_within_a_day_strengthen_once() -> None:
    """Hourly recall must neither add strength each time nor push the next gain ahead of itself forever."""
    memory = MILD
    for hour in range(1, 73):
        memory = refreshed(memory, NOON + timedelta(hours=hour), SETTINGS)
    assert memory.times_recalled == 72
    assert memory.last_recalled == NOON + 3 * DAY
    assert 1.5 < memory.strength <= 1.6


def test_a_recall_too_soon_leaves_the_fading_untouched() -> None:
    soon = refreshed(MILD, NOON + timedelta(hours=5), SETTINGS)
    later = NOON + 10 * DAY
    assert strength_now(soon, later, SETTINGS) == strength_now(MILD, later, SETTINGS)


def test_strength_stops_at_the_ceiling() -> None:
    memory = INTENSE
    for day in range(1, 60):
        memory = refreshed(memory, NOON + day * DAY, SETTINGS)
        assert memory.strength <= SETTINGS.strength_ceiling
    assert memory.strength == SETTINGS.strength_ceiling


def test_a_lower_ceiling_does_not_take_strength_away() -> None:
    strong = make_memory(strength=3.0)
    now = NOON + 2 * DAY
    assert refreshed(strong, now, SETTINGS).strength == strength_now(strong, now, SETTINGS)


def test_a_clock_that_goes_backwards_changes_nothing() -> None:
    before = NOON - 40 * DAY
    assert strength_now(MILD, before, SETTINGS) == 1.0
    memory = MILD
    for _ in range(5):  # a clock that jumps to and fro must not earn strength
        memory = refreshed(refreshed(memory, before, SETTINGS), NOON, SETTINGS)
    assert strength_now(memory, NOON + 30 * DAY, SETTINGS) == pytest.approx(0.5)


def test_summer_time_does_not_add_an_hour() -> None:
    amsterdam = ZoneInfo("Europe/Amsterdam")
    start = NOON.replace(month=3, day=29).astimezone(amsterdam)  # the clock goes forward on 30 March 2025
    now = (start + timedelta(hours=24.5)).replace(tzinfo=amsterdam)  # 24.5 by the wall clock, 23.5 in reality
    assert refreshed(make_memory(time=start), now, SETTINGS).strength == 1.0


# ---------- softening ----------


def test_a_painful_memory_pulls_less_each_day_that_it_comes_back_but_never_below_the_floor() -> None:
    memory = make_memory()
    once = softened(memory, NOON, SETTINGS)
    assert once.pull == pytest.approx(0.95)
    assert softened(once, NOON + timedelta(hours=23), SETTINGS) == once
    for day in range(1, 100):
        memory = softened(memory, NOON + timedelta(days=day), SETTINGS)
    assert memory.pull == SETTINGS.softest_pull
    assert memory.model_copy(update={"pull": 1.0, "softened": None}) == make_memory()  # facts, story, feeling and strength stay


def test_a_pleasant_memory_keeps_its_pull() -> None:
    memory = make_memory(feeling=Pad(pleasure=0.4))
    assert softened(memory, NOON, SETTINGS) == memory
