"""What one day may teach: only what it brought itself, and never past the limits."""

from datetime import datetime, timedelta

import pytest

from src.inner_life.character import after_night, settled, traits_of
from src.inner_life.config import Settings
from src.inner_life.types import NEUTRAL, Character, Event, EventKind, Influence, Moment, MoodState, Pad, Situation
from tests.inner_life.fakes import NOON, make_body

SETTINGS = Settings()
SAD = Pad(pleasure=-0.6, arousal=0.0, dominance=0.0)


def moment(time: datetime, before: Pad, after: Pad) -> Moment:
    return Moment(
        id=time.isoformat(),
        time=time,
        situation=Situation(time=time, event=Event(kind=EventKind.QUIET, time=time), body=make_body(time)),
        appraisal={"feeling": NEUTRAL, "strength": 0.0, "importance": 0.1, "emotion": "neutral"},
        mood_before=MoodState(updated=time, mood=before),
        mood_after=MoodState(updated=time, mood=after),
        feeling=NEUTRAL,
    )


def taught(*day: Moment) -> float:
    character, _ = after_night(Character(), day, day[0].time + timedelta(days=1), SETTINGS)
    return traits_of(character, SETTINGS).rest.pleasure


def test_a_sadness_of_the_day_before_does_not_count_again() -> None:
    assert taught(moment(NOON, SAD, SAD)) == 0


def test_a_day_of_one_sad_moment_counts() -> None:
    assert taught(moment(NOON, NEUTRAL, SAD)) < 0


@pytest.mark.parametrize(("born", "shift"), [(1.0, 0.1), (0.9, 0.25), (0.0, -0.1), (0.1, -0.25)])
def test_openness_stays_between_nothing_and_all(born: float, shift: float) -> None:
    character = Character(influences=(Influence(part="openness", reason="days", shift=shift, first=NOON, last=NOON),))
    settings = Settings(openness=born)
    assert traits_of(character, settings).openness == (1 if shift > 0 else 0)
    assert settled(settings, character).openness == (1 if shift > 0 else 0)
