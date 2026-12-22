"""What people say about the room: what is a secret stays one. And a clock that is set back does not count days twice."""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.inner_life.config import Settings
from src.inner_life.room import after_words, belief_in, in_words, with_day_that_ended, worked_out
from src.inner_life.types import Evidence, Heard, Opinion, RoomDay, RoomPicture
from tests.inner_life.fakes import NOON

SETTINGS = Settings()
ZONE = ZoneInfo("Europe/Amsterdam")
VITO = Opinion(name="Vito", kind="person", first=NOON, last=NOON, evidence={"words": Evidence(good=20, updated=NOON)})
SECRET = Heard(listener="t", is_secret=True)


class NoHistory:
    """A life of which no readings and no turns are left."""

    def between(self, start: datetime, end: datetime) -> list:  # noqa: PLR6301
        return []

    def turns(self, limit: int) -> list:  # noqa: PLR6301
        return []


def touched(first: date, count: int) -> tuple[RoomDay, ...]:
    return tuple(RoomDay(day=first + timedelta(days=number), touches=2) for number in range(count))


def busy() -> RoomPicture:
    return worked_out(RoomPicture(days=touched(NOON.date() - timedelta(days=14), 14), until=NOON.date()), NOON)


def test_a_secret_takes_back_what_the_same_person_just_told_of_the_room() -> None:
    told = after_words(RoomPicture(), Heard(listener="t", room_told="the back window never locks"), VITO, "Vito", NOON, SETTINGS)
    told = after_words(told, Heard(listener="t", room_told="the desk is oak"), None, "Ben", NOON, SETTINGS)
    soon = after_words(told, SECRET, VITO, "vito", NOON + timedelta(minutes=2), SETTINGS)
    assert [one.text for one in soon.told] == ["the desk is oak"]
    assert len(after_words(told, SECRET, VITO, "Vito", NOON + timedelta(hours=2), SETTINGS).told) == 2


@pytest.mark.parametrize("answer", ["room_right", "room_wrong"])
def test_a_secret_answer_about_a_guess_is_not_kept(answer: str) -> None:
    room = busy()
    (guess,) = room.guesses
    after = after_words(room, Heard(listener="t", is_secret=True, **{answer: guess.text}), VITO, "Vito", NOON, SETTINGS)
    assert after == room


def test_an_answer_that_is_made_a_secret_just_after_it_no_longer_names_them() -> None:
    room = busy()
    room = after_words(room, Heard(listener="t", room_right=room.guesses[0].text), VITO, "Vito", NOON, SETTINGS)
    assert "Vito" in in_words(room, NOON)[0]
    after = after_words(room, SECRET, VITO, "Vito", NOON + timedelta(minutes=1), SETTINGS)
    assert not after.answers
    assert "Vito" not in " ".join(in_words(after, NOON))


def test_days_are_not_counted_twice_after_the_clock_is_set_back() -> None:
    first = date(2026, 5, 1)
    room = RoomPicture(days=touched(first, 30), until=first + timedelta(days=30), since={"touches": first + timedelta(days=25)})
    now = datetime(2026, 5, 20, 12, tzinfo=UTC)
    room = with_day_that_ended(room, now, NoHistory(), ZONE)
    assert room.until == now.date()
    assert [one.day for one in room.days] == [first + timedelta(days=number) for number in range(19)]
    assert room.since == {"touches": now.date()}
    room = with_day_that_ended(room, now + timedelta(days=1), NoHistory(), ZONE)
    assert len({one.day for one in room.days}) == len(room.days)


def test_a_plant_that_trusts_no_stranger_can_still_weigh_words() -> None:
    settings = Settings(openness=0)
    assert belief_in(None, NOON, settings) == 0
    assert 0 < belief_in(VITO, NOON, settings) <= 1
