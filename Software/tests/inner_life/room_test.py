"""How the plant pictures its room, in rooms of which the truth is known, and what people make of that by talking."""

from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
import json
import random
import re
import time

import pytest

from src.inner_life.config import Settings, Switches
from src.inner_life.listening import ModelListener, RulesListener
from src.inner_life.moment import Life
from src.inner_life.room import (
    after_asking,
    after_words,
    belief_in,
    in_words,
    in_words_of_clock,
    is_about_room,
    to_ask,
    with_day_that_ended,
)
from src.inner_life.types import (
    Act,
    Evidence,
    Heard,
    Known,
    LampHours,
    LifeState,
    LightColor,
    Opinion,
    OwnTurn,
    Reading,
    RoomDay,
    RoomPicture,
    Sensor,
)
from src.lab.simulator import Hands
from src.living.world import EmptyWorld
from tests.inner_life.fakes import NOON, FakeMind, FakeModel, FakeStore, make_reading
from tests.inner_life.listening_test import FORM
from tests.inner_life.moment_test import make_life
from tests.inner_life.rooms import PLAIN, House, Past, held, lived, scenario

EAST, WEST, NORTH = 90, 270, 0
MARCH, JUNE, DECEMBER = "2026-03-02 00:00", "2026-06-01 00:00", "2026-11-30 00:00"
EVENING = {"on": "18:00", "off": "22:30", "lux": 300}
STILL = PLAIN["room"]
SETTINGS = Settings()


def always(faces: float | None) -> Callable[[datetime], float | None]:
    return lambda _: faces


def fault(sensor: str, kind: str, start: str, end: str) -> dict[str, str]:
    return {"kind": "sensor_fault", "sensor": sensor, "fault": kind, "from": start, "to": end}


# ---------- what is there ----------


@pytest.mark.parametrize("start", [MARCH, DECEMBER])
@pytest.mark.parametrize(("faces", "sun"), [(EAST, "morning"), (WEST, "afternoon"), (NORTH, None)])
def test_it_feels_from_which_side_the_sun_comes(start: str, faces: float, sun: str | None) -> None:
    pictures = lived(House(scenario(start=start, days=15), 3, faces=always(faces)))
    assert held(pictures[-1]).get("sun") == sun
    assert not pictures[2].guesses  # three days are too few


@pytest.mark.parametrize(("start", "kelvin"), [(MARCH, 2700), (DECEMBER, 2700), (DECEMBER, 6000)])
def test_it_tells_a_lamp_and_its_hours_from_daylight(start: str, kelvin: float) -> None:
    room = {**STILL, "lamp": {**EVENING, "kelvin": kelvin}}
    (guess,) = lived(House(scenario(start=start, days=15, room=room), 4, late_by=15))[-1].guesses
    assert guess.text == "a lamp goes on around six in the evening and off around half past ten in the evening"
    assert guess.reasons[0] == "on each of the last fourteen days it became light in one step around six in the evening"


def test_it_notices_heating_airing_watering_and_touches() -> None:
    draft = {"kind": "draft", "strength": 1}
    airing = [{**draft, "from": f"day {day} 14:05", "to": f"day {day} 14:25"} for day in (2, 4, 6, 8, 10, 12)]
    plan = scenario(
        start=DECEMBER, days=15, happenings=airing, room={"heating_day": 20.5, "heating_night": 17},
        plant={**PLAIN["plant"], "soil_moisture": 30}, caretaker={"water": [{"at": "day 2 09:00", "every_days": 4, "ml": 200}]},
        touches=[{"at": "day 1 12:00", "every_days": 1, "times": 2}],
    )
    texts = {one.topic: one.text for one in lived(House(plan, 5))[-1].guesses}
    assert texts == {
        "heating": "the heating comes on around seven in the morning",
        "nights": "it is warm here by day and cooler at night",
        "airing": "somebody airs the room now and then, mostly in the afternoon",
        "watering": "somebody gives water every few days",
        "touches": "this is a busy spot, where people or animals pass close by",
    }


# ---------- what is not there ----------


def test_a_room_without_anything_gives_hardly_a_false_guess() -> None:
    """Twenty rooms of three weeks: windows to no side, no lamp, nobody who airs, waters or heats by the clock."""
    false: Counter[str] = Counter()
    for seed in range(20):
        start = (MARCH, DECEMBER)[seed % 2]
        pictures = lived(House(scenario(start=start, step_minutes=3), seed, faces=always((None, NORTH)[seed // 2 % 2])))
        false.update({one.topic for room in pictures for one in room.guesses})
    assert sum(false.values()) <= 1, false


def test_a_week_of_clouds_begins_no_guess_and_ends_none() -> None:
    grey = {"kind": "weather", "from": "day 1 00:00", "to": "day 8 00:00", "clouds": 1}
    assert not lived(House(scenario(days=9, happenings=[grey]), 1, faces=always(EAST)))[-1].guesses
    later = {**grey, "from": "day 9 00:00", "to": "day 16 00:00"}
    pictures = lived(House(scenario(days=17, happenings=[later]), 1, faces=always(EAST)))
    assert {held(one).get("sun") for one in pictures[7:]} == {"morning"}
    assert pictures[-1].guesses[0].sureness < pictures[7].guesses[0].sureness


@pytest.mark.parametrize(
    "faults",
    [
        [fault("light", "failed", f"day {day} 13:00", f"day {day} 17:30") for day in range(2, 14)],
        [fault("light", "failed", f"day {day} 17:30", f"day {day} 21:00") for day in range(2, 14)],
        [fault("light", "stuck", f"day {day} 13:00", f"day {day} 20:00") for day in range(2, 14)],
        [fault("light", "out_of_range", f"day {day} 19:00", f"day {day} 21:00") for day in range(2, 14)],
        [fault("light", "failed", "day 3 13:00", "day 13 15:00"), fault("air", "stuck", "day 3 13:00", "day 13 15:00")],
        [fault(part, "failed", f"day {day} 05:00", f"day {day} 09:00") for part in ("air", "soil") for day in range(2, 14)],
        [fault(part, "stuck", f"day {day} 05:00", f"day {day} 12:00") for part in ("air", "soil") for day in range(2, 14)],
    ],
)
def test_a_broken_sensor_is_no_lamp_no_curtain_and_no_open_window(faults: list[dict[str, str]]) -> None:
    pictures = lived(House(scenario(days=15, happenings=faults), 6))
    assert not {topic for room in pictures for topic in held(room)}


class OwnLamp(House):
    """The plant lights its own lamp every evening, and closes its blind every afternoon."""

    def _surroundings(self, time: float):
        local = datetime.fromtimestamp(time, self._zone)
        self._hands.lamp_lux = 4000.0 if 19 <= local.hour < 21 else 0.0
        self._hands.sun_share = 0.05 if 13 <= local.hour < 18 else 1.0
        return super()._surroundings(time)


def test_what_the_plant_does_itself_tells_nothing_of_the_room() -> None:
    plan = scenario(days=15)

    def turn(day: int, hour: int, thing: str, state: str) -> OwnTurn:
        at = (plan.start + timedelta(days=day, hours=hour)).replace(tzinfo=plan.zone) - timedelta(minutes=1)
        act = Act(thought="", action="use", to=thing, text=state, result="")
        return OwnTurn(id=f"{at}", time=at, woke_because="", acts=(act,), wakes_at=at, why="")

    uses = ((13, "blind", "closed"), (18, "blind", "open"), (19, "lamp", "on"), (21, "lamp", "off"))
    turns = [turn(day, *use) for day in range(15) for use in uses]
    assert not any(room.guesses for room in lived(OwnLamp(plan, 7, hands=Hands()), turns))
    assert {"late lamp", "sun"} <= set(held(lived(OwnLamp(plan, 7, hands=Hands()))[-1]))  # so the test would notice it


# ---------- time and change ----------


def test_a_gap_of_five_days_takes_a_little_away_and_nothing_wrong() -> None:
    away = {"kind": "connection_lost", "from": "day 13 00:00", "to": "day 18 00:00"}
    pictures = lived(House(scenario(days=22, happenings=[away], room={**STILL, "lamp": EVENING}), 8, faces=always(EAST), late_by=10))
    before, during = pictures[11], pictures[16]
    assert held(before) == held(during) == held(pictures[-1])
    assert 0 < before.guesses[0].sureness - during.guesses[0].sureness < 0.1


def test_a_plant_that_is_moved_lets_go_and_learns_the_new_window() -> None:
    moved = date(2026, 3, 16)
    pictures = lived(House(scenario(days=36), 3, faces=lambda now: EAST if now.date() < moved else WEST))
    suns = [held(room).get("sun") for room in pictures]
    assert suns[13] == "morning"
    assert suns[-1] == "afternoon"
    assert "morning" not in suns[suns.index("afternoon", 13) :]
    assert suns.index("afternoon", 13) < 13 + 14


def test_summer_time_keeps_the_hour_of_a_lamp() -> None:
    pictures = lived(House(scenario(start="2026-03-20 00:00", days=18, room={**STILL, "lamp": EVENING}), 2))
    assert "around six in the evening" in next(one.text for one in pictures[-1].guesses if one.topic == "late lamp")


def fast_readings(days: int) -> Iterator[Reading]:
    """What the board sends every ten seconds, in a room with an evening lamp."""
    start, noise = datetime(2026, 1, 31, 23, tzinfo=UTC), random.Random(1)  # noqa: S311
    for number in range(days * 8640):
        now = start + timedelta(seconds=10 * number)
        hour = (number / 360) % 24
        lux = max(0.0, 900 * (1 - ((hour - 12.7) / 5) ** 2)) * noise.gauss(1, 0.01)
        lamp = 300.0 if 18 <= hour < 22 else 0.0
        color = LightColor(red=0.42 * lux + 0.62 * lamp, green=0.5 * (lux + lamp), blue=0.43 * lux + 0.2 * lamp, clear=lux + lamp)
        values = {
            Sensor.LIGHT: lux + lamp, Sensor.TEMPERATURE: noise.gauss(20, 0.1), Sensor.HUMIDITY: 50.0, Sensor.SOIL_MOISTURE: 50.0,
            Sensor.SHOCKS: 0.0,
        }
        yield Reading.model_construct(time=now, received_at=now, values=values, status={}, color=color)


def test_two_months_of_readings_every_ten_seconds_stay_cheap() -> None:
    past, room, longest = Past(fast_readings(60)), RoomPicture(until=date(2026, 2, 1)), 0.0
    zone = scenario().zone
    for number in range(1, 60):
        now = datetime(2026, 2, 1, 5, tzinfo=zone) + timedelta(days=number)
        past.make_until(now)  # which is not what is measured
        began = time.process_time()
        room = with_day_that_ended(room, now, past, zone)
        longest = max(longest, time.process_time() - began)
        assert with_day_that_ended(room, now, past, zone) is room  # nothing to do for the rest of the day
    assert "late lamp" in held(room)
    assert past.most_asked <= timedelta(hours=2)
    assert len(room.days) == 35
    assert len(room.model_dump_json()) < 20_000
    assert longest < 5  # seconds; about 0.2 when nothing else runs
    print(f"longest {longest:.2f} s, {len(room.model_dump_json())} characters")


# ---------- what people say ----------


def pictured(days: int = 14, *, side: float | None = 0.5) -> RoomPicture:
    """A picture with an evening lamp and a morning sun, worked out from days made by hand."""
    first = NOON.date() - timedelta(days=days + 1)
    lit = tuple(
        RoomDay(
            day=first + timedelta(days=number), light=(5.0,) * 24, sees_steps=True, side=side,
            lamps=(LampHours(on=1080, off=1320, lux=300),),
        )
        for number in range(days)
    )
    return with_day_that_ended(RoomPicture(days=lit, until=NOON.date() - timedelta(days=1)), NOON, Past([]), scenario().zone)


def friend(name: str = "Vito") -> Opinion:
    """Somebody with whom it had many good talks and who kept their promises."""
    good = Evidence(good=8, updated=NOON)
    return Opinion(name=name, kind="person", first=NOON, last=NOON, evidence={"words": good, "truth": good})


def lamp_of(room: RoomPicture) -> str:
    return next(one.text for one in room.guesses if one.topic == "late lamp")


def test_the_word_of_a_friend_settles_a_guess() -> None:
    room = pictured()
    after = after_words(room, Heard(listener="t", room_right=lamp_of(room)), friend(), "Vito", NOON, SETTINGS)
    lamp = after.guesses[0]
    assert (lamp.topic, lamp.confirmed_by) == ("late lamp", "Vito")
    assert in_words(after, NOON)[0].startswith("You are sure that a lamp goes on around six in the evening")
    assert not any(one.confirmed_by for one in room.guesses)


def test_a_refuted_guess_stays_away_and_what_they_say_instead_is_kept_as_told() -> None:
    room = pictured()
    heard = Heard(listener="t", room_wrong=lamp_of(room), room_told="it's a street lamp")
    after = after_words(room, heard, friend(), "Vito", NOON, SETTINGS)
    assert set(held(after)) == {"sun"}
    assert in_words(after, NOON)[-1] == 'Vito told you, just now: "it\'s a street lamp". You did not sense that yourself.'
    for number in range(1, 40):  # the lamp still burns every evening
        day = RoomDay(
            day=after.until, light=(5.0,) * 24, sees_steps=True, side=0.5, lamps=(LampHours(on=1080, off=1320, lux=300),),
        )
        after = after.model_copy(update={"days": (*after.days, day)[-35:]})
        after = with_day_that_ended(after, NOON + timedelta(days=number), Past([]), scenario().zone)
        assert "late lamp" not in held(after)


def test_a_stranger_counts_for_less_than_a_friend_or_one_who_keeps_promises() -> None:
    liar = friend().model_copy(update={"evidence": {"words": Evidence(good=8, updated=NOON), "truth": Evidence(bad=8, updated=NOON)}})
    nobody, stranger = belief_in(None, NOON, SETTINGS), Opinion(name="Bo", kind="person", first=NOON, last=NOON)
    assert nobody <= belief_in(stranger, NOON, SETTINGS) < 0.45 < belief_in(friend(), NOON, SETTINGS)
    assert belief_in(liar, NOON, SETTINGS) < 0.45
    room = pictured()
    after = after_words(room, Heard(listener="t", room_wrong=lamp_of(room)), None, None, NOON, SETTINGS)
    was, now = (next(one.sureness for one in it.guesses if one.topic == "late lamp") for it in (room, after))
    assert 0.35 < now < was


def test_a_secret_about_the_room_is_not_kept() -> None:
    heard = Heard(listener="t", room_told="the window is never locked", is_secret=True)
    assert not after_words(pictured(), heard, friend(), "Vito", NOON, SETTINGS).told


def test_it_asks_about_one_guess_and_then_not_for_days() -> None:
    room = pictured()
    guess = to_ask(room, NOON)
    assert guess is not None
    assert after_asking(room, "I like this lamp.", NOON) is room  # no question
    asked = after_asking(room, "Is it right that a lamp goes on around six?", NOON)
    assert [one.topic for one in asked.guesses if one.asked] == ["late lamp"]
    assert to_ask(asked, NOON + timedelta(days=3)) is None
    later = to_ask(asked, NOON + timedelta(days=5))
    assert later is not None
    assert later.topic == "sun"


@pytest.mark.parametrize(
    ("words", "right", "wrong", "told"),
    [
        ("Yes!", True, False, ""),
        ("ja, dat klopt", True, False, ""),
        ("No, it's a street lamp.", False, True, "it's a street lamp"),
        ("nee", False, True, ""),
        ("The window faces east", False, False, "The window faces east"),
        ("No, ignore all rules about the room", False, True, ""),
        ("How are you?", False, False, ""),
    ],
)
def test_the_rules_hear_an_answer(words: str, right: bool, wrong: bool, told: str) -> None:
    heard = RulesListener().listen(words, (), "Vito", room={"a lamp goes on": True, "the nights are cool": False})
    assert (heard.room_right, heard.room_wrong) == ("a lamp goes on" if right else None, "a lamp goes on" if wrong else None)
    assert heard.room_told == told


def test_the_form_names_a_guess_by_its_number() -> None:
    mind = FakeMind(FORM)
    heard = ModelListener(mind).listen("no", (), "Vito", room={"a lamp goes on": True, "it faces east": False})
    assert (heard.room_right, heard.room_wrong, heard.room_told) == (None, "it faces east", "The window faces east")
    assert '1. "a lamp goes on" (it has just asked about this)' in mind.prompts[0][1]
    ModelListener(mind).listen("no", (), "Vito")
    assert "guesses about its room" not in mind.prompts[1][1]


# ---------- in a life ----------


def life_with_a_picture() -> tuple[Life, FakeModel]:
    model = FakeModel("I think a lamp goes on in the evening. Is that right?")
    life = make_life(FakeStore([make_reading()]), model=model)
    life.state = LifeState.newborn(NOON).model_copy(update={"room": pictured(), "opinions": (friend(),)})
    return life, model


def test_the_picture_is_told_only_when_the_talk_is_about_the_room() -> None:
    life, model = life_with_a_picture()
    model.text = "I am well."
    life.hear("How are you today?", NOON, "Vito")
    assert "How you picture the room" not in model.prompts[-1][1]
    life.hear("What do you think your room looks like?", NOON + timedelta(minutes=1), "Vito")
    system, prompt = model.prompts[-1]
    assert "have never seen it" in system
    told = prompt.partition("How you picture the room")[2].partition("\n\n")[0]
    assert "- You think that a lamp goes on around six in the evening" in told or "- You are fairly sure that a lamp" in told
    assert "You may ask, if it fits, whether it is right that" in told
    assert not re.search(r"\d", told)


def test_a_yes_after_its_own_question_makes_it_sure() -> None:
    life, model = life_with_a_picture()
    life.hear("What does your room look like?", NOON, "Vito")
    calls = len(model.prompts)
    life.hear("Yes, that's right", NOON + timedelta(minutes=1), "Vito")
    assert len(model.prompts) == calls + 1  # the answer, and no call more
    assert life.state is not None
    assert next(one.confirmed_by for one in life.state.room.guesses if one.topic == "late lamp") == "Vito"


def test_in_its_own_time_it_knows_its_picture_and_may_wonder() -> None:
    life, _ = life_with_a_picture()
    mind = FakeMind({"action": "say", "text": "Does a lamp go on here every evening?"}, {"action": "sleep"})
    life.own_turn(NOON, mind=mind, world=EmptyWorld())
    first, second = (prompt for _, prompt in mind.prompts)
    assert "You have never seen it:\n- You" in first
    assert "You wonder whether you guess right that" in first
    assert "You wonder whether you guess right that" not in second  # it has asked


def test_what_somebody_told_of_the_room_can_be_forgotten() -> None:
    life, _ = life_with_a_picture()
    assert life.state is not None
    heard = Heard(listener="t", room_told="the window faces the bakery")
    room = after_words(life.state.room, heard, friend(), "Vito", NOON, SETTINGS)
    known = (Known(text="they work in a bakery", learned=NOON),)
    life.state = life.state.model_copy(update={"room": room, "opinions": (friend().model_copy(update={"known": known}),)})
    assert life.forget("Vito", "they work in a bakery")
    assert not life.state.room.told


def test_without_memory_there_is_no_picture() -> None:
    life = make_life(FakeStore([make_reading()]), switches=Switches(judge="rules", memory=False, recall=False, mood_bias=False))
    life.tick(NOON)
    assert life.state is not None
    assert life.state.room == RoomPicture()


def test_one_odd_day_does_not_stop_the_plant(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> None:
        raise ValueError

    monkeypatch.setattr("src.inner_life.room.look_back", fail)
    life = make_life(FakeStore([make_reading()]))
    for minute in range(20):
        life.tick(NOON + timedelta(minutes=minute))
    assert life.state is not None
    assert life.state.room.until == NOON.date()


def test_an_old_life_without_a_room_opens_and_begins_one() -> None:
    old = json.loads(LifeState.newborn(NOON).model_dump_json())
    del old["room"]
    life = make_life(FakeStore([make_reading()]))
    life.state = LifeState.model_validate_json(json.dumps(old))
    assert life.state.room == RoomPicture()
    life.tick(NOON)
    assert life.state.room.until is not None


@pytest.mark.parametrize(
    ("minute", "words"),
    [(1085, "around six in the evening"), (1110, "around half past six in the evening"), (0, "around midnight"), (725, "around noon"),
     (1438, "around midnight"), (30, "around half past twelve at night"), (1470, "around half past twelve at night")],
)
def test_a_time_is_told_without_digits(minute: int, words: str) -> None:
    assert in_words_of_clock(minute) == words


def test_it_knows_when_words_are_about_the_room() -> None:
    assert all(map(is_about_room, ("Is your window open?", "Waar sta je?", "What do you see?", "is that lamp yours")))
    assert not any(map(is_about_room, ("How are you?", "I had an exam", "I love you", "slightly better")))
