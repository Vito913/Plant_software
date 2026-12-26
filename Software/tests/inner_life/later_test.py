"""Coming back later, by itself and once, to what a talk left open."""

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.inner_life import later as subject
from src.inner_life.moment import Life
from src.inner_life.store import SqliteStore
from src.inner_life.types import LifeState, Span
from tests.inner_life.fakes import NOON, FakeMind, FakeModel, FakeWorld, make_reading
from tests.inner_life.impulses_test import alive

NEWS = {"about_plant": False, "interest": 0.5, "facts": [{"text": "they started painting the kitchen"}], "is_personal": True}
SMALL = {"about_plant": False}
GRIPPING = {"about_plant": False, "interest": 0.9}
TOLD = "I started painting the kitchen green"
SLEEP = {"action": "sleep", "minutes": 600}


def at(**span: float) -> datetime:
    return NOON + timedelta(**span)


def living(*, dice: object = None, answer: str = "Bold.", **meanings: dict[str, object]) -> Life:
    """A plant that has had time of its own before, on a rested day, and always comes back."""
    usual = {"i": NEWS, "thanks": SMALL, "making": SMALL, "why": GRIPPING, "hello": SMALL, "ok": SMALL}
    life = alive(model=FakeModel(answer), **(usual | meanings))
    life._dice = dice or (lambda key: 0.0 if key.startswith(("come back", "write first")) else 0.5)
    life.state = LifeState.newborn(at(hours=-3)).model_copy(update={"last_turn": at(hours=-3), "wakes_at": at(hours=9)})
    return life


def sleeps(life: Life, now: datetime, *acts: dict[str, object], group: object = None) -> FakeMind:
    """Let it have a time of its own, and return what it was asked."""
    mind = FakeMind(*acts, SLEEP)
    life.own_turn(now, mind=mind, world=FakeWorld(), group=group)
    return mind


def goes_quiet(life: Life, minutes: float = 25) -> None:
    """Let nothing happen for a while after a talk, with its usual time of its own just behind it."""
    sleeps(life, at(minutes=2))
    life.tick(at(minutes=minutes))


def is_woken(life: Life, now: datetime) -> bool:
    life.tick(now)
    return life.state.wakes_at <= now


def test_it_comes_back_once_to_what_they_told() -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna")
    goes_quiet(life)
    assert life.state.later.left_open[0].at == at(minutes=40)
    assert not is_woken(life, at(minutes=39))
    assert is_woken(life, at(minutes=41))
    assert "kitchen" not in life.state.wakes_because
    say = {"action": "say", "to": "Anna", "text": "Did the green work out?"}
    mind = sleeps(life, at(minutes=41), say, say)
    first, second = mind.prompts[0][1], mind.prompts[1][1]
    assert subject.MAY_COME_BACK in first
    assert f'Anna: "{TOLD}"' in first.partition(subject.MAY_COME_BACK)[2]
    assert "Speaking to people: you can now" in first
    assert subject.MAY_COME_BACK not in second  # it has said it
    assert [act.is_done for act in life.store.saved_turns[-1].acts] == [True, False, True]  # one line, not two
    assert life.state.later.left_open == ()
    assert not is_woken(life, at(minutes=60))


def test_it_may_let_it_go_and_is_then_not_woken_for_it_again() -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna")
    goes_quiet(life)
    assert is_woken(life, at(minutes=41))
    sleeps(life, at(minutes=41))
    assert not any(is_woken(life, at(minutes=minutes)) for minutes in range(42, 200, 10))


def test_once_a_day_for_each_person() -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna")
    goes_quiet(life)
    life.tick(at(minutes=41))
    sleeps(life, at(minutes=41))
    life.hear(TOLD, at(hours=2), "Anna")
    life.tick(at(hours=2, minutes=25))
    assert life.state.later.left_open == ()
    life.hear(TOLD, at(hours=3), "Ben")
    life.tick(at(hours=3, minutes=25))
    assert [one.who for one in life.state.later.left_open] == ["Ben"]


def test_chance_decides_once_and_mostly_leaves_it() -> None:
    life = living(dice=lambda key: 0.41 if key.startswith("come back") else 0.0)
    life.hear(TOLD, NOON, "Anna")
    assert life.state.later.left_open
    goes_quiet(life)
    assert life.state.later.left_open == ()
    late = living(dice=lambda key: 0.99 if key.startswith("come back when") else 0.0)
    late.hear(TOLD, NOON, "Anna")
    goes_quiet(late)
    assert at(hours=2, minutes=55) < late.state.later.left_open[0].at <= at(hours=3)


@pytest.mark.parametrize(("words", "why"), [("making pasta now", "sign"), ("why do moths love lamps", "gripped"), (TOLD, "told")])
def test_what_counts_as_open(words: str, why: str) -> None:
    life = living()
    life.hear("hello", at(minutes=-3), "Anna")
    if why == "sign":
        life._dice = lambda _: 0.0
        moment = life.hear(words, NOON, "Anna", can_nod=True)
        assert moment.reply.text is None
    else:
        life._model.broken = why == "gripped"
        life.hear(words, NOON, "Anna")
    assert [one.why for one in life.state.later.left_open] == [why]


@pytest.mark.parametrize(("words", "meaning"), [
    ("hello", SMALL),
    ("why do moths love lamps", GRIPPING),  # it had its answer
    (TOLD, NEWS | {"facts": [{"text": "they paint the kitchen", "due_hours": 5}]}),  # that has a follow-up already
    (TOLD, NEWS | {"is_secret": True}),
    (TOLD, NEWS | {"is_private": True}),
    (TOLD, NEWS | {"their_mood": -0.5}),
    (TOLD, NEWS | {"needs_help": True}),
    (TOLD, NEWS | {"may_need_help": True}),
    (TOLD, NEWS | {"leaves": True}),
    (TOLD, NEWS | {"offence": 0.6, "effect": -0.6}),
    (TOLD, NEWS | {"own_fault": 0.5}),
    (f"{TOLD}, but not now, I want some rest", NEWS),
])
def test_nothing_is_open_after_small_talk_trouble_or_a_goodbye(words: str, meaning: dict[str, object]) -> None:
    life = living(**{words.split(maxsplit=1)[0].lower(): meaning})
    life.hear(words, NOON, "Anna")
    assert life.state.later.left_open == ()


def test_nobody_without_a_name_is_come_back_to() -> None:
    life = living()
    life.hear(TOLD, NOON)
    assert life.state.later.left_open == ()


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize(("words", "meaning"), [
    ("Actually, what do you think of blue?", SMALL),
    ("Bye then", {"leaves": True}),
    ("Leave me alone for today", SMALL),
    ("That is a secret", {"is_secret": True}),
    ("Everything went wrong", {"their_mood": -0.8, "needs_help": True}),
])
def test_it_is_dropped_when_they_speak_again(words: str, meaning: dict[str, object], planned: bool) -> None:
    life = living(**{words.split(maxsplit=1)[0].strip(",").lower(): meaning})
    life.hear(TOLD, NOON, "Anna")
    if planned:
        goes_quiet(life)
        assert life.state.later.left_open[0].at
    life.hear(words, at(minutes=30 if planned else 1), "Anna")
    assert life.state.later.left_open == ()


def test_a_small_thanks_keeps_it_open_and_somebody_else_does_too() -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna")
    life.hear("thanks", at(minutes=5), "Anna")
    life.hear("hello", at(minutes=6), "Ben")
    assert [(one.who, one.what, one.last) for one in life.state.later.left_open] == [("Anna", TOLD, at(minutes=5))]


@pytest.mark.parametrize("words", [
    "ok thanks!", "Thank you so much", "haha", "Hahahaha yes", "👍", "yeah", "Thanks Ian", "dank je wel", "oké", "ja haha",
])
def test_only_thanks_and_nods_keep_it_open(words: str) -> None:
    life = living(**{words.split(maxsplit=1)[0].strip("!").lower(): SMALL})
    life.name = "Ian"
    life.hear(TOLD, NOON, "Anna")
    life.hear(words, at(minutes=1), "Anna")
    assert [one.what for one in life.state.later.left_open] == [TOLD]


@pytest.mark.parametrize("can_nod", [False, True])
@pytest.mark.parametrize("words", [
    "drop it", "let's not talk about it", "whatever, never mind", "nevermind", "laat maar", "forget I said that", "hou erover op",
    "ok solved it already", "all done now, looks great", "it's opgelost hoor", "no", "👎",
])
def test_what_somebody_closed_is_not_brought_up_again(words: str, can_nod: bool) -> None:
    life = living(dice=lambda _: 0.0, **{words.split(maxsplit=1)[0].strip(",").lower(): SMALL})
    life.hear(TOLD, NOON, "Anna")
    life.hear(words, at(minutes=1), "Anna", can_nod=can_nod)
    assert life.state.later.left_open == ()
    goes_quiet(life)
    assert not is_woken(life, at(minutes=43))


@pytest.mark.parametrize("words", ["drop it", "never mind", "I'd rather not talk about it, sorry", "laat maar zitten", "vergeet het",
                                   "daar wil ik niet over praten"])
def test_whoever_closes_a_subject_is_left_alone_for_a_day(words: str) -> None:
    life = living(**{words.split(maxsplit=1)[0].lower(): SMALL})
    life.hear(words, NOON, "Anna")
    life.hear(TOLD, at(minutes=5), "Anna")
    life.tick(at(minutes=30))
    assert life.state.later.left_open == ()


def test_whoever_asks_for_rest_is_left_alone_for_a_day() -> None:
    life = living(leave=SMALL)
    life.hear("Leave me alone please", NOON, "Anna")
    life.hear(TOLD, at(minutes=5), "Anna")
    life.tick(at(minutes=30))
    assert life.state.later.left_open == ()


@pytest.mark.parametrize("change", [
    {"unanswered": 1},
    {"spoken_times": (NOON,) * 8},
    {"talked": "quiet"},
    {"talked": "trouble"},
    {"left": "Anna"},
])
def test_every_limit_on_writing_unasked_holds(change: dict[str, object]) -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna")
    goes_quiet(life)
    if "talked" in change:
        now = at(minutes=60)
        what = {"quiet": Span(start=NOON, end=at(hours=9))} if change["talked"] == "quiet" else {"trouble": {"ben": now}}
        change = {"talked": life.state.talked.model_copy(update=what)}
    elif "left" in change:
        change = {"left": {"anna": at(minutes=30)}}
    life.state = life.state.model_copy(update=change)
    assert not is_woken(life, at(minutes=61))
    assert subject.MAY_COME_BACK not in sleeps(life, at(minutes=62)).prompts[0][1]


def test_when_it_does_not_feel_like_writing_it_stays_asleep() -> None:
    life = living(dice=lambda key: 0.99 if key.startswith("write first") else 0.0)
    life.hear(TOLD, NOON, "Anna")
    goes_quiet(life)
    assert life.state.later.left_open
    assert not is_woken(life, at(minutes=61))
    life.tick(at(minutes=102))
    assert life.state.later.left_open == ()  # too old


def test_it_does_not_come_in_between_when_others_talk() -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna")
    goes_quiet(life)
    life.hear("hello", at(minutes=38), "Ben")
    sleeps(life, at(minutes=39))
    assert not is_woken(life, at(minutes=45))
    assert is_woken(life, at(minutes=50))


def test_nothing_is_planned_into_the_night() -> None:
    evening = NOON + timedelta(hours=8, minutes=30)  # half past eight; the night begins at nine
    life = living()
    life.hear(TOLD, evening, "Anna")
    life.tick(evening + timedelta(minutes=25))
    assert life.state.later.left_open == ()


def test_without_time_of_its_own_nothing_happens() -> None:
    life = living()
    life.state = life.state.model_copy(update={"last_turn": None})
    life.hear(TOLD, NOON, "Anna")
    life.tick(at(minutes=25))
    assert life.state.later.left_open == ()


class Channel:
    """People in a channel, who have said nothing."""

    said = staticmethod(tuple)
    emoji = staticmethod(tuple)
    why_no_question = staticmethod(lambda: "not now")


@pytest.mark.parametrize("is_overheard", [False, True])
def test_what_was_said_in_private_is_not_brought_up_in_the_channel(is_overheard: bool) -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna", is_overheard=is_overheard)
    goes_quiet(life)
    life.tick(at(minutes=41))
    mind = sleeps(life, at(minutes=41), group=Channel())
    assert (subject.MAY_COME_BACK in mind.prompts[0][1]) is is_overheard
    assert not is_woken(life, at(minutes=42))  # and it does not wake up for it again and again


@pytest.mark.parametrize("planned", [False, True])
def test_what_is_forgotten_does_not_come_back(planned: bool) -> None:
    life = living()
    life.hear(TOLD, NOON, "Anna")
    if planned:
        goes_quiet(life)
    assert life.state.later.left_open
    assert life.forget("Anna", "they started painting the kitchen")
    assert life.state.later.left_open == ()
    assert "kitchen" not in life.store.state.model_dump_json()


def test_what_somebody_told_in_other_words_at_that_time_goes_too() -> None:
    dutch = "Ik schilder nu alles groen"
    life = living(ik=NEWS)
    life.hear(dutch, NOON, "Anna")
    life.hear(TOLD, at(minutes=1), "Ben")
    assert life.forget("Anna", "they started painting the kitchen")
    assert [one.who for one in life.state.later.left_open] == ["Ben"]


def test_an_older_life_still_loads() -> None:
    old = LifeState.newborn(NOON).model_dump(mode="json")
    del old["later"], old["jokes"]
    assert LifeState.model_validate(old).later.left_open == ()


def test_a_plan_survives_a_restart_and_forgetting_reaches_the_file(tmp_path: Path) -> None:
    with SqliteStore(tmp_path / "life.db", "ian") as file:
        file.add_reading(make_reading())
        life = living()
        life.store = file
        life.hear(TOLD, NOON, "Anna")
        life.tick(at(minutes=25))
        sleeps(life, at(minutes=26))  # which saves the plan
        assert file.load_state().later.left_open[0].at == at(minutes=40)
        life.forget("Anna", "they started painting the kitchen")
        assert "kitchen" not in file.load_state().model_dump_json()
