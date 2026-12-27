"""Whose turn it is: the next words of somebody whom the plant waits for are for the plant, also hours later."""

from datetime import timedelta

import pytest

from src.inner_life.awaiting import WAITS, leaves_the_turn
from src.inner_life.moment import Life
from src.inner_life.talking import OVERHEARD_REASON
from src.inner_life.types import LifeState, Moment
from tests.inner_life.fakes import NOON, FakeModel
from tests.inner_life.people_test import Script, at, make_life

BESIDE = {"is_for_plant": False, "joining": "stay out"}
YOU_FIRST = "maybe, but the curse still stings. you go first, I'll guess."
TURN = "no, you go first"


def there(life: Life, text: str, who: str = "Anna", *, is_addressed: bool = False, to: str | None = None, **later: float) -> Moment:
    """Say something in the channel with everybody."""
    return life.hear(text, at(**later), who, is_overheard=True, is_vouched=True, is_addressed=is_addressed, to=to)


def asked(answer: str = YOU_FIRST, **heard: dict[str, object]) -> Life:
    """A life in which the plant has just answered Anna in the channel. The listener takes all that follows for words to others."""
    meant = {"no": BESIDE, "nice": BESIDE, "anyone": BESIDE | {"asks_everybody": True}} | heard
    life = make_life(Script(**meant), model=FakeModel(answer))
    there(life, "can we play something?", is_addressed=True)
    return life


def is_heard(moment: Moment) -> bool:
    return moment.heard.is_for_plant and moment.reply.reason != OVERHEARD_REASON


@pytest.mark.parametrize("text", [
    YOU_FIRST, "Your turn!", "Sure, you start.", "What would you like to know?", "Jij begint.", "Jouw beurt 🌱", "Ready when you are.",
    "Is it red? 🌱",
])
def test_a_question_or_a_turn_that_it_gives_leaves_the_turn_with_them(text: str) -> None:
    assert leaves_the_turn(text)


@pytest.mark.parametrize("text", ["I'm doing alright.", "Why? Because I like it.", "You started it with that question.", "It is my turn."])
def test_other_words_do_not(text: str) -> None:
    assert not leaves_the_turn(text)


@pytest.mark.parametrize("hours", [0.2, 3.5, 11])
def test_the_next_words_of_whom_it_waits_for_are_for_it(hours: float) -> None:
    assert is_heard(there(asked(), TURN, hours=hours))


def test_it_still_knows_what_it_waited_for_when_the_talk_was_over() -> None:
    life = asked()
    for minutes in (30, 100, 200):
        life.tick(at(minutes=minutes))
    assert not life.state.talk
    there(life, TURN, hours=3.5)
    assert YOU_FIRST in life._listener.talks[-1]
    prompt = life._model.prompts[-1][1]
    assert "can we play something?" in prompt
    assert YOU_FIRST in prompt


def test_it_waits_across_a_restart() -> None:
    life = asked()
    life.state = LifeState.model_validate_json(life.state.model_dump_json())
    assert is_heard(there(life, TURN, hours=3.5))


def test_it_waits_for_nothing_when_its_words_left_nothing_open() -> None:
    assert not is_heard(there(asked("That sounds nice."), TURN, hours=3.5))


def test_it_does_not_wait_for_ever() -> None:
    assert not is_heard(there(asked(), TURN, hours=WAITS / timedelta(hours=1) + 0.1))


def test_words_to_somebody_else_or_everybody_are_not_for_it() -> None:
    assert not is_heard(there(asked(), TURN, to="Ben", hours=2))
    assert not is_heard(there(asked(), "Anyone up for pizza?", hours=2))


def test_words_that_call_somebody_else_by_name_are_left_to_the_listener() -> None:
    life = asked()
    there(life, "hello", "Ben", is_addressed=True, hours=1)
    life._model.text = YOU_FIRST
    there(life, "hello", is_addressed=True, hours=1.1)
    assert not is_heard(there(life, "no, see you there Ben", hours=4))
    assert YOU_FIRST in life._listener.talks[-1]


def test_somebody_else_is_not_whom_it_waits_for() -> None:
    assert not is_heard(there(asked(), TURN, "Ben", hours=2))


def test_when_others_wrote_in_between_the_listener_decides_and_knows_what_it_asked() -> None:
    life = asked()
    there(life, "nice weather", "Ben", hours=2)
    assert not is_heard(there(life, TURN, hours=2.1))
    assert YOU_FIRST in life._listener.talks[-1]


def test_it_waits_no_longer_once_they_answered_or_left() -> None:
    life = asked(ok={}, bye={"leaves": True})
    life._model.text = "Good."
    there(life, "ok, a cat", hours=2)
    assert not is_heard(there(life, TURN, hours=5))
    life = asked(bye={"leaves": True})
    there(life, "bye", hours=2)
    assert not is_heard(there(life, TURN, hours=5))


def test_what_is_forgotten_is_not_waited_for() -> None:
    life = asked(forget={"asks_to_forget": True})
    there(life, "Forget everything about me", is_addressed=True, minutes=5)
    assert "can we play something?" not in life.state.model_dump_json()


def test_what_becomes_a_secret_stays_one_while_it_waits() -> None:
    life = asked(psst={"is_secret": True, "is_personal": True, "gist": "asked to keep it between them"})
    there(life, "psst, keep that a secret", minutes=1)
    assert all(line.is_private for one in life.state.awaited for line in one.lines)
    assert all(line.is_private for line in life.state.talk if line.who == "Anna")


def test_words_apart_from_the_channel_are_not_waited_for_there() -> None:
    life = make_life(Script(no=BESIDE), model=FakeModel(YOU_FIRST))
    life.hear("can we play something?", NOON, "Anna", is_vouched=True)
    assert not is_heard(there(life, TURN, hours=3.5))
