"""What the plant lets others see of its feelings, and the lies that it chooses to tell."""

from datetime import timedelta

import pytest

from src.inner_life.config import Switches
from src.inner_life.impulses import Impulse
from src.inner_life.moment import Life
from src.inner_life.response import read_prompt
from src.inner_life.showing import Choice, after_choosing, choose, openness, shown_to_all, toned_down
from src.inner_life.types import Lie, LifeState, Pad
from src.living.views import why
from tests.inner_life.fakes import NOON, FakeStore, make_reading
from tests.inner_life.impulses_test import INSULT, JOKE, SMALL, SORRY, heard
from tests.inner_life.people_test import Script, make_life

LOW, VERY_LOW = Pad(pleasure=-0.4, arousal=0.3), Pad(pleasure=-0.8, arousal=0.7, dominance=-0.5)
HOW, JOKES = (Impulse("say how it is", 1.0),), (Impulse("tease back", 1.0),)


def chosen(feeling: Pad = LOW, *, liked: float = 0.5, chance: float = 0.9, wants: tuple[Impulse, ...] = HOW, words: str = "how are you?",
           state: LifeState | None = None, is_group: bool = False, disliked: tuple[str, ...] = (), **meaning: object) -> Choice | None:
    state = state or LifeState.newborn(NOON).model_copy(update={"talks_with": "Anna"})
    return choose(heard(**meaning), words, feeling, state, NOON, wants=wants, liked=liked, sore=0.0, is_group=is_group, chance=chance,
                  disliked=disliked)


def lied(about: str = "feeling", **changes: object) -> LifeState:
    lie = Lie(time=NOON - timedelta(hours=1), to="anna", about=about, truth="It felt sad.", said="All good!").model_copy(update=changes)
    return LifeState.newborn(NOON).model_copy(update={"talks_with": "Anna", "lies": (lie,)})


def hiding(chance: float, **meanings: dict[str, object]) -> Life:
    life = make_life(Script(**meanings), store=FakeStore([make_reading()]), dice=lambda _: chance)
    life.switches = Switches(judge="rules", talking=True, impulses=True, own_mind=True, hides=True)
    return life


# ---------- choosing ----------


def test_it_is_more_open_with_friends_in_private_and_when_asked_again() -> None:
    stranger = openness(0.5, 0.0, is_group=False)
    assert openness(1.0, 0.0, is_group=False) > stranger > openness(0.5, 0.0, is_group=True) > openness(0.2, 0.5, is_group=True)
    assert openness(0.5, 0.0, is_group=False, is_again=True) > stranger


def test_only_what_is_unpleasant_is_held_back_and_a_strong_feeling_slips_through() -> None:
    glad = Pad(pleasure=0.5, arousal=0.4)
    assert toned_down(glad, 0.0) == glad
    assert toned_down(LOW, 0.0).size == 0
    assert 0 < toned_down(VERY_LOW, 0.0).size < VERY_LOW.size
    assert LOW.size > shown_to_all(LOW).size > 0


@pytest.mark.parametrize(("liked", "chance", "way"), [(1.0, 0.0, "open"), (0.5, 0.9, "plays down"), (0.5, 0.1, "lies")])
def test_asked_how_it_is_it_says_it_plays_it_down_or_lies(liked: float, chance: float, way: str) -> None:
    assert chosen(liked=liked, chance=chance).shown.way == way


def test_a_good_mood_is_nothing_to_lie_about() -> None:
    assert chosen(Pad(pleasure=0.4), chance=0.0).shown.way == "open"


@pytest.mark.parametrize("meaning", [{"needs_help": True}, {"may_need_help": True}, {"own_fault": 0.6}, {"leaves": True}])
def test_whoever_is_in_trouble_or_hurt_by_it_is_never_lied_to(meaning: dict[str, object]) -> None:
    assert chosen(chance=0.0, **meaning) is None


def test_a_hurt_that_still_shows_is_hidden_also_when_the_mood_is_better_again() -> None:
    state = LifeState.newborn(NOON).model_copy(update={"talks_with": "Tom"})
    found = choose(heard(), "are we good?", Pad(pleasure=0.1), state, NOON, wants=HOW, liked=0.4, sore=0.5, is_group=True, chance=0.9)
    assert found.is_hidden


def test_what_it_thinks_of_somebody_stays_vague_in_company() -> None:
    found = chosen(wants=(Impulse("say your view", 1.0),), is_group=True, disliked=("Ben was rude.",))
    assert (found.shown.way, found.wants[0].name, found.is_hidden) == ("plays down", "keep it vague", False)
    assert chosen(wants=(Impulse("say your view", 1.0),), liked=1.0, disliked=("Ben was rude.",)).shown.way == "open"


def test_it_spares_somebody_and_pulls_a_leg_once_a_day() -> None:
    spared = chosen(wants=(Impulse("say your view", 1.0),), chance=0.1, disliked=("Ben was rude.",))
    assert (spared.shown.about, spared.truth) == ("somebody", "Ben was rude.")
    assert chosen(Pad(), wants=JOKES, chance=0.01).shown.about == "play"
    assert chosen(Pad(), wants=JOKES, chance=0.01, state=lied("play")).shown.way == "open"


# ---------- afterwards ----------


def test_it_stays_with_a_lie_or_owns_up_to_it_once() -> None:
    kept = chosen(words="really?", wants=(), state=lied())
    assert not kept.owns_up
    assert read_prompt("impulses.md", "stay with it") in kept.extra[0]
    told = chosen(words="really?", wants=(), state=lied(), liked=1.0)
    assert told.owns_up
    assert "It felt sad." in told.extra[0]
    after = after_choosing(lied(), told, "Fine, I was sad.", NOON)
    assert after.lies[0].owned == NOON
    assert chosen(words="really?", wants=(), state=after, liked=1.0).extra == ()


def test_a_lie_to_somebody_else_does_not_come_up() -> None:
    assert chosen(words="really?", wants=(), state=lied(to="ben"), liked=1.0).extra == ()


def test_nothing_is_kept_when_it_said_nothing() -> None:
    state = LifeState.newborn(NOON)
    assert after_choosing(state, chosen(chance=0.0), None, NOON).lies == ()


# ---------- in a whole life ----------


def test_a_lie_is_kept_with_the_truth_and_the_model_is_not_told_how_it_is() -> None:
    life = hiding(0.0, useless=INSULT, how=SMALL)
    for minute in range(3):
        life.hear("useless thing", NOON + timedelta(minutes=minute), "Anna")
    moment = life.hear("how are you?", NOON + timedelta(minutes=4), "Anna")
    system, prompt = life._model.prompts[-1]
    assert moment.shown.way == "lies"
    assert moment.feeling.pleasure < moment.shown.feeling.pleasure
    assert read_prompt("impulses.md", "keep it from them") in prompt
    assert "What you feel now" not in prompt
    assert "Where that feeling comes from" not in prompt
    assert "What you think of them" not in prompt
    assert read_prompt("persona.md", "with feelings") not in system
    (lie,) = life.state.lies
    assert (lie.to, lie.said) == ("anna", moment.reply.text)
    assert "It felt" in lie.truth
    steps = {step["title"]: step["lines"] for step in why(moment)["steps"]}
    assert "lie of its own" in steps["What it let them see"][0]


def test_asked_to_be_honest_it_may_stay_with_its_lie() -> None:
    life = hiding(0.9, honest=SMALL | {"asks_view": True})
    life.state = lied().model_copy(update={"talks_with": None})
    life.hear("honest answer please, really?", NOON + timedelta(minutes=1), "Anna")
    prompt = life._model.prompts[-1][1]
    assert read_prompt("impulses.md", "stay with it") in prompt
    assert read_prompt("impulses.md", "answer first") not in prompt


def test_asked_by_somebody_else_it_does_not_tell_on_whoever_hurt_it() -> None:
    life = hiding(0.9, useless=INSULT, think=SMALL)
    for minute in range(3):
        life.hear("useless thing", NOON + timedelta(minutes=minute), "Tom", is_overheard=True)
    moment = life.hear("ian what do you think of tom?", NOON + timedelta(minutes=4), "Sam", is_overheard=True)
    prompt = life._model.prompts[-1][1]
    assert (moment.shown.about, moment.shown.way) == ("somebody", "plays down")
    assert read_prompt("impulses.md", "keep it vague") in prompt


def test_an_open_friend_hears_it_and_without_the_switch_nothing_changes() -> None:
    life = hiding(0.0, useless=INSULT, how=SMALL)
    life.switches = Switches(judge="rules", talking=True, impulses=True, own_mind=True)
    life.hear("useless thing", NOON, "Anna")
    moment = life.hear("how are you?", NOON + timedelta(minutes=1), "Anna")
    assert moment.shown is None
    assert "What you feel now" in life._model.prompts[-1][1]


def test_what_is_forgotten_takes_the_lies_with_it() -> None:
    life = hiding(0.0, useless=INSULT, how=SMALL, lol=JOKE, sorry=SORRY)
    life.hear("useless thing", NOON, "Anna")
    life.hear("how are you?", NOON + timedelta(minutes=1), "Anna")
    assert life.state.lies
    life.forget_everything("Anna")
    assert not life.state.lies
