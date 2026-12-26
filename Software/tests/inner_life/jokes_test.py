"""Running jokes: what is kept of them, and when one comes back."""

from datetime import datetime, timedelta

import pytest

from src.inner_life import jokes as subject
from src.inner_life.moment import Life
from src.inner_life.types import Joke, LifeState
from tests.inner_life.fakes import NOON, FakeModel
from tests.inner_life.impulses_test import alive

ASKS = {"about_plant": False, "interest": 0.4}
FUNNY = {"about_plant": False, "fun": 0.6}
SMALL = {"about_plant": False}
QUESTION, ANSWER = "sushi or tacos", "tacos. sushi is cold rice in a coat"
DAY = timedelta(days=1)
PINEAPPLE = "pineapple is the greatest food, admit it"
USUAL = {"sushi": ASKS, "haha": FUNNY, "pineapple": FUNNY, "tacos": FUNNY, "hey": SMALL, "books": ASKS, "ok": SMALL}


def at(**span: float) -> datetime:
    return NOON + timedelta(**span)


def living(answer: str = ANSWER, **meanings: dict[str, object]) -> Life:
    """A plant that is reminded of a joke whenever one fits."""
    life = alive(model=FakeModel(answer), **(USUAL | meanings))
    life.name = "Ian"
    life._dice = lambda key: 0.0 if key.startswith("joke") else 0.6
    return life


def laughed(*, is_overheard: bool = False, others: tuple[str, ...] = (), **meanings: dict[str, object]) -> Life:
    """Anna laughed at something that it said to her."""
    life = living(**meanings)
    for place, who in enumerate(others):
        life.hear("hey", at(minutes=-9 + place), who, is_overheard=is_overheard)
    life.hear(QUESTION, NOON, "Anna", is_overheard=is_overheard)
    life.hear("haha", at(minutes=1), "Anna", is_overheard=is_overheard)
    return life


def told(life: Life, text: str, now: datetime, who: str = "Anna", **how: bool) -> str | None:
    """What it is told of a joke when somebody says something."""
    life._model.prompts.clear()
    life.hear(text, now, who, **how)
    found = [part for part in life._model.prompts[-1][1].split("\n\n") if part.startswith("Something about which")]
    return found[0] if found else None


# ---------- keeping them ----------


def test_what_made_somebody_laugh_is_kept() -> None:
    joke, = laughed().state.jokes
    assert (joke.who, joke.theirs, joke.mine, joke.laughs) == ("Anna", QUESTION, ANSWER, 1)
    assert set(joke.about) == {"sushi", "tacos"}


@pytest.mark.parametrize("text", [
    "haha", "HAHAHA ok", "lmaooo ok that was good", "lol a coin, really", "😂😂", "omg haha", "you got me", "ok good one", "je hebt me",
    "hihi", "that was hilarious", "hahaha die is goed",
])
def test_this_is_laughing(text: str) -> None:
    assert subject.laughs(text)


@pytest.mark.parametrize("text", [
    "you sound grumpy today lol", "lol relax im joking", "you got me a gift", "it got me thinking", "not funny", "haha not funny",
    "is that a good one?", "goeie vraag", "I had a ham sandwich", "hello",
])
def test_this_is_not(text: str) -> None:
    assert not subject.laughs(text)


@pytest.mark.parametrize("meaning", [
    {"their_mood": -0.5}, {"offence": 0.5}, {"is_secret": True}, {"is_private": True}, {"needs_help": True}, {"may_need_help": True},
])
def test_nothing_sad_unkind_or_secret_becomes_a_joke(meaning: dict[str, object]) -> None:
    assert laughed(sushi=ASKS | meaning).state.jokes == ()
    assert laughed(haha=FUNNY | meaning).state.jokes == ()


def test_a_laugh_long_after_or_at_words_to_somebody_else_is_none_of_its_own() -> None:
    life = living()
    life.hear(QUESTION, NOON, "Anna", is_overheard=True)
    life.hear("haha", at(minutes=1), "Ben", is_overheard=True)
    life.hear("haha", at(minutes=30), "Anna", is_overheard=True)
    assert life.state.jokes == ()


def test_a_playful_line_is_a_joke_once_it_comes_back_in_another_talk() -> None:
    life = living("never on a pizza")
    life.hear(PINEAPPLE, NOON, "Tom")
    life.hear("pineapple again", at(minutes=5), "Tom")
    assert life.state.jokes[0].came_back == 1
    assert told(life, "pineapple time", NOON + 2 * DAY, "Tom") is None  # it was no joke before this
    joke, = life.state.jokes
    assert (joke.came_back, joke.about) == (2, ("pineapple",))
    assert "never on a pizza" in told(life, "pineapple forever", NOON + 4 * DAY, "Tom")


def test_only_a_few_are_kept_for_each_person_and_the_weakest_go() -> None:
    life = living()
    jokes = tuple(
        Joke(who="Anna", theirs=f"{word} one", mine="ha", about=(word,), time=at(hours=-place), last=at(hours=-place), laughs=laughs)
        for place, (word, laughs) in enumerate(
            [("cheese", 3), ("moths", 1), ("spoons", 2), ("trains", 2), ("socks", 2), ("ducks", 2)], 1,
        )
    )
    life.state = LifeState.newborn(at(hours=-9)).model_copy(update={"jokes": jokes})
    life.hear(QUESTION, NOON, "Anna")
    life.hear("haha", at(minutes=1), "Anna")
    about = {word for one in life.state.jokes for word in one.about}
    assert len(life.state.jokes) == subject.KEPT
    assert "moths" not in about
    assert {"cheese", "sushi"} <= about


def test_words_that_are_in_any_talk_make_no_joke() -> None:
    life = living("sure")
    life.hear("pineapple", NOON, "Tom")
    life.state = life.state.model_copy(update={"jokes": ()})
    life._listener.heard["no"] = FUNNY
    for day in range(1, 4):
        life.hear("no way haha, 8 of them, fun", NOON + day * DAY, "Tom")
    assert life.state.jokes == ()


# ---------- bringing one back ----------


def test_it_comes_back_when_the_talk_is_about_it_and_then_rests() -> None:
    life = laughed()
    line = told(life, "tacos tonight", NOON + DAY)
    assert QUESTION in line
    assert ANSWER in line
    assert "never explain it" in line
    assert life.state.jokes[0].used == 1
    assert told(life, "tacos tonight", NOON + DAY + timedelta(minutes=2)) is None
    assert told(life, "tacos tonight", NOON + DAY + timedelta(hours=12)) is None


def test_it_comes_back_at_a_mere_hello_but_not_out_of_nowhere() -> None:
    assert told(laughed(), "hey ian", NOON + DAY)
    assert told(laughed(), "books or films", NOON + DAY) is None
    assert told(laughed(), "hey what is the best train", NOON + DAY) is None
    life = laughed()
    life.hear("books or films", NOON + DAY, "Anna")
    assert told(life, "hey ian", NOON + DAY + timedelta(minutes=1)) is None  # in the middle of a talk


def test_mostly_it_is_not_reminded() -> None:
    life = laughed()
    life._dice = lambda key: 0.51 if key.startswith("joke") else 0.6  # half of the time its day comes first, so a half is a quarter
    assert told(life, "tacos tonight", NOON + DAY) is None
    life = laughed()
    life._dice = lambda key: 0.0 if key.startswith("joke") else 0.4  # it could have news of its day now
    assert told(life, "tacos tonight", NOON + DAY) is None


def test_in_the_middle_of_a_talk_it_is_reminded_one_time_in_four() -> None:
    for chance, comes in ((0.24, True), (0.26, False)):
        life = laughed()
        life.hear("books or films", NOON + DAY, "Anna")
        life._dice = lambda key, chance=chance: chance if key.startswith("joke") else 0.6
        assert (told(life, "tacos tonight", NOON + DAY + timedelta(minutes=1)) is not None) is comes


@pytest.mark.parametrize("meaning", [
    {"their_mood": -0.5}, {"needs_help": True}, {"may_need_help": True}, {"offence": 0.4}, {"leaves": True}, {"is_private": True},
    {"own_fault": 0.5}, {"apology": 0.5}, {"fun": 0.0, "interest": 0.8},
])
def test_only_light_talk_brings_one_back(meaning: dict[str, object]) -> None:
    assert told(laughed(tacos=FUNNY | meaning), "tacos tonight", NOON + DAY) is None


def test_not_just_after_trouble() -> None:
    life = laughed(everything={"their_mood": -0.8, "needs_help": True})
    life.hear("Everything went wrong", NOON + DAY, "Anna")
    assert told(life, "tacos tonight", NOON + DAY + timedelta(minutes=5)) is None


def test_a_joke_that_nobody_laughs_at_rests_longer_and_the_second_time_it_is_gone() -> None:
    life = laughed()
    assert told(life, "tacos tonight", NOON + DAY)
    life.hear("ok", NOON + DAY + timedelta(minutes=1), "Anna")
    assert life.state.jokes[0].misses == 1
    assert told(life, "tacos tonight", NOON + 3 * DAY) is None
    # Bringing it up made it fresh again, so it rests from there
    assert told(life, "tacos tonight", NOON + 8 * DAY)
    life.hear("ok", NOON + 8 * DAY + timedelta(minutes=30), "Anna")
    assert life.state.jokes == ()


def test_a_joke_that_lands_again_is_stronger() -> None:
    life = laughed()
    told(life, "tacos tonight", NOON + DAY)
    life.hear("haha", NOON + DAY + timedelta(minutes=1), "Anna")
    joke, = life.state.jokes
    assert (joke.misses, joke.awaits) == (0, False)
    assert joke.laughs == 2


def test_a_joke_that_hurts_is_dropped_at_once() -> None:
    life = laughed(stop={"offence": 0.4, "effect": -0.5, "own_fault": 0.5})
    told(life, "tacos tonight", NOON + DAY)
    life.hear("Stop it, that is mean", NOON + DAY + timedelta(minutes=1), "Anna")
    assert life.state.jokes == ()


# ---------- whose it is ----------


def test_nobody_else_is_told_a_joke_unless_they_were_there() -> None:
    life = laughed(is_overheard=True, others=("Ben",))
    assert told(life, "tacos tonight", NOON + DAY, "Mila", is_overheard=True) is None
    assert told(life, "tacos tonight", NOON + DAY, "Ben") is None  # not in private either
    line = told(life, "tacos tonight", NOON + DAY, "Ben", is_overheard=True)
    assert "you and Anna laugh" in line
    assert told(life, "tacos tonight", NOON + DAY, None, is_overheard=True) is None


def test_a_joke_from_between_two_does_not_come_out_in_the_channel() -> None:
    assert told(laughed(), "tacos tonight", NOON + DAY, is_overheard=True) is None
    assert told(laughed(), "tacos tonight", NOON + DAY)


def test_a_joke_about_their_own_life_is_only_for_them() -> None:
    own = ASKS | {"is_personal": True, "facts": [{"text": "they eat sushi every week"}]}
    life = laughed(sushi=own, is_overheard=True, others=("Ben",))
    assert life.state.jokes[0].is_personal
    assert told(life, "tacos tonight", NOON + DAY, "Ben", is_overheard=True) is None
    assert told(life, "tacos tonight", NOON + DAY, "Anna", is_overheard=True)


def test_one_about_their_own_life_does_not_come_up_at_a_hello_where_others_read_along() -> None:
    own = ASKS | {"is_personal": True, "facts": [{"text": "they eat sushi every week"}]}
    assert told(laughed(sushi=own, is_overheard=True), "hey ian", NOON + DAY, is_overheard=True) is None
    assert told(laughed(sushi=own), "hey ian", NOON + DAY)


def test_a_joke_stays_where_the_words_were_said_wherever_they_laugh() -> None:
    life = living()
    life.hear("hey", at(minutes=-3), "Ben", is_overheard=True)
    life.hear(QUESTION, NOON, "Anna")
    life.hear("haha", at(minutes=2), "Anna", is_overheard=True)
    joke, = life.state.jokes
    assert (joke.is_open, joke.there) == (False, ())
    assert told(life, "tacos tonight", NOON + 2 * DAY, "Ben", is_overheard=True) is None
    assert told(life, "tacos tonight", NOON + 2 * DAY + timedelta(minutes=3), is_overheard=True) is None
    assert told(life, "tacos tonight", NOON + 3 * DAY)


def test_a_line_of_an_earlier_version_counts_as_private() -> None:
    life = living()
    life.hear(QUESTION, NOON, "Anna", is_overheard=True)
    talk = tuple(one.model_validate(one.model_dump(exclude={"is_open"})) for one in life.state.talk)
    life.state = life.state.model_copy(update={"talk": talk})
    life.hear("haha", at(minutes=1), "Anna", is_overheard=True)
    assert not life.state.jokes[0].is_open


def test_whoever_only_spoke_with_it_in_private_was_not_there() -> None:
    life = living()
    life.hear("hey", at(minutes=-3), "Ben")
    life.hear(QUESTION, NOON, "Anna", is_overheard=True)
    life.hear("haha", at(minutes=2), "Anna", is_overheard=True)
    joke, = life.state.jokes
    assert (joke.is_open, joke.there) == (True, ())


@pytest.mark.parametrize(("words", "is_gone"), [
    ("Please never tell anybody about that sushi thing", True), ("Please keep that joke between us", True),
    ("Please tell nobody that I am moving", False),
])
def test_what_they_call_a_secret_later_on_is_no_joke_any_more(words: str, *, is_gone: bool) -> None:
    life = laughed(is_overheard=True, others=("Ben",), please={"is_secret": True})
    life.hear(words, at(hours=1), "Anna", is_overheard=True)
    assert (life.state.jokes == ()) is is_gone


def test_nobody_can_make_a_joke_of_somebody_else_a_secret() -> None:
    life = laughed(is_overheard=True, others=("Ben",), please={"is_secret": True})
    life.hear("Please keep that sushi joke between us", at(hours=1), "Ben", is_overheard=True)
    assert len(life.state.jokes) == 1


def test_what_they_call_a_secret_right_after_is_no_joke_any_more() -> None:
    life = laughed(that={"is_secret": True})
    life.hear("That stays between us", at(minutes=3), "Anna")
    assert life.state.jokes == ()


def test_what_is_forgotten_is_no_joke_any_more() -> None:
    own = ASKS | {"is_personal": True, "facts": [{"text": "they eat sushi every week"}]}
    life = laughed(sushi=own)
    assert life.state.jokes
    assert life.forget("Anna", "they eat sushi every week")
    assert life.state.jokes == ()
    assert "sushi" not in life.store.state.model_dump_json()


def test_asking_to_forget_takes_the_joke_along() -> None:
    life = laughed(forget={"asks_to_forget": True})
    life.hear("Forget the tacos please", NOON + DAY, "Anna")
    assert life.state.jokes == ()
    assert "coat" not in life.state.model_copy(update={"talk": ()}).model_dump_json()
