"""What somebody wants forgotten is gone from everything that waits to be said, and nobody without a name hears of others."""

from datetime import timedelta
from pathlib import Path

import pytest

from src.inner_life.config import Settings
from src.inner_life.forgetting import Forgetting
from src.inner_life.jokes import meant
from src.inner_life.moment import Life
from src.inner_life.opinions import find
from src.inner_life.store import SqliteStore
from src.inner_life.talk import for_ears_of
from src.inner_life.types import NEUTRAL, Exchange, Game, Joke, Known, Later, LeftOpen, LifeState, Opinion, Score
from src.inner_life.wants import in_words, with_untold
from tests.inner_life.fakes import NOON, make_reading
from tests.inner_life.jokes_test import ANSWER, ASKS, QUESTION, at, living

SETTINGS = Settings()


def test_what_is_forgotten_does_not_wait_to_be_told() -> None:
    fact = Known(text="they have an exam", learned=NOON)
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON, known=(fact,))
    state = LifeState.newborn(NOON, NEUTRAL).model_copy(update={"opinions": (anna,)})
    state = with_untold(state, "You found out that Anna has an exam.", NOON)
    state = with_untold(state, "The lamp makes you warm.", NOON)
    gone = Forgetting.of("Anna", (fact,), state.opinions, lambda _start, _end: ())
    after = gone.state(state)
    assert [one.text for one in after.untold] == ["The lamp makes you warm."]
    assert "exam" not in " ".join(in_words(after, NOON + timedelta(days=1), SETTINGS))


@pytest.mark.parametrize("who", [None, "someone", " Someone "])
def test_nobody_without_a_name_hears_what_another_nameless_person_told(who: str | None) -> None:
    lines = (
        Exchange(time=NOON, speaker="person", who="someone", text="I am ill.", is_personal=True),
        Exchange(time=NOON, speaker="person", text="That is a secret.", is_private=True),
        Exchange(time=NOON, speaker="person", text="Hello."),
    )
    assert [line.text for line in for_ears_of(who, lines)] == ["Hello."]


# ---------- what people have with it besides facts ----------

FORGET = {"asks_to_forget": True}
CORNER = "They have a parrot."
GREEN = "The plant is alone in a pot, has three shoots and is green. A trumpet lies beside it."
PAINTING = "painting the kitchen is going so well today"
OF_ANNA = ("sushi", "coat", "trumpet", "three shoots", "kitchen")


def everybodys(path: Path) -> Life:
    """Anna and Ben both have a joke, a photo, a score and something left open; Anna said more after that."""
    news = {"about_plant": False, "interest": 0.8, "facts": [{"text": CORNER}]}
    life = living(forget=FORGET, vergeet=FORGET, delete=FORGET, wipe=FORGET, look=ASKS, waffles=ASKS, my=news, painting=ASKS)
    file = SqliteStore(path, "ian")
    file.add_reading(make_reading())
    life.store = file
    life._model.text = "Nice."
    life.hear("look at you", at(hours=-2), "Ben", seen="The plant is alone in a pot and has four shoots.", is_overheard=True)
    life.hear("hey", at(minutes=-5), "Ben", is_overheard=True)  # which tells the story of the talk before it, in that same "Nice."
    life._model.text = ANSWER
    life.hear(QUESTION, NOON, "Anna", is_overheard=True)
    life.hear("haha", at(minutes=1), "Anna", is_overheard=True)
    life._model.text = "Nice."
    life.hear("look at you", at(minutes=2), "Anna", seen=GREEN, is_overheard=True)
    life._model.text = "waffles. pancakes are flat excuses"
    life.hear("waffles or pancakes", at(minutes=3), "Ben", is_overheard=True)
    life.hear("haha", at(minutes=4), "Ben", is_overheard=True)
    life._model.text = "Nice."
    life.hear("My parrot learned to whistle", at(minutes=6), "Ben", is_overheard=True)
    life.hear(PAINTING, at(minutes=7), "Anna", is_overheard=True)
    games = life.state.games.model_copy(update={"scores": (Score(who="Anna", wins=1), Score(who="Ben", wins=2)), "playing": (
        Game(name="rather", who="Ben", last=at(minutes=7), lines=(
            Exchange(time=at(minutes=7), speaker="person", who="Anna", text="the kitchen"),
            Exchange(time=at(minutes=3), speaker="person", who="Ben", text="waffles"),
        )),
    )})
    paints = LeftOpen(who="Anna", what=PAINTING, why="gripped", time=at(minutes=7), last=at(minutes=7), is_open=True)
    later = Later(left_open=(*life.state.later.left_open, paints))
    life.state = life.state.model_copy(update={"games": games, "later": later})
    file.save_state(life.state)
    assert {one.who for one in life.state.jokes} == {one.who for one in life.state.later.left_open} == {"Anna", "Ben"}
    return life


def in_file(path: Path) -> str:
    """Everything in the saved file and its log, as it stands on the disk."""
    return "".join(one.read_bytes().decode("utf-8", "replace") for one in path.parent.iterdir() if one.name.startswith(path.name))


def assert_only_ben_is_left(life: Life, path: Path) -> None:
    saved = in_file(path)
    assert not [word for word in OF_ANNA if word in saved]
    state = life.store.load_state()
    assert state == life.state
    assert [one.who for one in state.jokes] == [one.by for one in state.looks] == [one.who for one in state.games.scores] == ["Ben"]
    assert [one.who for one in state.games.playing[0].lines] == ["Ben"]
    assert find(state.opinions, "Ben").known
    assert all(word in saved for word in ("waffles or pancakes", "flat excuses", "four shoots", "parrot learned"))


@pytest.mark.parametrize("words", [
    "forget everything about me", "forget everything I told you", "forget all about me", "vergeet alles wat ik zei", "forget me",
    "delete all my data", "wipe your memory of me", "forget whatever I told you", "forget all the things i told you", "vergeet mij",
])
def test_whoever_wants_everything_forgotten_leaves_no_joke_photo_score_or_open_line(words: str, tmp_path: Path) -> None:
    path = tmp_path / "life.db"
    life = everybodys(path)
    assert all(word in in_file(path) for word in OF_ANNA)
    life.hear(words, at(minutes=9), "Anna", is_overheard=True)
    assert "it is gone now" in life._model.prompts[-1][1]
    assert_only_ben_is_left(life, path)
    life.store.close()


def early(path: Path) -> Life:
    """A week ago Anna and Ben each said something from which no fact was kept, and that talk is long over."""
    life = living(forget=FORGET)
    life.store = SqliteStore(path, "ian")
    life.store.add_reading(make_reading())
    life._model.text = "That sounds heavy."
    life.hear("my ex threw my purple canoe in the lake", at(days=-7), "Anna")
    life.hear("a walrus ate my sandwich", at(days=-6), "Ben")
    life.hear("hey", at(days=-1), "Anna")
    return life


@pytest.mark.parametrize("words", ["forget everything about me", None])
def test_everything_is_also_what_was_said_in_talks_long_over(words: str | None, tmp_path: Path) -> None:
    path = tmp_path / "life.db"
    life = early(path)
    assert "canoe" in in_file(path)
    if words:
        life.hear(words, NOON, "Anna")
        assert "it is gone now" in life._model.prompts[-1][1]
    else:
        assert life.forget_everything("Anna")
        assert not life.forget_everything("Anna")
    assert "canoe" not in in_file(path)
    assert "walrus" in in_file(path)
    life.hear("do you remember my canoe?", at(days=2), "Anna")
    assert "purple" not in life._model.prompts[-1][1]
    life.store.close()


def test_it_asks_what_they_mean_before_it_says_that_something_is_gone(tmp_path: Path) -> None:
    life = everybodys(tmp_path / "life.db")
    life.hear("forget the thing with the lamp", at(minutes=9), "Anna")
    assert "ask which thing they mean" in life._model.prompts[-1][1]
    assert len(life.state.jokes) == 2
    life.store.close()


def test_everything_can_be_forgotten_without_words(tmp_path: Path) -> None:
    path = tmp_path / "life.db"
    life = everybodys(path)
    assert life.forget_everything("anna")
    assert_only_ben_is_left(life, path)
    assert [one.who for one in life.state.later.left_open] == ["Ben"]
    assert not life.forget_everything("Anna")
    assert not life.forget_everything("Mila")
    assert life.forget_everything("Ben")
    assert not [word for word in ("waffles", "four shoots", "parrot") if word in in_file(path)]
    life.store.close()


@pytest.mark.parametrize(("words", "minutes"), [
    ("forget that joke please", 60 * 24), ("vergeet die grap", 60 * 24), ("forget the sushi thing", 60 * 24),
    ("forget all our jokes", 60 * 24), ("forget that", 6),
])
def test_a_joke_goes_with_the_moments_in_which_it_came_up(words: str, minutes: int, tmp_path: Path) -> None:
    path = tmp_path / "life.db"
    life = everybodys(path)
    life.hear(words, at(minutes=minutes + 4), "Anna")
    assert not [word for word in ("sushi", "coat") if word in in_file(path)]
    assert [one.who for one in life.state.jokes] == ["Ben"]
    assert "it is gone now" in life._model.prompts[-1][1]
    assert "Anna" in {one.by for one in life.state.looks}
    life.store.close()


@pytest.mark.parametrize("words", [
    "forget the joke about my sister", "forget everything i said about my exam", "forget that", "forget it, never mind",
])
def test_a_joke_stays_when_they_mean_something_else(words: str, tmp_path: Path) -> None:
    life = everybodys(tmp_path / "life.db")
    life.hear(words, at(days=1), "Anna")
    assert len(life.state.jokes) == 2
    assert "it is gone now" not in life._model.prompts[-1][1]
    life.store.close()


def test_that_joke_is_the_last_one() -> None:
    old, new = (Joke(who="Anna", theirs=word, about=(word,), time=at(hours=place), last=at(hours=place), laughs=1)
                for place, word in enumerate(("cheese", "moths")))
    assert meant((old, new), "Anna", "forget that joke", at(days=1)) == (new,)
    assert meant((old, new), "Anna", "forget that cheese joke", at(days=1)) == (old,)
    assert meant((old, new), "Anna", "forget the jokes", at(days=1)) == (old, new)
    assert meant((old, new), "Ben", "forget the jokes", at(days=1)) == ()


def test_a_forgotten_joke_leaves_the_facts_and_whoever_said_the_same(tmp_path: Path) -> None:
    path = tmp_path / "life.db"
    life = everybodys(path)
    works = Known(text="they work in a sushi bar", learned=at(hours=-9))
    opinions = tuple(one.model_copy(update={"known": (works,)}) if one.name == "Anna" else one for one in life.state.opinions)
    life.state = life.state.model_copy(update={"opinions": opinions})
    life._model.text = ANSWER
    life.hear(QUESTION, at(hours=5), "Ben")
    of_ben, = life.store.moments(at(hours=5), at(hours=5))
    life.hear("forget that joke", at(hours=6), "Anna")
    assert find(life.state.opinions, "Anna").known == (works,)
    after, = life.store.moments(at(hours=5), at(hours=5))
    assert (after.situation, after.heard, after.reply) == (of_ben.situation, of_ben.heard, of_ben.reply)
    assert (after.reasons, after.opinion) == (of_ben.reasons, of_ben.opinion)
    life.store.close()
