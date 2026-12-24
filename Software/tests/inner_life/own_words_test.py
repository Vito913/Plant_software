"""That it looks up what it said before, so that it does not contradict itself without saying so."""

from datetime import datetime, timedelta

import pytest

from src.inner_life import own_words as subject
from src.inner_life.moment import Life
from src.inner_life.response import read_prompt
from src.inner_life.types import LifeState, Moment
from tests.inner_life.fakes import NOON, FakeModel, FakeStore
from tests.inner_life.impulses_test import alive

CHAT = {"interest": 0.5, "about_plant": False}
CRIME = "Pineapple on pizza is a crime."
DAY = timedelta(days=1)


def talked(*, answer: str = CRIME, asked: str = "pineapple pizza?", **meanings: dict[str, object]) -> Life:
    """Let it have said something about a subject yesterday, to Tom."""
    usual = {"pineapple": CHAT, "do": CHAT, "sushi": CHAT, "hot": CHAT, "why": CHAT, "that": CHAT}
    life = alive(model=FakeModel(answer), **(usual | meanings))
    life.hear(asked, NOON - DAY, "Tom")
    life._model.prompts.clear()
    life._model.text = "Hm."
    return life


def prompts(life: Life) -> list[str]:
    return [prompt for _, prompt in life._model.prompts]


# ---------- before it answers ----------


def test_it_sees_what_it_said_about_the_subject_whoever_asks() -> None:
    life = talked()
    moment = life.hear("do you like pineapple", NOON, "Mila")
    system, prompt = life._model.prompts[0]
    assert CRIME in prompt
    assert "about 1 day ago" in prompt
    assert "Tom" not in prompt.partition(subject.SAID)[2].partition("\n\n")[0]  # who asked is not told
    assert read_prompt("persona.md", "with what it said before") in system
    assert moment.reply.earlier == (life.store.saved[0].id,)


@pytest.mark.parametrize("text", ["sushi or tacos", "why?", "haha got you", "do you think so though, honestly", "tom?"])
def test_words_about_something_else_bring_back_nothing(text: str) -> None:
    life = talked(haha=CHAT, tom=CHAT)
    moment = life.hear(text, NOON, "Mila")
    assert CRIME not in prompts(life)[0]
    assert moment.reply.earlier == ()


def test_the_newest_words_are_always_among_them_and_come_last() -> None:
    life = talked()
    for day in range(6):
        life._model.text = f"Pineapple belongs on pizza, view {'abcdef'[day]}."
        life.hear("pineapple pizza?", NOON + DAY * day, "Tom")
    life._model.prompts.clear()
    life.hear("pineapple pizza?", NOON + 6 * DAY, "Mila")
    told = prompts(life)[0].partition(subject.SAID)[2]
    assert told.count("you said") == subject.MOST
    assert "view f" in told
    assert told.rindex("you said") < told.index("view f")


def test_what_is_still_in_the_talk_is_not_told_twice() -> None:
    life = talked()
    life._model.text = "Only with ham."
    life.hear("pineapple pizza?", NOON, "Tom")
    life.hear("pineapple with cheese?", NOON + timedelta(minutes=1), "Tom")
    told = prompts(life)[-1].partition(subject.SAID)[2].partition("\n\n")[0]
    assert "crime" in told
    assert "ham" not in told


def test_an_answer_that_only_asks_something_is_no_view() -> None:
    life = talked(answer="Pineapple, really? Who eats that?")
    assert life.hear("do you like pineapple", NOON, "Mila").reply.earlier == ()


def test_without_the_text_model_words_do() -> None:
    life = talked()

    def fail(_: object) -> list[list[float]]:
        raise subject.ServiceError

    life._embedder.embed = fail
    life.hear("do you like pineapple", NOON, "Mila")
    assert CRIME in prompts(life)[0]


# ---------- what is somebody's own ----------


@pytest.mark.parametrize("meaning", [{"is_private": True}, {"is_secret": True}, {"is_personal": True}, {"their_mood": -0.6}])
def test_what_was_theirs_does_not_come_back(meaning: dict[str, object]) -> None:
    life = talked(pineapple=CHAT | meaning)
    life.hear("do you like pineapple", NOON, "Mila")
    assert CRIME not in " ".join(prompts(life))


def test_what_was_called_a_secret_right_after_does_not_come_back() -> None:
    life = talked(that={"is_secret": True, **CHAT})
    life.hear("that stays between us", NOON - DAY + timedelta(minutes=2), "Tom")
    life.hear("do you like pineapple", NOON, "Mila")
    assert CRIME not in prompts(life)[-1]


def test_who_is_upset_gets_no_old_views() -> None:
    life = talked(do=CHAT | {"their_mood": -0.7})
    life.hear("do you like pineapple", NOON, "Mila")
    assert CRIME not in " ".join(prompts(life))


def test_what_it_was_asked_to_forget_is_not_looked_up() -> None:
    life = talked(pineapple=CHAT | {"facts": [{"text": "They run a pineapple farm."}]})
    life.hear("do you like pineapple", NOON, "Mila")  # so that all has been read once
    fact = next(one for one in life.state.opinions if one.name == "Tom").known[0].text
    assert life.forget("Tom", fact)
    life.hear("do you like pineapple", NOON + DAY, "Mila")
    assert CRIME not in " ".join(prompts(life))


# ---------- before it says what it thought of ----------


def drafts(first: str, second: str) -> FakeModel:
    return FakeModel(lambda _, prompt: second if subject.CHECK in prompt else first)


def test_a_draft_on_a_subject_that_nobody_named_is_checked() -> None:
    life = talked()
    life._model = drafts("Pineapple on pizza is fine.", "I called pineapple on pizza a crime, and I stand by it.")
    moment = life.hear("hot take of the day", NOON, "Tom")
    assert moment.reply.text == "I called pineapple on pizza a crime, and I stand by it."
    assert len(prompts(life)) == 2
    assert CRIME not in prompts(life)[0]
    assert CRIME in prompts(life)[1]
    assert "Pineapple on pizza is fine." in prompts(life)[1]
    assert moment.reply.earlier


def test_a_draft_that_fits_what_it_was_shown_costs_nothing_more() -> None:
    life = talked()
    life._model = drafts("Pineapple on pizza is still a crime.", "Never asked for.")
    assert life.hear("do you like pineapple", NOON, "Tom").reply.text == "Pineapple on pizza is still a crime."
    assert len(prompts(life)) == 1


def test_more_of_the_same_subject_is_no_reason_for_another_call() -> None:
    life = talked()
    for day in range(6):
        life.hear("pineapple pizza?", NOON + DAY * day, "Tom")
        life._model.text = CRIME
    life._model.prompts.clear()
    life.hear("pineapple pizza?", NOON + 6 * DAY, "Mila")
    assert len(prompts(life)) == 1


@pytest.mark.parametrize("second", ["", "  "])
def test_a_check_that_gives_nothing_leaves_the_draft(second: str) -> None:
    life = talked()
    life._model = drafts("Pineapple on pizza is fine.", second)
    assert life.hear("hot take of the day", NOON, "Tom").reply.text == "Pineapple on pizza is fine."


def test_a_check_that_fails_leaves_the_draft() -> None:
    life = talked()

    def answer(_: str, prompt: str) -> str:
        if subject.CHECK in prompt:
            raise subject.ServiceError
        return "Pineapple on pizza is fine."

    life._model = FakeModel(answer)
    assert life.hear("hot take of the day", NOON, "Tom").reply.text == "Pineapple on pizza is fine."


def test_with_the_switch_off_nothing_is_looked_up() -> None:
    life = talked()
    life.switches = life.switches.model_copy(update={"own_mind": False})
    life.hear("do you like pineapple", NOON, "Mila")
    assert CRIME not in " ".join(prompts(life))


def test_saved_moments_are_read_once() -> None:
    life = talked()
    asked: list[datetime] = []

    def moments(start: datetime | None = None, end: datetime | None = None) -> list[Moment]:
        asked.append(start)
        return life.store.moments(start, end)

    store = FakeStore()
    store.moments = moments
    words = subject.OwnWords(store, life._embedder)
    for day in range(3):
        found = words.about("pineapple", LifeState.newborn(NOON), NOON + DAY * day, is_plant=lambda _: False)
        assert [one.answer for one in found] == [CRIME]
    assert asked == [NOON - timedelta(days=subject.DAYS), NOON, NOON + DAY]


# ---------- with somebody whose life it knows ----------


def knows_tom(answer: str) -> Life:
    """Let it know something of Tom's life, so that all it says to him is kept as personal, and then talk about pineapple."""
    life = talked(answer="Nice.", asked="my cat is called Bo", my=CHAT | {"is_personal": True, "facts": [{"text": "They have a cat."}]})
    life._model.text = answer
    assert life.hear("pineapple pizza?", NOON - timedelta(hours=12), "Tom").reply.is_personal
    life._model.prompts.clear()
    return life


@pytest.mark.parametrize(("who", "answer", "is_told"), [
    ("Tom", "Pineapple is a crime, you know that.", True),
    ("Mila", "Pineapple is a crime, you know that.", False),  # "you" can tell of Tom
    ("Mila", CRIME, True),
    ("Mila", "Pineapple is for somebody with a cat.", False),
])
def test_knowing_somebody_does_not_make_it_forget_its_views(who: str, answer: str, *, is_told: bool) -> None:
    life = knows_tom(answer)
    before = life.store.saved[-1].id
    assert (before in life.hear("do you like pineapple", NOON, who).reply.earlier) is is_told


def test_where_others_read_along_what_was_between_them_stays_out() -> None:
    life = knows_tom("Pineapple is a crime, you know that.")
    life._is_overheard = True
    found, _ = life._looks_up(
        life.store.saved[-1].situation.event.model_copy(update={"time": NOON}), life.store.saved[-1].heard,
        life.state.model_copy(update={"talk": ()}), (),
    )
    assert found["said"] == ()


@pytest.mark.parametrize("text", ["why that one", "oh thats interesting, why?"])
def test_a_bare_why_is_about_the_talk_and_not_about_earlier_ones(text: str) -> None:
    life = talked(answer="That one is interesting.", oh=CHAT)
    assert life.hear(text, NOON, "Tom").reply.earlier == ()


# ---------- when they say what it said ----------


@pytest.mark.parametrize(("text", "is_told"), [
    ("you say slow things are better, but slow food is the worst", True), ("didn't you say pineapple was fine?", True),
    ("je zei dat pizza kunst is", True), ("you told me you hate mondays", True),
    ("what do you say to that", False), ("tom said you are slow", False), ("would you say so", False), ("sushi or tacos", False),
])
def test_what_they_say_that_it_said_is_checked(text: str, *, is_told: bool) -> None:
    life = talked(**{text.split(maxsplit=1)[0].partition("'")[0]: CHAT})
    life.hear(text, NOON, "Sam")
    assert (subject.CLAIMED in prompts(life)[0]) is is_told
