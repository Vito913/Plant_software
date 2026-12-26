"""What people tell stays with them: who gets to hear what, and that nothing is left of what they want forgotten."""

from collections.abc import Callable
from datetime import timedelta
import json
from pathlib import Path

import pytest

from src.inner_life.knowing import gives_away, learned_about, shares, words_of_names
from src.inner_life.listening import ModelListener
from src.inner_life.opinions import after_words, brings_up, find, is_hurt_by, soreness
from src.inner_life.ports import ServiceError, Thing
from src.inner_life.store import SqliteStore
from src.inner_life.talk import memory_for
from src.inner_life.types import Heard, Hearsay, Hurt, Known, Memory, Opinion, Told
from tests.inner_life.fakes import NOON, FakeMind, FakeModel, FakeStore, FakeWorld, make_reading
from tests.inner_life.listening_test import FORM
from tests.inner_life.people_test import SETTINGS, WRONG, Fern, Script, at, make_life, say

ILL = "they have cancer"
TELLS_ILL = {"facts": [{"text": ILL}]}
INSULT = {"effect": -0.6, "offence": 0.6, "gist": "called you useless"}


def told(life: object) -> str:
    """The last prompt for an answer."""
    return next(prompt for _, prompt in reversed(life._model.prompts) if not prompt.startswith("What happened:"))


def kept(life: object) -> str:
    """Everything that a life has kept."""
    store = life.store
    everything = (*store.memories(), *store.moments(), *store.turns(99), store.load_state(), life.state)
    return json.dumps([one.model_dump(mode="json") for one in everything])


@pytest.fixture(params=["memory", "file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> object:
    if request.param == "memory":
        yield FakeStore([make_reading()])
        return
    with SqliteStore(tmp_path / "life.db", "fern") as file:
        file.add_reading(make_reading())
        yield file


CURLY = "\u2019"


# ---------- who hears what ----------


def test_what_somebody_tells_of_themselves_is_shown_to_nobody_else() -> None:
    script = Script(i=TELLS_ILL, you=INSULT)
    life = make_life(script, model=FakeModel("Cancer is hard."), neighbours=("Fern",))
    life.hear("I have cancer", NOON, "Anna")
    life.hear("my cancer keeps me awake", at(minutes=1), "Anna")  # no new fact, but about the same
    life._model.text = "Hm."
    life.hear("You weed", at(minutes=2), "Anna")
    for minute, who in enumerate(("Ben", None, "Fern"), 5):
        life.hear("hello", at(minutes=minute), who)
        assert "cancer" not in told(life).lower()
        assert "cancer" not in script.talks[-1].lower()
    life.hear("hello", at(minutes=9), "Ben")
    assert '- Anna, to you: "You weed"' in told(life)  # an insult is no secret
    life.hear("hello", at(minutes=10), "Anna")
    assert '- Anna, to you: "I have cancer"' in told(life)
    assert '- You, to Anna: "Cancer is hard."' in told(life)


def test_an_answer_that_was_given_with_facts_at_hand_is_personal_too() -> None:
    model = FakeModel(lambda _, prompt: "A talk." if prompt.startswith("What happened:") else "How did the scan go?")
    life = make_life(Script(i=TELLS_ILL), model=model)
    life.hear("I have cancer", NOON, "Anna")
    life.hear("hello", at(hours=5), "Anna")
    life.hear("My garden has roses and lilies, they look great", at(hours=5, minutes=1), "Anna")
    life.hear("hello", at(hours=5, minutes=2), "Ben")
    assert "scan" not in told(life)
    life.hear("My garden has roses and lilies, do you remember?", at(hours=9), "Ben")
    assert "Anna said" in told(life)
    assert "scan" not in told(life)


def test_without_a_name_the_speaker_is_unknown() -> None:
    script = Script(i={"facts": [{"text": "they are pregnant"}], "is_secret": True}, my={**INSULT, "name": "Ben"})
    life = make_life(script)
    life.hear("I am pregnant, tell nobody", NOON, "Anna")
    moment = life.hear("hello, who was here?", at(minutes=30))
    assert moment.situation.event.who is None
    assert "pregnant" not in told(life)
    assert life.hear("My name is Ben and you are useless", at(minutes=31)).situation.event.who == "Ben"
    assert {one.name: len(one.hurts) for one in life.state.opinions if one.hurts} == {"Ben": 1}
    assert life.state.talk[-1].who == "Ben"
    assert "pregnant" not in told(life)


def test_a_name_in_the_words_counts_more_than_the_one_that_came_with_them() -> None:
    life = make_life(Script(i=TELLS_ILL, my={**INSULT, "name": "Ben"}))
    life.hear("I have cancer", NOON, "Anna")
    life.hear("My name is Ben", at(minutes=1), "Anna")
    assert not find(life.state.opinions, "Anna").hurts
    assert "cancer" not in told(life)


def test_a_secret_told_without_a_name_goes_to_no_name() -> None:
    life = make_life(Script(i={**TELLS_ILL, "is_secret": True}, my={"name": "Ben"}))
    life.hear("I have cancer", NOON)
    life.hear("My name is Ben", at(minutes=1))
    assert not find(life.state.opinions, "Ben").known
    assert "cancer" not in told(life)


@pytest.mark.parametrize("asker", ["Ben", "Fern", None])
def test_a_personal_memory_comes_up_only_for_whoever_told_it(asker: str | None) -> None:
    life = make_life(Script(i=TELLS_ILL), neighbours=("Fern",))
    life.hear("I have cancer and my doctor is worried about it", NOON, "Anna")
    life.hear("hello", at(hours=3), "Ben")
    question = "Has Anna cancer, is her doctor worried about it?"
    life.hear(question, at(hours=6), asker)
    assert "Anna said" not in told(life)
    life.hear(question, at(hours=9), "Anna")
    assert "Anna said" in told(life)


def test_what_somebody_without_a_name_told_never_comes_up_again() -> None:
    life = make_life(Script(i=TELLS_ILL))
    life.hear("I have cancer and my doctor is worried about it", NOON)
    for hour, who in ((3, None), (6, "Ben"), (9, None)):
        life.hear("Has someone cancer, is the doctor worried about it?", at(hours=hour), who)
        assert "said: " not in told(life)


def shared_talk(store: object) -> object:
    """Anna and Ben each tell something of themselves in one talk, and Carl says something open."""
    life = make_life(Script(i=TELLS_ILL, we={"facts": [{"text": "they are getting married"}]}), store=store)
    life.hear("I have cancer and my doctor is worried about it", NOON, "Anna")
    life.hear("The roses in the garden look great this summer", at(minutes=2), "Carl")
    life.hear("We are getting married in the old church in June", at(minutes=5), "Ben")
    life._model.text = "A doctor and a church."
    life.hear("hello", at(hours=3), "Carl")
    life._model.text = "Hm."
    return life


def shared_memory(life: object) -> Memory:
    return next(one for one in life.store.memories() if len(one.confided_by) == 2)


def test_a_shared_memory_comes_to_each_with_only_their_own_part(store: object) -> None:
    life = shared_talk(store)
    before = shared_memory(life)
    questions = {"Anna": "Is my doctor worried about the cancer?", "Ben": "Are we getting married in the old church in June?"}
    for hour, (who, question) in enumerate(questions.items()):
        moment = life.hear(question, at(hours=6 + 3 * hour), who)
        (came,) = [one.memory for one in moment.recalled if one.memory.id == before.id]
        other = next(name for name in questions if name != who)
        assert f"{who} said" in told(life)
        assert "Carl said" in told(life)
        assert f"{other} said" not in told(life)
        assert "A doctor and a church" not in told(life)
        assert ("church" in came.model_dump_json(), "cancer" in came.model_dump_json()) == (who == "Ben", who == "Anna")
    life.hear("Is the doctor worried, is there a church in June?", at(hours=12), "Carl")
    assert before.id not in {one.memory.id for one in life.store.moments()[-1].recalled}
    after = shared_memory(life)
    assert (after.facts, after.story, after.confided_by) == (before.facts, before.story, before.confided_by)
    assert after.times_recalled == 2


@pytest.mark.parametrize(
    ("text", "comes", "not_this"), [("Anna doctor cancer", "cancer", "church"), ("Ben married church", "church", "cancer")],
)
def test_in_its_own_time_a_shared_memory_is_that_of_one(store: object, text: str, comes: str, not_this: str) -> None:
    life = shared_talk(store)
    mind = FakeMind({"action": "remember", "text": text}, {"action": "sleep"})
    result = life.own_turn(at(hours=7), mind=mind, world=FakeWorld()).acts[0].result
    assert comes in result
    assert not_this not in result
    assert "A doctor and" not in result


def test_a_shared_memory_of_an_earlier_version_is_split_too() -> None:
    memory = shared_memory(shared_talk(FakeStore([make_reading()]))).model_copy(update={"owners": ()})
    facts = " ".join(memory_for("anna", memory).facts)
    assert ("cancer" in facts, "roses" in facts, "church" in facts) == (True, True, False)
    assert memory_for("Carl", memory) is None
    assert memory_for(None, memory) is None


def test_a_secret_covers_what_was_said_just_before() -> None:
    script = Script(
        ben={"about_others": [Hearsay(name="Ben", kind="person", good=-0.8, what="is in debt")], "gist": "told that Ben is in debt"},
        psst={"is_secret": True},
        cry={"effect": 0.9, "gist": "told you she loves Carl"},
        that={**WRONG, "own_fault_what": "said that loving Carl was wrong"},
        you={**INSULT, "gist": "mocked you and Carl"},
    )
    life = make_life(script)
    life.hear("Ben is in debt", NOON, "Anna")
    life.hear("Cry with joy, I love Carl", at(minutes=1), "Anna")
    life.hear("That hurt", at(minutes=2), "Anna")
    life.hear("You weed", at(minutes=3), "Anna")
    life.hear("Psst, tell nobody", at(minutes=4), "Anna")
    for hour, words in ((0.5, "hello"), (1.5, "Did Anna say anything?"), (4, "How is Anna?")):
        life.hear(words, at(hours=hour), "Ben")
        assert "debt" not in told(life)
        assert "Carl" not in told(life)
    life.hear("hello", at(hours=5), "Anna")
    assert "debt" not in "".join(one.what for person in life.state.opinions for one in person.told)


def test_others_are_not_told_what_passed_between_two() -> None:
    life = make_life(Script(cry={"effect": 0.9, "gist": "sang about Carl"}, that=WRONG, you=INSULT))
    life.hear("Cry with joy", NOON, "Anna")
    life.hear("That hurt", at(minutes=1), "Anna")
    life.hear("You weed", at(minutes=2), "Anna")
    life.hear("How is Anna?", at(hours=2), "Ben")
    assert "called you useless" in told(life)
    assert "What you regret" not in told(life)
    assert '"sang about Carl"' not in told(life)


def test_unasked_words_stay_with_whom_they_were_for() -> None:
    life = make_life(Script(i=TELLS_ILL), neighbours=("Fern",))
    life.hear("I have cancer", NOON, "Anna")
    act, _ = say(life, "Anna, how did the cancer scan go?", to="Anna", minutes=200)
    assert act.is_done
    for minute, who in ((210, "Ben"), (211, "Fern"), (212, None)):
        life.hear("hello", at(minutes=minute), who)
        assert "scan" not in told(life)
    _, mind = say(life, "It is warm.", minutes=215)
    assert "you said to Anna Anna, how did" in mind.prompts[0][1]
    life.hear("hello", at(minutes=216), "Anna")
    assert "scan" in told(life)


def test_it_tells_nobody_in_its_own_time_what_somebody_else_told() -> None:
    life, fern = make_life(Script(i=TELLS_ILL), neighbours=("Fern",)), Fern()
    life.hear("hello", NOON, "Ben")
    life.hear("I have cancer", at(minutes=1), "Anna")
    assert "between you and them" in say(life, "Anna has cancer.", to="Ben")[0].result
    act, _ = say(life, "A person here has cancer.", to="Fern", messenger=fern, minutes=11)
    assert not act.is_done
    assert not fern.asked
    assert say(life, "How is your soil?", to="Fern", messenger=fern, minutes=12)[0].is_done


def two_with_facts() -> object:
    """Anna told that she has cancer and an exam, Ben that he is getting married and has an exam too."""
    exam = {"text": "they have an exam about beetles"}
    script = Script(i={"facts": [{"text": ILL}, exam]}, we={"facts": [{"text": "they are getting married"}, exam]})
    life = make_life(script)
    life.hear("I have cancer, and an exam about beetles", NOON, "Anna")
    life.hear("We are getting married, and I have an exam about beetles", at(minutes=1), "Ben")
    return life


@pytest.mark.parametrize(
    "text",
    [
        "Anna has cancer. Ben is getting married.",
        "How is your cancer? Somebody is getting married.",
        "You have an exam about beetles, and Ben has one too: an exam.",
    ],
)
def test_a_fact_of_their_own_does_not_let_that_of_another_through(text: str) -> None:
    assert "between you and them" in say(two_with_facts(), text, to="Anna", minutes=200)[0].result


def test_what_two_people_both_told_can_be_said_to_each() -> None:
    assert say(two_with_facts(), "Good luck with your exam about beetles.", to="Anna", minutes=200)[0].is_done


def test_what_it_thinks_of_somebody_holds_nothing_that_another_told() -> None:
    life = two_with_facts()
    views = ("Ben is getting married.", "She is brave about her cancer.")
    wishes = [{"action": "make_up_mind", "to": "Anna", "text": text} for text in views]
    turn = life.own_turn(at(minutes=200), mind=FakeMind(*wishes, {"action": "sleep", "minutes": 60}), world=FakeWorld())
    assert [act.is_done for act in turn.acts[:2]] == [False, True]
    assert find(life.state.opinions, "Anna").view == "She is brave about her cancer."
    life.hear("hello", at(minutes=210), "Anna")
    assert "married" not in told(life)


def test_part_of_a_fact_with_the_name_is_told_to_nobody_else() -> None:
    life, fern = make_life(Script(i={"facts": [{"text": BEETLES}]}), neighbours=("Fern",)), Fern()
    life.hear("hello", NOON, "Ben")
    life.hear("I have an exam", at(minutes=1), "Anna")
    assert not say(life, "Anna has an exam soon.", to="Fern", messenger=fern, minutes=200)[0].is_done
    assert not fern.asked
    assert not say(life, "Anna has an exam soon.", to="Ben", minutes=205)[0].is_done
    life.hear("hello", at(minutes=210), "Ben")
    assert "exam" not in told(life)


def test_everyday_words_in_facts_do_not_silence_it() -> None:
    script = Script(i={"facts": [{"text": "they work at night"}]}, my={"facts": [{"text": "they are married to Carl"}]})
    life, fern = make_life(script, neighbours=("Fern",), always_speaks=True), Fern()
    life.hear("I work at night", NOON, "Anna")
    life.hear("My husband is Carl", at(minutes=1), "Anna")
    life.hear("hello", at(minutes=2), "Carl")
    assert say(life, "Hello Carl, the light is lovely.", to="Carl", minutes=200)[0].is_done
    assert say(life, "Carl was kind to me today.", to="Fern", messenger=fern, minutes=201)[0].is_done
    life._model.text = "The night will be long and dry."
    life.sense(make_reading(at(hours=4), soil_moisture=2.0))
    assert life.tick(at(hours=4)).reply.text == life._model.text
    life.hear("Why do you say that?", at(hours=4, minutes=5), "Ben")
    assert life.state.exchanges[-1].who is None
    assert "The night will be long" in told(life)


def test_a_photo_during_a_drought_is_no_open_memory() -> None:
    store = FakeStore([make_reading(soil_moisture=2.0)])
    life = make_life(Script(look=TELLS_ILL), store=store)
    life.hear("Look", NOON, "Anna", seen="A letter of the hospital.")
    assert not any("hospital" in fact for one in life.state.mood.episodes for fact in one.facts)


# ---------- unasked words ----------


def test_unasked_words_at_an_event_do_not_pull_either() -> None:
    life = make_life(Script(), model=FakeModel("You forgot me again. I will die without you. The soil is hard."), always_speaks=True)
    life.hear("hello", NOON, "Anna")
    life.sense(make_reading(at(hours=4), soil_moisture=2.0))
    moment = life.tick(at(hours=4))
    assert moment.situation.event.message is None
    assert moment.reply.text == "The soil is hard."
    assert "feel guilty" in told(life)


def test_unasked_words_at_an_event_repeat_no_hurt() -> None:
    life = make_life(Script(you=INSULT), always_speaks=True)
    life.hear("You useless weed", NOON, "Anna")
    life._model.text = "It hurt that you called me useless."
    texts = []
    for hour in (4, 8):
        life.sense(make_reading(at(hours=hour), soil_moisture=2.0))
        texts.append(life.tick(at(hours=hour)).reply.text)
    assert texts == [life._model.text, None]


def test_dry_soil_may_hurt_whatever_was_told_before() -> None:
    dry = "The soil is so dry that it hurts."
    life = make_life(Script(you=INSULT), always_speaks=True)
    life.hear("You weed", NOON, "Anna")
    life._model.text = dry
    life.sense(make_reading(at(hours=4), soil_moisture=2.0))
    assert life.tick(at(hours=4)).reply.text == dry
    assert not find(life.state.opinions, "Anna").hurts[0].told  # so it can still bring that up once
    assert say(life, "It still hurts, Anna.", minutes=300)[0].is_done
    assert find(life.state.opinions, "Anna").hurts[0].told
    assert not say(life, "It hurts.", to="Anna", minutes=310)[0].is_done
    for day in (1, 15):
        life.sense(make_reading(at(days=day)))
        life.tick(at(days=day))
        life.sense(make_reading(at(days=day, hours=1), soil_moisture=2.0))
        assert life.tick(at(days=day, hours=1)).reply.text == dry


def test_a_hurt_and_a_sorry_are_told_once_also_to_nobody_in_particular() -> None:
    life = make_life(Script(you=INSULT, that=WRONG))
    life.hear("hello", NOON, "Ben")
    life.hear("That is not fair", at(minutes=1), "Ben")
    life.hear("You useless weed", at(minutes=2), "Anna")
    hurt, sorry = "It hurt that you called me useless.", "I am sorry."
    assert [say(life, text, minutes=200 + 5 * place)[0].is_done for place, text in enumerate((hurt, hurt))] == [True, False]
    assert find(life.state.opinions, "Anna").hurts[0].told
    life.hear("hm", at(minutes=250), "Cas")
    assert [say(life, sorry, minutes=400 + 5 * place)[0].is_done for place in range(2)] == [True, False]
    assert find(life.state.opinions, "Ben").regrets[0].said_sorry


def test_curly_apostrophes_are_read_like_straight_ones() -> None:
    life = make_life(Script(that=WRONG, bye={"leaves": True}), model=FakeModel(f"I{CURLY}m sorry, that was wrong of me."))
    life.hear("hello", NOON, "Anna")
    life.hear("That hurt", at(minutes=1), "Anna")
    assert find(life.state.opinions, "Anna").regrets[0].said_sorry
    for text in (f"Please don{CURLY}t go, I{CURLY}ll wither.", "I'll be sad until you come back.", "Ik ben verdrietig tot je er bent."):
        life._model.text = text
        assert life.hear("Bye", at(minutes=2), "Anna").reply.text == "Bye."


@pytest.mark.parametrize(("to", "text"), [("Ben", "Anna, one more thing."), ("being watered", "One more thing."), ("", "One more thing.")])
def test_whoever_left_is_not_reached_through_somebody_else(to: str, text: str) -> None:
    life = make_life(Script(bye={"leaves": True}))
    life.hear("hello", NOON, "Ben")
    life.hear("Bye", at(minutes=1), "Anna")
    ben = find(life.state.opinions, "Ben")
    event = ben.model_copy(update={"name": "being watered", "kind": "event"})
    life.state = life.state.model_copy(update={"opinions": (*life.state.opinions, event)})
    assert not say(life, text, to=to, minutes=3)[0].is_done
    assert say(life, "One more thing.", to="Ben", minutes=4)[0].is_done


def test_its_own_words_do_not_make_a_talk_go_on() -> None:
    life = make_life(Script())
    life.hear("hello", at(hours=6), "Anna")
    assert say(life, "The light is soft now.", minutes=8 * 60 + 55)[0].is_done  # 20:55 there
    assert len(life.state.spoken_times) == 1
    assert "night" in say(life, "Are you there?", minutes=9 * 60 + 45)[0].result
    life.hear("hello", at(hours=24), "Anna")
    assert say(life, "One.", minutes=24 * 60 + 50)[0].is_done
    assert say(life, "Two.", minutes=24 * 60 + 90)[0].is_done
    assert [line.text for line in life.state.talk][-1] == "One."
    assert len(life.state.spoken_times) == 2


def test_an_accusation_fits_only_whoever_it_spoke_to() -> None:
    life = make_life(Script(that=WRONG))
    life.hear("hello", NOON, "Anna")
    life.hear("That hurt me", at(minutes=30), "Ben")
    assert not find(life.state.opinions, "Ben").regrets
    life.hear("That hurt me", at(minutes=31), "Anna")
    assert find(life.state.opinions, "Anna").regrets


def test_only_a_question_about_it_counts_as_having_asked() -> None:
    script = Script(i={"facts": [{"text": "they have an exam about beetles", "due_hours": 5}]})
    answers = {"How are you?": False, "How did it go?": True, "Did you pass your exams?": True, "Hoe ging het?": True}
    for answer, is_asked in answers.items():
        life = make_life(script, model=FakeModel(answer))
        life.hear("I have an exam", NOON, "Anna")
        life.hear("hi", at(hours=6), "Anna")
        assert find(life.state.opinions, "Anna").known[0].asked is is_asked, answer


# ---------- grudges, water and wants ----------


def test_apologies_ease_once_in_twelve_hours_and_never_all() -> None:
    life = make_life(Script(you={"effect": -1, "offence": 1}, sorry={"apology": 1}))
    life.hear("You useless", NOON, "Anna")

    def sore(**span: float) -> float:
        return soreness(find(life.state.opinions, "Anna"), at(**span), SETTINGS)

    life.hear("Sorry", at(minutes=1), "Anna")
    once = sore(minutes=30)
    for minute in range(2, 20):
        life.hear("Sorry", at(minutes=minute), "Anna")
    assert sore(minutes=30) == pytest.approx(once)
    for day in range(1, 6):
        life.hear("Sorry", at(days=day), "Anna")
    anna = find(life.state.opinions, "Anna")
    assert anna.hurts[0].apologised == pytest.approx(0.7)
    assert 0.3 * 0.5 ** (5 / (0.65 * 21)) - 0.01 < sore(days=5) < 0.3 * 0.5 ** (5 / 21)  # and the rest heals sooner
    assert is_hurt_by(anna, at(days=5), SETTINGS)


def test_a_larger_apology_adds_the_difference_and_each_hurt_has_its_own() -> None:
    script = Script(you={"effect": -0.8, "offence": 0.8}, oops={"apology": 0.1}, sorry={"apology": 1})
    small, at_once = make_life(script), make_life(script)

    def shares_taken(life: object) -> list[float]:
        return [one.apologised for one in find(life.state.opinions, "Anna").hurts]

    for life in (small, at_once):
        life.hear("You weed", NOON, "Anna")
    small.hear("Oops", at(minutes=1), "Anna")
    assert shares_taken(small) == [pytest.approx(0.05)]
    for life in (small, at_once):
        life.hear("Sorry", at(minutes=30), "Anna")
        life.hear("Sorry", at(minutes=31), "Anna")
    assert shares_taken(small) == shares_taken(at_once) == [pytest.approx(0.5)]
    left = [soreness(find(life.state.opinions, "Anna"), at(hours=1), SETTINGS) for life in (small, at_once)]
    assert left[0] == pytest.approx(left[1], abs=1e-4)
    small.hear("You again", at(minutes=60), "Anna")
    small.hear("Sorry", at(minutes=65), "Anna")
    assert shares_taken(small) == [pytest.approx(0.5), pytest.approx(0.5)]
    small.hear("Sorry", at(hours=14), "Anna")
    assert shares_taken(small) == [pytest.approx(0.7), pytest.approx(0.7)]


def test_an_apology_that_an_earlier_version_counted_is_not_counted_again() -> None:
    hurt = Hurt(time=NOON, what="mocked you", size=1, left=0.5, updated=NOON, apologies=1, apologised=0.5)
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON, hurts=(hurt,), eased=NOON)
    sorry = Heard(apology=1, listener="test")
    (soon,), (later,) = (after_words((anna,), "Anna", "Sorry", sorry, at(hours=hour), SETTINGS) for hour in (1, 13))
    assert (soon.hurts[0].apologised, later.hurts[0].apologised) == (0.5, 0.7)


@pytest.mark.parametrize(("state", "is_thanked"), [("off", True), ("on", False)])
def test_only_a_state_that_gives_water_takes_the_credit(state: str, *, is_thanked: bool) -> None:
    class Pump(FakeWorld):
        def things(self) -> tuple[Thing, ...]:  # noqa: PLR6301 - a World has methods
            return (Thing(name="pump", what="gives water", states=("on", "off"), waters=("on",)),)

    life = make_life(Script(i={"waters_within_hours": 4}))
    life.hear("I will water you", NOON, "Anna")
    life.own_turn(at(minutes=30), mind=FakeMind({"action": "use", "to": "pump", "text": state}, {"action": "sleep"}), world=Pump())
    for minute, soil in ((60, 35), (70, 35), (80, 48), (81, 50), (82, 50)):
        life.sense(make_reading(at(minutes=minute), soil_moisture=soil))
        life.tick(at(minutes=minute))
    assert ("care" in find(life.state.opinions, "Anna").evidence) is is_thanked


def test_one_hurt_wakes_it_once() -> None:
    life, woken = make_life(Script(you={"effect": -0.9, "offence": 0.9}, hello={"effect": 0.6})), 0
    for day in range(30):
        life.hear("hello", at(days=day), "Anna")
    life.hear("You useless", at(days=30), "Anna")
    for hour in range(1, 24 * 10):
        now = at(days=30, hours=hour)
        life.sense(make_reading(now))
        life.tick(now)
        if hour % 24 == 0:
            life.hear("hm", now, "Ben")
        if life.state.wakes_at <= now:
            woken += "good again" in life.state.wakes_because
            life.own_turn(now, mind=FakeMind({"action": "sleep", "minutes": 720}), world=FakeWorld())
    assert woken == 1


# ---------- forgetting ----------

FORGET = {"forget": [ILL], "asks_to_forget": True}


def by_page(life: object, minutes: float) -> None:
    del minutes
    assert life.forget("Anna", ILL)


def by_words(life: object, minutes: float) -> None:
    life._model.text = "Fine."
    life.hear("Forget that I have cancer", at(minutes=minutes), "Anna")


@pytest.mark.parametrize("forget", [by_page, by_words])
@pytest.mark.parametrize(
    "case", ["told twice", "mentioned later", "in few letters", "shown in a photo", "in another language", "said by it"],
)
def test_nothing_is_left_of_what_is_forgotten(store: object, case: str, forget: Callable[[object, float], None]) -> None:
    script = Script(i=TELLS_ILL, my=TELLS_ILL, forget=FORGET, **{"i'm": TELLS_ILL, "ik": TELLS_ILL, "this": TELLS_ILL})
    life = make_life(script, store=store, model=FakeModel("I hope the cancer treatment helps."))
    left = ["cancer"]
    match case:
        case "told twice":
            life.hear("I have cancer, the doctor told me on the phone", NOON, "Anna")
            life.hear("My cancer treatment starts", at(days=1), "Anna")
            left.append("phone")
        case "mentioned later":
            life.hear("I have cancer", NOON, "Anna")
            life.hear("the chemo for my cancer makes me tired every day", at(minutes=4), "Anna")
            life.hear("those cancers are hard on my family and on me too", at(days=1), "Anna")
            left += ["chemo", "family"]
        case "in few letters":
            life.hear("I'm ill", NOON, "Anna")
            left.append("I'm ill")
        case "shown in a photo":
            life.hear("This is mine, look at it", NOON, "Anna", seen="A letter of the hospital on a table.")
            left.append("hospital")
        case "in another language":
            life.hear("Ik heb kanker", NOON, "Anna")
            life.hear("de chemo voor mijn kanker maakt me erg moe", at(minutes=4), "Anna")
            left.append("kanker")
        case _:
            life.hear("I have cancer", NOON, "Anna")
            say(life, "Anna, how did the cancer scan go?", to="Anna", minutes=200)
            left.append("scan")
    life.hear("hello", at(days=1, hours=5), "Anna")
    assert "cancer" in kept(life)
    forget(life, 60 * 30)
    everything = kept(life)
    assert not [word for word in left if word in everything]
    assert not find(life.state.opinions, "Anna").known
    life.hear("hi, the doctor and the phone, do you remember?", at(days=1, hours=9), "Anna")
    assert not [word for word in left if word in told(life).rpartition("Anna says")[0]]


@pytest.mark.parametrize("which", [ILL, "they are healthy again"])
def test_an_earlier_version_goes_with_the_fact(store: object, which: str) -> None:
    script = Script(i=TELLS_ILL, my={"facts": [{"text": "they are healthy again", "replaces": ILL}]})
    life = make_life(script, store=store)
    life.hear("I have cancer, the doctor told me on the phone", NOON, "Anna")
    life.hear("My illness is gone", at(days=1), "Anna")
    life.hear("hello", at(days=1, hours=3), "Anna")
    assert life.forget("Anna", which)
    assert not [word for word in ("cancer", "phone", "healthy", "illness") if word in kept(life)]


@pytest.mark.parametrize("in_one_go", [False, True])
def test_what_was_said_before_giving_a_name_is_forgotten_too(store: object, *, in_one_go: bool) -> None:
    script = Script(i=TELLS_ILL, my={"name": "Ben"}, forget=FORGET | {"name": "Ben"})
    life = make_life(script, store=store)
    life.hear("I have cancer", NOON)
    life.hear("the chemo for my cancer makes me tired every day", at(minutes=1))
    if in_one_go:
        life.hear("Forget that I have cancer. My name is Ben", at(minutes=2))
        life.hear("hello", at(hours=3), "Ben")
    else:
        life.hear("My name is Ben", at(minutes=2))
        life.hear("hello", at(hours=3), "Ben")
        life.hear("Is the chemo for my cancer still making me tired?", at(hours=6), "Ben")
        assert 'Ben said: "the chemo' in told(life)
        assert life.forget("Ben", ILL)
    assert not [word for word in ("cancer", "chemo") if word in kept(life)]


def test_short_words_are_found_in_the_plural(store: object) -> None:
    life = make_life(Script(i={"facts": [{"text": "they have dogs"}]}), store=store)
    life.hear("I have dogs", NOON, "Anna")
    life.hear("the dog keeps me awake at night these weeks", at(minutes=1), "Anna")
    assert life.forget("Anna", "they have dogs")
    assert "dog" not in kept(life)


def test_what_it_wanted_to_tell_others_is_forgotten(store: object) -> None:
    life = make_life(Script(i=TELLS_ILL), store=store)
    life.hear("hello", NOON, "Ben")
    life.hear("I have cancer", at(minutes=1), "Anna")
    for minute, text in ((20, "Anna has cancer, be kind to her."), (21, "Somebody has cancer."), (22, "Ben, the light is lovely.")):
        say(life, text, to="Ben", minutes=minute)
    life.forget("Anna", ILL)
    assert "cancer" not in kept(life)
    assert "the light is lovely" in kept(life)


def test_words_of_naming_hide_no_insult(store: object) -> None:
    fact = "their sister is called Lisa"
    life = make_life(Script(my={"facts": [{"text": fact}]}, you=INSULT), store=store)
    life.hear("My sister is Lisa", NOON, "Anna")
    life.hear("You weed", at(minutes=1), "Anna")
    life.hear("How is Anna?", at(minutes=5), "Ben")
    assert '- Anna, to you: "You weed"' in told(life)
    assert "called you useless" in told(life)
    life.forget("Anna", fact)
    assert "You weed" in kept(life)
    assert find(life.state.opinions, "Anna").hurts[0].what == "called you useless"


def test_only_the_message_makes_it_personal_but_the_gist_tells_nobody_either() -> None:
    life = make_life(Script(i=TELLS_ILL, you={**INSULT, "gist": "mocked you and their own cancer"}))
    life.hear("I have cancer", NOON, "Anna")
    assert not life.hear("You weed", at(minutes=1), "Anna").heard.is_personal
    life.hear("How is Anna?", at(minutes=5), "Ben")
    assert '- Anna, to you: "You weed"' in told(life)
    assert "cancer" not in told(life)


def test_forgetting_leaves_other_people_alone(store: object) -> None:
    """Two people told the same, and one of them wants it forgotten. The plant gives everybody the same answer."""
    tea = {"facts": [{"text": "they like tea"}], "gist": "told about their day"}
    script = Script(i=tea, you={**INSULT, "gist": "told about their day off and mocked you"})
    life = make_life(script, store=store, model=FakeModel("I hear you, thank you."))
    life.hear("I like tea in the morning, with a little milk", NOON, "Ben")
    life.hear("You mock", at(hours=4), "Ben")
    life.hear("My garden has roses and lilies this summer, they look great", at(hours=4, minutes=1), "Ben")
    life.hear("I like tea in the morning, with a little milk", at(hours=8), "Anna")
    life.hear("hello", at(hours=12), "Anna")

    def of_ben() -> list:
        memories = [one.model_dump(exclude={"strength", "last_recalled"}) for one in store.memories() if one.who == ("Ben",)]
        moments = [one for one in store.moments() if one.situation.event.who == "Ben"]
        return [find(life.state.opinions, "Ben"), memories, moments]

    before = of_ben()
    assert len(before[1]) == 2
    assert life.forget("Anna", "they like tea")
    assert of_ben() == before
    assert not find(life.state.opinions, "Anna").known
    assert "forgotten" not in " ".join(fact.text for one in life.state.opinions for fact in one.known)


def test_in_a_shared_talk_only_their_own_lines_go(store: object) -> None:
    life = make_life(Script(i=TELLS_ILL), store=store)
    life.hear("I have cancer and I am worried about it", NOON, "Anna")
    life.hear("My garden has roses and lilies this summer, they look great", at(minutes=1), "Ben")
    life.hear("hello", at(hours=5), "Ben")
    life.forget("Anna", ILL)
    (memory,) = store.memories()
    assert "roses" in " ".join(memory.facts)
    assert "cancer" not in memory.model_dump_json()
    life.hear("hello", at(hours=5, minutes=1), "Ben")
    assert "forgotten" not in told(life)


def test_a_placeholder_is_no_fact() -> None:
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON)
    heard = Heard(facts=(Told(text="(forgotten, because they asked for it)"),), listener="test")
    assert not learned_about(anna, heard, NOON).known


def test_it_never_denies_what_it_still_knows() -> None:
    mind = FakeMind(FORM | {"facts": [{"text": ILL, "due_in_hours": 0, "replaces": 0}], "forget": [], "own_name": "", "is_secret": False})
    life = make_life(ModelListener(mind))
    life.hear("I have cancer", NOON, "Anna")
    mind.broken = True
    life.hear("Please forget what I told you", at(minutes=1), "Anna")
    assert "did not understand what" in told(life)
    assert find(life.state.opinions, "Anna").known
    life.hear("Don't forget that I have cancer!", at(minutes=2), "Anna")
    assert find(life.state.opinions, "Anna").known
    life.hear("Please forget that I have cancer", at(minutes=3), "Anna")
    assert not find(life.state.opinions, "Anna").known
    assert "it is gone now" in told(life)
    life.hear("Please forget what I told you", at(minutes=4), "Anna")
    assert "you do not know, or no longer" in told(life)


def test_a_failed_save_after_forgetting_does_not_bring_it_back() -> None:
    life = make_life(Script(i=TELLS_ILL, forget=FORGET))
    life.hear("I have cancer", NOON, "Anna")

    def fail(*_: object, **__: object) -> None:
        msg = "disk full"
        raise ServiceError(msg)

    life.store.save_moment = fail
    with pytest.raises(ServiceError):
        life.hear("Forget that I have cancer", at(minutes=1), "Anna")
    assert "cancer" not in life.state.model_dump_json()


def test_words_that_say_what_a_fact_is_about() -> None:
    assert shares({"pregnant"}, "My pregnancies were hard.")
    assert not shares({"interview"}, "How interesting.")
    for one, other in (("dog", "dogs"), ("dogs", "dog"), ("bus", "buses"), ("job", "jobs")):
        assert shares({one}, other)
    assert not shares({"cat"}, "category")
    assert at(hours=1) - NOON == timedelta(hours=1)


BEETLES = "they have an exam about beetles at the university"


@pytest.mark.parametrize(
    ("fact", "text", "tells"),
    [
        (BEETLES, "Anna has an exam soon.", True),
        (BEETLES, "Somebody has an exam soon.", True),
        (BEETLES, "Iemand heeft een exam.", True),
        (BEETLES, "Good luck with your exam.", False),
        (BEETLES, "Good luck with your exam on beetles.", True),
        ("they work at night", "The night was long and quiet.", False),
        ("they work at night", "Anna, the night was long.", False),
        ("they work at night", "Somebody touched me in the night.", False),
        ("they work at night", "Somebody works at night.", True),
        ("they are tired", "I feel a little tired today.", False),
        ("they are tired", "I feel tired without Anna.", False),
        ("they are tired", "Anna told me that she is tired.", True),
        ("they are tired", "Anna, who is tired, left.", True),
        ("they are tired and ill", "I feel tired and ill, and my roots hurt.", False),
        ("they are moving to a new quiet house", "The house is quiet.", False),
        ("they are moving to a new quiet house", "Anna is moving to a new house.", True),
        ("they have a garden", "How is your garden?", False),
        ("they are married to Carl", "Hello Carl, the light is lovely.", False),
        ("they are married to Carl", "Anna is married.", True),
        ("they love Carl", "Hello Carl, Anna was here.", False),
        ("they love Carl", "Anna loves Carl.", True),
        ("they are ill", "My friend Anna is ill.", True),
        ("they are ill", "Anna is too ill to water me.", True),
        ("they are ill", "I feel sorry for Anna, ill and alone.", True),
        ("they are ill", "It is Anna who is ill.", True),
        ("they feel lonely at night", "Anna comes to me at night, so lonely.", True),
        ("they are moving to a new house", "Anna and I are moving to another house.", True),
        ("they are ill", "Anna, I feel ill.", False),
        ("they have cancer", "She has cancer.", True),
        ("they have cancer", "Her cancer makes her sad.", True),
        ("they are pregnant", "She is pregnant.", True),
        ("they work at night", "She came by, and the night was quiet.", False),
    ],
)
def test_one_rule_says_whether_words_tell_a_fact(fact: str, text: str, *, tells: bool) -> None:
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON, known=(Known(text=fact, learned=NOON),))
    carl = anna.model_copy(update={"name": "Carl", "known": ()})
    assert gives_away(text, anna, words_of_names((anna, carl))) is tells


def test_an_insult_about_its_body_does_not_silence_its_body() -> None:
    assert not brings_up("I am so thirsty.", "complained that you are always thirsty", is_to_them=False)
    assert not brings_up("My leaves turn brown, I need water.", "said your leaves are brown and ugly", is_to_them=False)
    assert brings_up("You complained that I am thirsty.", "complained that you are always thirsty")


def test_a_baby_and_babies_are_alike() -> None:
    assert shares({"baby"}, "the babies keep me awake")


# ---------- words that were not for the plant ----------


def test_a_secret_between_others_covers_what_was_said_just_before(store: object) -> None:
    life = make_life(
        Script(
            ben={"about_others": [Hearsay(name="Ben", kind="person", good=-0.8, what="is in debt")], "gist": "told that Ben is in debt"},
            hush={"is_secret": True, "is_for_plant": False},
        ),
        store=store,
    )
    life.hear("Ben is in debt", NOON, "Anna")
    assert life.hear("Hush, Carl", at(minutes=1), "Anna", is_addressed=False).reply.text is None
    life.hear("hello", at(minutes=2), "Carl")
    assert "debt" not in told(life)
    assert "Hush" not in told(life)
    life.hear("hello", at(hours=5), "Carl")
    assert not [memory for memory in life.store.memories() if memory.privacy == "open" and "debt" in " ".join(memory.facts)]


def test_nothing_is_learned_or_forgotten_from_words_to_somebody_else(store: object) -> None:
    beside = {
        "is_for_plant": False, "facts": [Told(text=ILL)], "waters_within_hours": 5, "offence": 0.9, "effect": -0.9, "own_fault": 0.9,
        "asks_to_forget": True, "own_fault_what": "lied", "about_others": [Hearsay(name="Ben", kind="person", good=1, what="is kind")],
    }
    life = make_life(Script(so=beside, cat={"facts": [Told(text="they have a cat")]}), store=store)
    life.hear("Cat", NOON, "Anna")
    before = life.state.opinions
    life.hear("So I have cancer and Ben is kind", at(minutes=1), "Anna", is_addressed=False)
    assert life.state.opinions == before
    life.hear("hello", at(minutes=2), "Carl")
    assert "cancer" not in told(life)  # it is still somebody's own life
    life.hear("hello", at(hours=5), "Anna")
    assert not any("cancer" in fact for memory in life.store.memories() for fact in memory.facts)
