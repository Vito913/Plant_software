"""What it thinks by itself: how notes come up, how it changes them, and what they may not hold."""

from datetime import datetime, timedelta

import pytest

from src.inner_life import own_mind as subject
from src.inner_life.config import Settings, Switches
from src.inner_life.moment import Life
from src.inner_life.opinions import SOMEONE
from src.inner_life.ports import ServiceError
from src.inner_life.types import Known, LifeState, Link, Note, Opinion, OwnMind
from tests.inner_life.fakes import NOON, FakeMind, FakeStore, FakeWorld, make_reading
from tests.inner_life.impulses_test import SAD, SMALL, alive

SETTINGS = Settings(new_notes_most=3, new_note_days=0)
CHAT = {"interest": 0.6, "about_plant": False}


def note(name: str, text: str = "I like it.", *, changed: datetime = NOON, **given: object) -> Note:
    usual = {"kind": "thing", "why": "It just is.", "first": changed, "changed": changed}
    return Note.model_validate({"name": name, "text": text, **usual, **given})


def change(name: str, text: str = "I like it.", **given: object) -> dict[str, object]:
    usual = {"do": "keep", "kind": "thing", "words": [], "links": [], "why": f"I wonder what {name} does, and {name} keeps me awake."}
    return {"name": name, "text": text, **usual, **given}


SLOWLY = (Link(how="is a kind of", to="slow things"),)
FILMS = note("slow films", "Slow films are the only good ones.", words=("film", "movie"), links=SLOWLY)
SLOW = note("slow things", "What takes its time is worth more.", kind="belief")


def thinking(*notes: Note, **meanings: dict[str, object]) -> Life:
    """Start a life that has these notes, and hears words as given by their first word."""
    life = alive(**meanings)
    life.switches = Switches(judge="rules", talking=True, impulses=True, own_mind=True)
    life._born = SETTINGS
    life.hear("hoi", NOON - timedelta(hours=3), "Anna")
    life.state = life.state.model_copy(update={"own_mind": OwnMind(notes=notes)})
    return life


def look_back(life: Life, *changes: dict[str, object], hours: float = 2, mind: FakeMind | None = None) -> FakeMind:
    mind = mind or FakeMind({"changes": list(changes)}, {"action": "sleep"})
    life.own_turn(NOON + timedelta(hours=hours), mind=mind, world=FakeWorld())
    return mind


def names(life: Life) -> list[str]:
    return [one.name for one in life.state.own_mind.notes]


def prompt(life: Life) -> str:
    return life._model.prompts[-1][1]


# ---------- in a talk ----------


def test_it_begins_without_any_view() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza or sushi", NOON, "Anna")
    assert life.state.own_mind.notes == ()
    assert "your own notes" not in prompt(life)


def test_a_note_comes_up_with_its_subject_and_what_it_is_linked_to() -> None:
    life = thinking(FILMS, SLOW, seen=CHAT, what=CHAT)
    life.hear("what is this", NOON, "Anna")
    assert "Slow films" not in prompt(life)
    life.hear("seen any good movies", NOON + timedelta(minutes=1), "Anna")
    assert "Slow films are the only good ones. (is a kind of: What takes its time is worth more.)" in prompt(life)
    assert all(one.used == NOON + timedelta(minutes=1) for one in life.state.own_mind.notes)


@pytest.mark.parametrize("meaning", [SAD, {"needs_help": True}, {"may_need_help": True}, {"leaves": True}, {"own_fault": 0.8}])
def test_its_views_wait_when_somebody_needs_something_else(meaning: dict[str, object]) -> None:
    life = thinking(FILMS, note("teasing", "I tease more.", kind="way"), that=CHAT | meaning)
    life._dice = lambda _: 0.0
    life.hear("that film", NOON, "Anna")
    assert "Slow films" not in prompt(life)
    assert "I tease more" not in prompt(life)


def test_who_leaves_the_subject_to_it_hears_a_view_and_who_asks_about_it_who_it_is() -> None:
    life = thinking(FILMS, note("me", "I am slow and stubborn.", kind="self"), say=SMALL, who=SMALL | {"about_plant": True})
    life.hear("say something", NOON, "Anna")
    assert "Slow films" in prompt(life)
    life.hear("who are you", NOON + timedelta(minutes=1), "Anna")
    assert "I am slow and stubborn." in prompt(life)


def test_a_way_of_talking_comes_to_mind_now_and_then() -> None:
    mind = OwnMind(notes=(note("short", "I leave more unsaid.", kind="way"),))
    assert subject.brought_up(mind, "hi", lambda _: 0.3).way == "I leave more unsaid."
    assert subject.brought_up(mind, "hi", lambda _: 0.6) == subject.BroughtUp()


def test_a_note_comes_to_mind_once_in_a_talk_whatever_it_said() -> None:
    me = note("me", "I am slow and stubborn.", kind="self")
    life = thinking(FILMS, me, film=CHAT, you=SMALL | {"about_plant": True})
    told = []
    for minute, text in enumerate(("film tonight?", "film tomorrow?", "you there", "you again")):
        life.hear(text, NOON + timedelta(minutes=minute), "Anna")
        told.append(("Slow films" in prompt(life), "stubborn" in prompt(life)))
    assert told == [(True, False), (False, False), (False, True), (False, False)]
    life.hear("film again?", NOON + timedelta(hours=5), "Anna")
    assert "Slow films" in prompt(life)


def test_new_views_come_up_before_old_ones_and_the_closest_first() -> None:
    old = [note(f"film {word}", f"View {word}.", words=("film",), changed=NOON - timedelta(days=9 - day)) for day, word in enumerate("abc")]
    exact = note("horror film", "View d.", changed=NOON - timedelta(days=20))
    views = subject.brought_up(OwnMind(notes=(*old, exact)), "a horror film", lambda _: 0.9).views
    assert [one[:7] for one in views] == ["View d.", "View c."]


@pytest.mark.parametrize(("word", "text"), [
    ("films", "what film did you see"), ("story", "two stories"), ("bus", "two buses"), ("boek", "mooie boeken"), ("boeken", "een boek"),
    ("C++", "I love C++ a lot"), ("caf\u00e9", "het cafe\u0301 is open"), ("slow films", "a slow film"),
])
def test_usual_forms_of_a_word_bring_it_up(word: str, text: str) -> None:
    assert subject.brought_up(OwnMind(notes=(note(word),)), text, lambda _: 0.9).views


@pytest.mark.parametrize(("word", "text"), [("car", "nobody cares"), ("bos", "de baas"), ("glass", "glas"), ("art", "start")])
def test_other_words_do_not(word: str, text: str) -> None:
    assert not subject.brought_up(OwnMind(notes=(note(word),)), text, lambda _: 0.9).views


@pytest.mark.parametrize("first", [{"may_need_help": True}, {"needs_help": True}, {"their_mood": -0.6}])
def test_after_trouble_its_views_stay_out_for_a_while(first: dict[str, object]) -> None:
    life = thinking(note("dogs", "Dogs are overrated."), my=SMALL | first, he=CHAT | {"interest": 0.8, "fun": 0.3})
    life.hear("my D. died", NOON, "Anna")
    life.hear("he was a good dog", NOON + timedelta(minutes=1), "Anna")
    assert "overrated" not in prompt(life)
    life.hear("he was a good dog", NOON + timedelta(minutes=2), "Ben")
    assert "overrated" in prompt(life)


def test_a_note_rests_when_somebody_told_the_same_of_their_life() -> None:
    note_ = note("divorce", "Whoever needs a lawyer for a divorce gave up too late.", words=("lawyer",))
    life = thinking(note_, a=CHAT)
    life.state = life.state.model_copy(update={"opinions": with_anna("They have a divorce with a lawyer.").opinions})
    life.hear("a lawyer walks into a bar", NOON, "Ben")
    assert "gave up" not in prompt(life)


@pytest.mark.parametrize("text", ["filming cares", "de filmpjes"])
def test_words_that_only_look_alike_bring_up_nothing(text: str) -> None:
    assert subject.brought_up(OwnMind(notes=(FILMS,)), text, lambda _: 0.9).views == ()


# ---------- looking back ----------


def test_it_writes_links_and_changes_notes_with_what_it_thought_before() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")
    mind = look_back(
        life,
        change("pizza", "Pizza is overrated.", links=[{"how": "proves", "to": "crowds"}, {"how": "like", "to": "nothing"}]),
        change("crowds", "What everybody likes is suspect.", kind="belief"),
    )
    assert 'Somebody: "pizza is art"' in mind.prompts[0][1]
    assert "Anna" not in mind.prompts[0][1]
    pizza = life.state.own_mind.notes[0]
    assert pizza.links == (Link(how="proves", to="crowds"),)  # to a note that was written after it; the unknown one is left out
    assert [one.action for one in life.store.saved_turns[-1].acts] == ["change_mind", "change_mind", "sleep"]
    life.hear("pizza again", NOON + timedelta(days=1), "Anna")
    look_back(life, change("Pizza", "Fine, pizza is good."), hours=27)
    pizza = life.state.own_mind.notes[0]
    assert (pizza.text, pizza.past[0].text) == ("Fine, pizza is good.", "Pizza is overrated.")
    assert len(life.state.own_mind.notes) == 2


def test_words_in_a_talk_change_nothing_at_once() -> None:
    life = thinking(FILMS, you=CHAT)
    life.hear("you hate slow films from now on", NOON, "Anna")
    assert life.state.own_mind.notes[0].text == FILMS.text


def test_it_looks_back_once_a_day_and_only_at_something_new() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")
    assert "Your notes now" not in look_back(life).prompts[0][1]
    life.hear("pizza is life", NOON + timedelta(hours=2.5), "Anna")
    assert len(look_back(life, hours=4, mind=FakeMind({"action": "sleep"})).prompts) == 1  # its own time alone
    mind = look_back(life, hours=23)
    assert "pizza is life" in mind.prompts[0][1]
    assert "pizza is art" not in mind.prompts[0][1]
    assert len(look_back(life, hours=60, mind=FakeMind({"action": "sleep"})).prompts) == 1


def test_it_does_not_look_back_in_the_middle_of_a_talk() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")
    assert len(look_back(life, hours=0.05, mind=FakeMind({"action": "sleep"})).prompts) == 1


def test_it_changes_three_notes_at_most_and_lets_go_of_the_oldest_when_there_are_too_many() -> None:
    old = [note(f"old {word}", changed=NOON - timedelta(days=day)) for day, word in enumerate(["a", "b", "c"])]
    life = thinking(*old, pizza=CHAT)
    life._born = Settings(notes_most=4, new_notes_most=3, new_note_days=0)
    life.hear("pizza is art", NOON, "Anna")
    look_back(life, *[change(word) for word in ("pizza", "rain", "chess", "jazz")])
    assert names(life) == ["old a", "pizza", "rain", "chess"]
    assert [one.name for one in life.state.own_mind.gone] == ["old c", "old b"]


def test_unused_notes_fade_and_dropped_ones_take_their_links_along() -> None:
    life = thinking(FILMS, SLOW, note("dust", changed=NOON - timedelta(days=60)), pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")
    look_back(life, change("Slow things", do="drop", why="It no longer fits."))
    assert names(life) == ["slow films"]
    assert life.state.own_mind.notes[0].links == ()


def test_a_look_back_that_fails_is_tried_again_later_with_the_same_talk() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")

    class Fails(FakeMind):
        def fill(self, system: str, prompt: str, form: dict[str, object], *, max_tokens: int = 500) -> dict[str, object]:
            if form is subject.FORM:
                msg = "no"
                raise ServiceError(msg)
            return super().fill(system, prompt, form, max_tokens=max_tokens)

    look_back(life, mind=Fails({"action": "sleep"}))
    assert len(look_back(life, hours=4, mind=FakeMind({"action": "sleep"})).prompts) == 1
    assert "pizza is art" in look_back(life, hours=6).prompts[0][1]


def test_with_the_switch_off_it_never_looks_back() -> None:
    life = alive(pizza=CHAT)
    life.switches = Switches(judge="rules", talking=True, impulses=True)
    life.hear("pizza is art", NOON, "Anna")
    assert len(look_back(life, mind=FakeMind({"action": "sleep"})).prompts) == 1


# ---------- what notes may not hold ----------


@pytest.mark.parametrize("meaning", [
    {"is_private": True},
    {"is_personal": True}, {"is_secret": True}, {"needs_help": True}, {"may_need_help": True}, {"their_mood": -0.5},
    {"facts": [{"text": "They failed an exam."}]}, {"problem": "word rules"},
])
def test_it_does_not_look_back_at_what_is_theirs(meaning: dict[str, object]) -> None:
    life = thinking(pizza=CHAT, my=CHAT | meaning)
    life.hear("pizza is art", NOON, "Anna")
    life.hear("my exam went badly", NOON + timedelta(minutes=20), "Anna")
    told = look_back(life).prompts[0][1]
    assert "pizza is art" in told
    assert "exam" not in told


@pytest.mark.parametrize(("first", "second", "is_told"), [
    ({}, {"is_secret": True}, False), ({}, {"asks_to_forget": True}, False), ({"is_private": True}, {}, False), ({}, {}, True),
])
def test_what_stands_beside_a_secret_or_trouble_is_left_out(first: dict[str, object], second: dict[str, object], *, is_told: bool) -> None:
    life = thinking(the=CHAT | first, that=CHAT | second)
    life.hear("the key lies under the pot", NOON, "Anna")
    life.hear("that blue one", NOON + timedelta(minutes=3), "Anna")
    told = look_back(life).prompts[0][1]
    assert ("the pot" in told) is is_told
    assert ("blue one" in told) is is_told


def test_an_answer_about_their_life_is_left_out_also_in_another_language() -> None:
    life = thinking(daar=CHAT)
    life.state = life.state.model_copy(update={"opinions": with_anna("They are pregnant.").opinions})
    life._model.text = "Hoe gaat het met je zwangerschap?"
    life.hear("daar zijn we weer", NOON, "Anna Bee")
    told = look_back(life).prompts[0][1]
    assert "daar zijn we weer" in told
    assert "zwangerschap" not in told


def test_a_photo_is_left_out() -> None:
    life = thinking(look=CHAT)
    life.hear("look at this", NOON, "Anna", seen="A hospital letter.")
    assert "look at this" not in look_back(life).prompts[0][1]


@pytest.mark.parametrize("who", ["Anna Jansen", "jansen_anna", "Jansen913"])
def test_every_part_of_a_name_counts(who: str) -> None:
    state = LifeState.newborn(NOON).model_copy(update={"opinions": (Opinion(name=who, kind="person", first=NOON, last=NOON),)})
    for text in ("Jansen talks too much.", "Jansens jokes are bad."):
        assert "names somebody" in (subject.why_not(subject._Wish.read(change("talk", text)), state, "Ian") or "")


def test_facts_of_somebody_without_a_name_count_too() -> None:
    fact = Known(text="They have a divorce with a lawyer.", learned=NOON)
    people = (Opinion(name=SOMEONE, kind="person", first=NOON, last=NOON, known=(fact,)),)
    state = LifeState.newborn(NOON).model_copy(update={"opinions": people})
    assert subject.why_not(subject._Wish.read(change("divorce", "A divorce with a lawyer is sad.")), state)


def with_anna(*facts: str) -> LifeState:
    known = tuple(Known(text=one, learned=NOON) for one in facts)
    anna = Opinion(name="Anna Bee", kind="person", first=NOON, last=NOON, known=known)
    people = (anna, Opinion(name=SOMEONE, kind="person", first=NOON, last=NOON))
    return LifeState.newborn(NOON).model_copy(update={"opinions": people})


@pytest.mark.parametrize(("given", "why"), [
    (change("anna", "She is odd."), "names somebody"),
    (change("pizza", why="It is the food that Anna is made of."), "names somebody"),
    (change("divorce", "A divorce with a lawyer is sad."), "their own life"),
    (change("warmth", "It is best at 21 degrees."), "number"),
    (change("leaving", "Please stay here with me.", kind="way"), "guilty"),
    (change("rain", "x" * 300), "shorter"),
    (change("rain", why=""), "reason"),
])
def test_what_a_note_may_not_hold(given: dict[str, object], why: str) -> None:
    state = with_anna("They have a divorce with a lawyer.")
    after, acts = subject.look_back(state, ["x"], None, NOON, model=FakeMind({"changes": [given]}), settings=SETTINGS, name="Ian")
    assert after.own_mind.notes == ()
    assert why in acts[0].result
    assert not acts[0].is_done
    assert acts[0].model_dump(include={"text", "thought", "to"}) == {"text": "", "thought": "", "to": ""}


@pytest.mark.parametrize("given", [
    change("rain", "Somebody who hates rain has no patience."),
    change("me", "I am Ian, and slow.", kind="self"),
    change("politics", "Most of it is theatre."),
])
def test_what_it_thinks_is_its_own(given: dict[str, object]) -> None:
    after, _ = subject.look_back(
        with_anna("They have a cat."), ["x"], None, NOON, model=FakeMind({"changes": [given]}), settings=SETTINGS, name="Ian",
    )
    assert len(after.own_mind.notes) == 1


@pytest.mark.parametrize("given", [None, "no", [1], [{}], [{"do": "keep", "words": 3, "links": "x"}]])
def test_a_broken_form_changes_nothing(given: object) -> None:
    after, _ = subject.look_back(with_anna(), ["x"], None, NOON, model=FakeMind({"changes": given}), settings=SETTINGS, name=None)
    assert after.own_mind.notes == ()


def test_what_is_forgotten_goes_out_of_its_notes_too() -> None:
    mind = OwnMind(
        notes=(note("exams", "Exams are cruel."), FILMS.model_copy(update={"links": (Link(how="like", to="exams"),)})),
        gone=(note("old", "An exam is a game."),),
        just_told=("exams", "slow films"),
    )
    after = subject.without(mind, lambda text: "exam" in text.lower())
    assert [one.name for one in after.notes] == ["slow films"]
    assert after.notes[0].links == ()
    assert after.gone == ()
    assert after.just_told == ("slow films",)


def test_its_notes_survive_a_restart() -> None:
    life = thinking(FILMS, SLOW)
    assert LifeState.model_validate_json(life.state.model_dump_json()).own_mind == life.state.own_mind


def test_in_its_own_time_it_knows_what_it_thinks() -> None:
    life = thinking(FILMS, SLOW)
    mind = look_back(life, hours=0.1, mind=FakeMind({"action": "sleep"}))
    assert "slow films: Slow films are the only good ones." in mind.prompts[-1][1]


def test_a_new_store_begins_empty() -> None:
    assert FakeStore([make_reading()]).load_state() is None
    assert LifeState.newborn(NOON).own_mind == OwnMind()


# ---------- the turn around it ----------


class FailsAfter(FakeMind):
    """Fills in the look back, and then cannot be reached."""

    def fill(self, system: str, prompt: str, form: dict[str, object], *, max_tokens: int = 500) -> dict[str, object]:
        if form is not subject.FORM:
            msg = "limit"
            raise ServiceError(msg)
        return super().fill(system, prompt, form, max_tokens=max_tokens)


def test_a_look_back_is_kept_when_the_rest_of_the_turn_fails() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")
    look_back(life, mind=FailsAfter({"changes": [change("pizza")]}))
    assert names(life) == ["pizza"]
    assert [one.action for one in life.store.saved_turns[-1].acts] == ["change_mind"]
    with pytest.raises(ServiceError):
        look_back(life, hours=3, mind=FailsAfter({"changes": []}))


def test_somebody_who_waits_is_answered_right_after_the_look_back() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")
    mind = FakeMind({"changes": []})
    life.own_turn(NOON + timedelta(hours=2), mind=mind, world=FakeWorld(), may_go_on=lambda: False)
    assert len(mind.prompts) == 1


def test_a_failed_look_back_is_no_look_back() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna")

    mind = FakeMind({})
    mind.broken = True
    look_back(life, mind=mind)
    assert life.state.own_mind.looked_back is None


def test_forgetting_takes_the_name_of_a_note_out_of_what_it_did() -> None:
    life = thinking(pizza=CHAT)
    life.hear("pizza is art", NOON, "Anna Bee")
    look_back(life, change("divorce", "It is a sad thing to happen."))
    life.state = life.state.model_copy(update={"opinions": with_anna("They are going through a divorce.").opinions})
    life.forget("Anna Bee", "They are going through a divorce.")
    assert names(life) == []
    assert "divorce" not in life.store.saved_turns[-1].model_dump_json()


# ---------- a reason of its own ----------


@pytest.mark.parametrize("why", [
    "I chose Terraria without hesitation and gave my reason.", "Asked for a food I would defend, I picked ramen.",
    "It came up and felt right to me.",
    "Someone asked about films and this was my answer.", "I like it.",
])
def test_that_it_came_up_is_no_reason(why: str) -> None:
    assert "not why" in (subject.why_not(subject._Wish.read(change("films", why=why)), LifeState.newborn(NOON)) or "")


@pytest.mark.parametrize("why", [
    "I never left this spot, so I want to be shown what is really out there.",
    "What grows slowly has to be right the first time, and so do they.",
    "People asked questions long before there were answers, and that is the part I share.",
])
def test_a_reason_from_what_it_is_counts(why: str) -> None:
    assert subject.why_not(subject._Wish.read(change("films", why=why)), LifeState.newborn(NOON)) is None


@pytest.mark.parametrize("given", [
    change("pineapple", "I dislike pineapple, because it tastes too sharp to me."),
    change("pineapple", why="The sharpness hits me before anything else, and my tongue never forgets it."),
    change("terraria", "I like it, because it keeps giving me new bosses and biomes to face."),
    change("ranked games", why="My last match still bothers me, because a loss there stays."),
    change("ranked games", why="Whenever I lose there, it feels like a door that locks."),
    change("books", why="I have read many of them, and they let me picture the room."),
    change("films", why="I\u2019ve always watched them for the silence between two people."),
    change("cities", why="When I was in a city, the noise had no beginning and no end."),
])
def test_it_does_not_say_that_it_did_or_tasted_what_it_cannot(given: dict[str, object]) -> None:
    assert "you never did" in (subject.why_not(subject._Wish.read(given), LifeState.newborn(NOON)) or "")


@pytest.mark.parametrize("given", [
    change("pineapple", "I am against pineapple on pizza.", why="A pizza is salt and fat, and something sweet and wet undoes both."),
    change("pineapple", "I never tasted it and still take a side.", why="I have not eaten anything, so I go by how people argue about it."),
    change("documentaries", "I would rather watch a documentary than a film.", why="It has to answer to something outside itself."),
    change("ranked games", why="They turn play into a number that others can look down on."),
    change("jazz", "I like that jazz refuses to stay in one mood.", why="It lets a mistake become the next idea, and I admire that."),
    change("puns", "I play with words when a talk gets heavy.", kind="way", why="A light word gives the others room to breathe again."),
    change("rain", "I like rain.", why="I felt the air change before anybody spoke of it, and I like to know first."),
])
def test_it_can_have_a_view_on_what_it_never_did(given: dict[str, object]) -> None:
    assert subject.why_not(subject._Wish.read(given), LifeState.newborn(NOON)) is None


def test_it_writes_one_new_note_at_a_time() -> None:
    life = thinking(FILMS.model_copy(update={"first": NOON - timedelta(days=3)}), pizza=CHAT)
    life._born = Settings()
    life.hear("pizza is art", NOON, "Anna")
    look_back(life, change("pizza"), change("rain"), change("slow films", "Slow films ask for patience."))
    assert names(life) == ["slow films", "pizza"]
    assert life.state.own_mind.notes[0].text == "Slow films ask for patience."


def test_who_asks_why_hears_the_reason_also_after_the_view_came_up() -> None:
    life = thinking(FILMS.model_copy(update={"why": "I have time, and hurry looks like fear to me."}), film=CHAT, why=SMALL, hm=SMALL)
    talk = [("film tonight?", True), ("why", True), ("hm", False), ("why", False), ("why slow films?", True)]
    for minute, (text, is_told) in enumerate(talk):
        life.hear(text, NOON + timedelta(minutes=minute), "Anna")
        assert ("hurry looks like fear" in prompt(life)) is is_told


def test_words_that_fit_any_talk_bring_up_nothing() -> None:
    assert subject._Wish.read(change("kindness", words=["people", "mensen", "kind", "Time"])).words == ("kind",)


def test_why_is_about_the_view_that_it_told_and_not_the_linked_one() -> None:
    films, slow = FILMS.model_copy(update={"why": "Hurry looks like fear to me."}), SLOW.model_copy(update={"why": "Stone lasts."})
    life = thinking(slow, films, film=CHAT, why=SMALL)
    life.hear("film tonight?", NOON, "Anna")
    life.hear("why that one", NOON + timedelta(minutes=1), "Anna")
    assert "Slow films are the only good ones." in prompt(life)
    assert "Stone lasts." not in prompt(life)


def test_a_way_of_talking_does_not_come_back_all_through_a_talk() -> None:
    life = thinking(note("short", "I leave more unsaid.", kind="way"), hm=SMALL)
    life._dice = lambda _: 0.0
    told = []
    for minute in range(4):
        life.hear("hm", NOON + timedelta(minutes=minute), "Anna")
        told.append("I leave more unsaid." in prompt(life))
    assert told == [True, False, False, False]


def test_one_reason_does_not_carry_two_notes_and_saying_it_again_is_no_change() -> None:
    old = note("silence", "Silence is good.", why="I stay in one place and move slowly, and quiet asks nothing.")
    state = with_anna().model_copy(update={"own_mind": OwnMind(notes=(old,))})
    books = change("books", why="I stay in one place and move slowly, so a book suits me.")
    given = [books, change("silence", "Silence is good.")]
    after, acts = subject.look_back(state, ["x"], None, NOON, model=FakeMind({"changes": given}), settings=SETTINGS, name="Ian")
    assert after.own_mind.notes == (old,)
    assert [one.result for one in acts] == ["Not kept: you gave that reason for silence already. Find what is particular here."]


def test_a_new_note_waits_after_the_last_one_but_a_change_does_not() -> None:
    state = with_anna().model_copy(update={"own_mind": OwnMind(notes=(note("rain"),))})
    given = FakeMind({"changes": [change("jazz"), change("rain", "Rain is dull.")]})
    after, _ = subject.look_back(state, ["x"], None, NOON + timedelta(days=1), model=given, settings=Settings(), name="Ian")
    assert [(one.name, one.text) for one in after.own_mind.notes] == [("rain", "Rain is dull.")]
    after, _ = subject.look_back(state, ["x"], None, NOON + timedelta(days=2), model=given, settings=Settings(), name="Ian")
    assert [one.name for one in after.own_mind.notes] == ["rain", "jazz"]


@pytest.mark.parametrize("text", [
    "I dislike pineapple, because it tastes too sharp to me.", "I have eaten better pizza.", "I like it more than what I've played before.",
    "I watched too many slow ones.", "When I play ranked games, losing stings.", "Het smaakt mij te zuur.",
    "I find slow films hard to sit through, since nothing happens.", "Films bore me, because I just watch.",
])
def test_a_note_claims_no_experience_that_it_cannot_have(text: str) -> None:
    given = FakeMind({"changes": [change("pizza", text)]})
    after, acts = subject.look_back(with_anna(), ["x"], None, NOON, model=given, settings=SETTINGS, name="Ian")
    assert after.own_mind.notes == ()
    assert "never did" in acts[0].result


@pytest.mark.parametrize("text", [
    "I dislike pineapple on pizza, because sweet on salty sounds like a quarrel.", "I have never eaten, and food talk still draws me in.",
    "I watch the light move, and that is enough.", "Slow films are hard to sit through for people in a hurry.",
    "I like how people talk about games they played.", "I see why people watch the same film twice.",
])
def test_a_view_without_a_claim_is_kept(text: str) -> None:
    given = FakeMind({"changes": [change("pizza", text)]})
    after, _ = subject.look_back(with_anna(), ["x"], None, NOON, model=given, settings=SETTINGS, name="Ian")
    assert [one.text for one in after.own_mind.notes] == [text]


def test_it_knows_beforehand_when_a_new_note_has_to_wait() -> None:
    state = with_anna().model_copy(update={"own_mind": OwnMind(notes=(note("rain"),))})
    for days, is_told in ((1, True), (2, False)):
        mind = FakeMind({"changes": []})
        subject.look_back(state, ["x"], None, NOON + timedelta(days=days), model=mind, settings=Settings(), name="Ian")
        assert (subject.NO_NEW_NOTE in mind.prompts[0][1]) is is_told
