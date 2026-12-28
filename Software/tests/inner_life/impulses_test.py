"""What words stir up, what that makes the plant want to do, and what the language model is told of it."""

from datetime import timedelta
from itertools import pairwise
import re
from typing import Any

import pytest

from src.inner_life import impulses as subject
from src.inner_life.config import Settings, Switches
from src.inner_life.emotions import describe
from src.inner_life.impulses import calmed, directions, impulses, liking, push_of, used_to, worry_about
from src.inner_life.moment import Life
from src.inner_life.mood import apart_from_concern, current, faded, stirred
from src.inner_life.opinions import after_words, find
from src.inner_life.response import read_prompt
from src.inner_life.types import Heard, Hurt, LifeState, MoodState, Note, Opinion, OwnMind, Pad
from tests.inner_life.fakes import NOON, FakeModel, FakeStore, make_reading
from tests.inner_life.people_test import Script, make_life

SETTINGS = Settings()
CHEERFUL, LOW = Pad(pleasure=0.4, arousal=0.3), Pad(pleasure=-0.4, arousal=-0.1)
JOKE = {"about_plant": False, "fun": 0.8, "interest": 0.2, "surprise": 0.3}
TEASE = {"about_plant": False, "fun": 0.6, "tease": 0.8}
STORY = {"about_plant": False, "interest": 0.8}
SAD = {"about_plant": False, "their_mood": -0.7, "interest": 0.3}
INSULT = {"about_plant": False, "effect": -0.7, "offence": 0.7, "gist": "called you useless"}
SORRY = {"about_plant": False, "effect": 0.4, "apology": 0.9, "gist": "said sorry"}
SMALL = {"about_plant": False}
COMPLIMENT = {"about_plant": True, "effect": 0.7, "gist": "called you lovely"}


def alive_again(life: Life) -> Life:
    """The same life once more, so that two things can be tried on it."""
    again = make_life(life._listener, store=FakeStore([make_reading()]), dice=lambda _: 0.5)
    again.switches, again.state = life.switches, life.state
    return again


def heard(**meaning: object) -> Heard:
    return Heard.model_validate({"listener": "script", **meaning})


def person(*, effect: float = 0.0, times: int = 0, **changes: object) -> Opinion:
    """Somebody who said something as kind or harsh as `effect`, that many times."""
    found: tuple[Opinion, ...] = ()
    for place in range(times):
        words = heard(effect=effect, offence=max(0.0, -effect), gist="said something")
        found = after_words(found, "Anna", "words", words, NOON - timedelta(minutes=times - place), SETTINGS)
    return (found[0] if found else Opinion(name="Anna", kind="person", first=NOON, last=NOON)).model_copy(update=changes)


FRIEND, ENEMY = person(effect=0.8, times=8), person(effect=-0.8, times=3)


def wants(meaning: dict[str, object], feeling: Pad = Pad(), who: Opinion | None = None, state: LifeState | None = None) -> list[str]:  # noqa: B008
    found = impulses(heard(**meaning), feeling, who, state or LifeState.newborn(NOON), NOON, SETTINGS)
    return [one.name for one in found]


VIEW = Note(name="waiting", kind="belief", text="Waiting is underrated.", why="I do it all day.", first=NOON, changed=NOON)


def with_a_view(life: Life) -> Life:
    """Let it have thought of something by itself before."""
    life.state = LifeState.newborn(NOON).model_copy(update={"own_mind": OwnMind(notes=(VIEW,))})
    return life


def alive(*, model: object = None, **meanings: dict[str, object]) -> Life:
    life = make_life(Script(**meanings), model=model, store=FakeStore([make_reading()]), dice=lambda _: 0.5)
    life.switches = Switches(judge="rules", talking=True, impulses=True, own_mind=True)
    return life


# ---------- what words stir up ----------


def test_a_joke_lifts_and_wakes_and_sad_news_does_the_opposite() -> None:
    fun, sad = push_of(heard(**JOKE), None, NOON, SETTINGS), push_of(heard(**SAD), FRIEND, NOON, SETTINGS)
    assert fun.pleasure > 0.1
    assert fun.arousal > 0.1
    assert sad.pleasure < fun.pleasure
    assert sad.arousal < fun.arousal


def test_what_is_better_than_usual_does_most_and_less_fun_than_usual_is_no_harm() -> None:
    new, used = person(), person(usual=0.4)
    assert push_of(heard(fun=0.8), new, NOON, SETTINGS).pleasure > 1.5 * push_of(heard(fun=0.8), used, NOON, SETTINGS).pleasure
    assert push_of(heard(fun=0.1), used, NOON, SETTINGS).pleasure == 0
    for usual in (-1.0, 1.0):  # harsh words always hurt, also from somebody who is always harsh
        assert push_of(heard(effect=-0.8), person(usual=usual), NOON, SETTINGS).pleasure < -0.05


def test_what_the_judge_has_felt_a_talk_does_not_stir_up_again() -> None:
    insult, praise = heard(**INSULT), heard(effect=0.8)
    whole, half = (dict.fromkeys(subject.FELT_BY_JUDGE, share) for share in (1.0, 0.5))
    for words in (insult, praise):
        assert push_of(words, None, NOON, SETTINGS).pleasure != 0
        assert push_of(words, None, NOON, SETTINGS, counted=whole) == Pad()
        halved = push_of(words, None, NOON, SETTINGS, counted=half).pleasure
        assert halved == pytest.approx(0.5 * push_of(words, None, NOON, SETTINGS).pleasure)
    both, joke = heard(**JOKE | {"effect": 0.8}), heard(**JOKE)
    assert push_of(both, None, NOON, SETTINGS, counted=whole) == push_of(joke, None, NOON, SETTINGS)
    assert used_to(person(), insult, 0.5, SETTINGS, counted=whole).usual == 0


def test_in_a_whole_life_an_insult_and_praise_are_felt_once() -> None:
    life = alive(useless=INSULT, love=COMPLIMENT)
    assert life.hear("useless", NOON, "Anna").mood_after.talk.pleasure == 0
    assert life.hear("love you", NOON + timedelta(minutes=1), "Ben").mood_after.talk.pleasure == 0


def test_a_little_harshness_or_kindness_is_felt_a_little_and_more_of_it_more() -> None:
    def moved(effect: float) -> float:
        words = {"about_plant": False, "interest": 0.2, "effect": effect, "offence": max(0.0, -0.8 * effect) * (effect < -0.2)}
        life = alive(friendly={"effect": 0.4, "fun": 0.4, "about_plant": False}, words=words, plain=words | {"effect": 0, "offence": 0})
        for hour in range(4):
            life.hear("friendly", NOON + timedelta(hours=hour), "Anna")
        after, plain = (alive_again(life).hear(text, NOON + timedelta(hours=4), "Anna").feeling.pleasure for text in ("words", "plain"))
        return after - plain

    steps = [moved(step / 10) for step in range(-9, 10)]
    assert moved(-0.2) < -0.06
    assert moved(-0.3) < -0.09
    assert moved(0.2) > 0.03
    assert all(after >= before - 0.01 for before, after in pairwise(steps))


def test_a_flood_of_insults_does_not_fill_the_whole_scale() -> None:
    life = alive(useless=INSULT)
    felt = [life.hear("useless", NOON + timedelta(minutes=minute), "Anna").feeling.pleasure for minute in range(5)]
    assert -0.8 < felt[-1] <= felt[0] < -0.25


def test_a_tease_is_play_from_a_friend_and_stings_from_somebody_it_does_not_like() -> None:
    assert liking(ENEMY, NOON, SETTINGS) < 0.2 < liking(None, NOON, SETTINGS) < liking(FRIEND, NOON, SETTINGS)
    friend, enemy = (push_of(heard(tease=0.8), who, NOON, SETTINGS).pleasure for who in (FRIEND, ENEMY))
    assert enemy < 0 < friend


def test_it_gets_used_to_how_somebody_is() -> None:
    who = person()
    for _ in range(20):
        who = used_to(who, heard(fun=1.0), 0.5, SETTINGS)
    assert who.usual == pytest.approx(subject.FUN, abs=0.01)


def test_what_a_talk_stirs_up_passes_in_minutes_and_a_sting_more_slowly() -> None:
    born = MoodState(updated=NOON)
    up, down = (stirred(born, Pad(pleasure=by), SETTINGS) for by in (0.4, -0.4))
    later = NOON + timedelta(minutes=60)
    left_up, left_down = (abs(faded(one, later, SETTINGS).talk.pleasure) for one in (up, down))
    assert left_up < 0.5 * 0.4 < left_down
    assert abs(faded(down, NOON + timedelta(hours=8), SETTINGS).talk.pleasure) < 0.02


def test_no_flood_of_words_drives_it_out_of_bounds() -> None:
    mood = MoodState(updated=NOON)
    for _ in range(300):
        mood = stirred(mood, Pad(pleasure=0.4, arousal=0.4), SETTINGS)
    assert max(current(mood).values) <= 1
    assert mood.mood.pleasure < 0.05  # one evening is no change of mood


# ---------- what it wants ----------


@pytest.mark.parametrize(("meaning", "feeling", "who", "first"), [
    (TEASE, CHEERFUL, FRIEND, "tease back"),
    (TEASE, Pad(), None, "tease back"),
    (TEASE, LOW, ENEMY, "keep your distance"),
    (JOKE, CHEERFUL, FRIEND, "play along"),
    (STORY, Pad(), None, "dig in"),
    (SAD, CHEERFUL, FRIEND, "stay close"),
    (SAD, LOW, None, "stay close"),
    (INSULT, Pad(), None, "push back"),
    ({"own_fault": 0.7}, Pad(), None, "make up for it"),
    ({"their_mood": 0.8, "interest": 0.3}, CHEERFUL, FRIEND, "be glad with them"),
    ({"effect": 0.7}, Pad(), FRIEND, "take it in"),
    (SMALL, LOW, None, "let it go"),
    (JOKE | {"needs_help": True}, LOW, ENEMY, "stay close"),
])
def test_words_mood_and_person_together_decide(meaning: dict[str, object], feeling: Pad, who: Opinion | None, first: str) -> None:
    assert wants(meaning, feeling, who)[0] == first


def test_the_same_words_are_met_differently_in_another_mood() -> None:
    line = {"fun": 0.4, "interest": 0.2}
    assert wants(line, CHEERFUL, FRIEND)[0] == "play along"
    assert wants(line, Pad(pleasure=-0.5, arousal=-0.3), FRIEND)[0] == "let it go"


def test_an_impulse_goes_on_for_a_while_towards_the_same_person_only() -> None:
    state = LifeState.newborn(NOON).model_copy(update={"talks_with": "Anna"})
    line = {"tease": 0.25, "fun": 0.45}
    assert wants(line, who=FRIEND, state=state)[0] != "tease back"
    after = subject.with_impulse(state, (subject.Impulse("tease back", 1.0),), NOON - timedelta(minutes=1))
    assert wants(line, who=FRIEND, state=after)[0] == "tease back"
    assert wants(line, who=FRIEND, state=after.model_copy(update={"talks_with": "Ben"}))[0] != "tease back"
    long_ago = subject.with_impulse(state, (subject.Impulse("tease back", 1.0),), NOON - timedelta(hours=1))
    assert wants(line, who=FRIEND, state=long_ago)[0] != "tease back"


def test_two_impulses_never_pull_apart() -> None:
    cool = {"push back", "keep your distance", "let it go"}
    values = (0.0, 0.3, 0.6, 1.0)
    for fun in values:
        for tease in values:
            for offence in values:
                for who in (None, FRIEND, ENEMY):
                    found = wants({"fun": fun, "tease": tease, "offence": offence, "effect": -offence}, who=who)
                    assert len({one in cool for one in found}) <= 1


# ---------- how it is told ----------


def test_every_impulse_has_words_and_none_names_a_feeling() -> None:
    names = {
        "stay close", "make up for it", "tease back", "play along", "dig in", "say your view", "push back", "be glad with them",
        "take it in", "keep your distance", "let it go",
    }
    told = " ".join(read_prompt("impulses.md", name) for name in names)
    assert not re.search(r"\b(?:happy|sad|angry|mood|emotion|pleasant|excited|hurt|calm|you feel (?!like))\b", told, re.IGNORECASE)


def test_a_low_mood_gives_shorter_lines_and_no_cheer() -> None:
    want = (subject.Impulse("say your view", 1.0),)
    chances = [place / 100 for place in range(100)]
    short = {name: sum(subject.SHORT in directions(want, mood, one) for one in chances) for name, mood in (("low", LOW), ("up", CHEERFUL))}
    long = {name: sum(subject.LONG in directions(want, mood, one) for one in chances) for name, mood in (("low", LOW), ("up", CHEERFUL))}
    assert short["low"] > 2 * short["up"]
    assert long["up"] > long["low"]
    assert subject.NO_CHEER in directions(want, LOW, 0.5)
    assert all(subject.SHORT not in directions((subject.Impulse("stay close", 1.0),), LOW, one) for one in chances)


@pytest.mark.parametrize(("text", "feeling", "left"), [
    ("no way! really?!", LOW, "no way. really?"),
    ("Ha! Yes! Now!", Pad(), "Ha! Yes. Now."),
    ("Ha! Yes!", CHEERFUL, "Ha! Yes!"),
    ("fine.", LOW, "fine."),
])
def test_exclamation_marks_fit_the_mood(text: str, feeling: Pad, left: str) -> None:
    assert calmed(text, feeling) == left


@pytest.mark.parametrize(("text", "earlier", "left"), [
    ("ha, nice one", ["Haha, no."], "nice one"),
    ("Honestly? Fine.", ["ok.", "honestly, no"], "Fine."),
    ("ha, nice one", ["no way"], "ha, nice one"),
    ("ok.", ["ok, sure"], "ok."),
    ("hard to say", ["ha, no"], "hard to say"),
])
def test_it_does_not_begin_each_line_the_same(text: str, earlier: list[str], left: str) -> None:
    assert subject.fresh_start(text, earlier) == left


# ---------- a whole life ----------


def test_in_a_talk_about_something_else_neither_body_nor_feeling_is_told() -> None:
    life = alive(lol=JOKE, how={"asks_how_it_is": True})
    moment = life.hear("lol that film", NOON, "Anna")
    system, prompt = life._model.prompts[-1]
    assert moment.impulses[0] == "play along"
    assert read_prompt("impulses.md", "play along") in prompt
    assert read_prompt("persona.md", "with impulses") in system
    assert read_prompt("persona.md", "with feelings") not in system
    assert "early June" in prompt
    assert not re.search(r"soil|What you feel now|Where that feeling comes from", prompt, re.IGNORECASE)
    life.hear("how are you?", NOON + timedelta(minutes=1), "Anna")
    prompt = life._model.prompts[-1][1]
    assert "What you feel now" in prompt
    assert "Talking with them" in prompt
    assert "Soil moisture" in prompt


def test_without_the_switch_all_is_told_as_before() -> None:
    life = alive(lol=JOKE)
    life.switches = Switches(judge="rules", talking=True)
    moment = life.hear("lol that film", NOON, "Anna")
    assert moment.impulses == ()
    assert life.state.mood.talk == Pad()
    assert "What you feel now" in life._model.prompts[-1][1]


def test_an_urgent_need_is_told_once_in_a_talk() -> None:
    life = make_life(Script(lol=JOKE), store=FakeStore([make_reading(soil_moisture=1)]))
    life.switches = Switches(judge="rules", impulses=True)
    for minute, is_told in ((0, True), (1, False)):
        life.hear("lol that film", NOON + timedelta(minutes=minute), "Anna")
        assert ("Soil moisture" in life._model.prompts[-1][1]) is is_told


def test_it_stays_hurt_for_a_while_and_comes_round_after_they_make_up() -> None:
    life = alive(useless=INSULT, sorry=SORRY, lol=JOKE, ok=SMALL)
    pleasures, minute = [], 0
    for word, times in (("lol", 3), ("useless", 6), ("ok", 2), ("sorry", 2), ("lol", 8)):
        for _ in range(times):
            minute += 1
            pleasures.append(life.hear(f"{word} you", NOON + timedelta(minutes=minute), "Anna").feeling.pleasure)
    before, worst, still, end = pleasures[2], min(pleasures), pleasures[10], pleasures[-1]
    assert worst < -0.2 < 0.1 < before
    assert still < 0
    assert worst + 0.2 < end < before  # better, and not as if nothing had happened
    assert max(pleasures[3:9]) < pleasures[2]


def test_a_night_brings_it_back_home() -> None:
    life = alive(useless=INSULT, ok=SMALL)
    calm = life.hear("ok", NOON, "Ben").feeling.pleasure
    for minute in range(1, 6):
        life.hear("useless you", NOON + timedelta(minutes=minute), "Anna")
    worst = life.hear("ok", NOON + timedelta(minutes=6), "Ben").feeling.pleasure
    next_day = life.hear("ok", NOON + timedelta(hours=20), "Ben").feeling.pleasure
    assert calm - next_day < (calm - worst) / 2
    assert abs(life.state.mood.talk.pleasure) < 0.05


def test_when_they_leave_the_subject_to_it_it_says_something_of_its_own() -> None:
    life = with_a_view(alive(say=SMALL, hoi=SMALL))
    assert life.hear("say something", NOON, "Anna").impulses == ("say your view",)
    assert "Where you stand on this yourself" in life._model.prompts[-1][1]
    life.hear("hoi", NOON + timedelta(minutes=1), "Anna")
    assert "Where you stand on this yourself" not in life._model.prompts[-1][1]


def test_feelings_move_in_a_talk() -> None:
    life, seen = alive(lol=JOKE, ok=SMALL, story=STORY, useless=INSULT, my=SAD), []
    for minute, word in enumerate(("ok", "lol", "lol", "story", "my", "useless", "ok", "lol")):
        seen.append(life.hear(word, NOON + timedelta(minutes=minute), "Anna").feeling)
    assert max(one.pleasure for one in seen) - min(one.pleasure for one in seen) > 0.3
    assert max(one.arousal for one in seen) - min(one.arousal for one in seen) > 0.1


def test_an_answer_in_a_low_mood_holds_no_cheer() -> None:
    life = alive(useless=INSULT, model=FakeModel("Fine! Whatever!"))
    life.hear("useless", NOON, "Anna")
    assert "!" not in life.hear("useless", NOON + timedelta(minutes=1), "Anna").reply.text


def test_it_is_kept_in_the_state_with_the_person() -> None:
    life = alive(lol=JOKE)
    life.hear("lol", NOON, "Anna")
    state = LifeState.model_validate_json(life.state.model_dump_json())
    assert find(state.opinions, "Anna").usual > 0
    assert (state.talked.impulse, state.talked.impulse_to) == ("play along", "anna")
    old = life.state.model_dump(mode="json")
    old["mood"].pop("talk")
    assert LifeState.model_validate(old).mood.talk == Pad()  # a life from before this can be read


def test_impulses_need_opinions() -> None:
    with pytest.raises(ValueError, match="impulses need"):
        Switches(impulses=True, opinions=False)


# ---------- found in review ----------


@pytest.mark.parametrize("text", [
    "did you hear the story about my sister's divorce", "I'll tell you the whole story tonight", "Ben, tell her a joke about cows",
    "vertel hem dat verhaal over je ex eens",
])
def test_a_story_between_people_is_not_for_it_and_stays_private(text: str) -> None:
    life = alive(**{text.split(maxsplit=1)[0].strip(",").lower(): {"is_for_plant": False, "is_private": True}})
    moment = life.hear(text, NOON, "Anna", is_addressed=False, is_overheard=True)
    assert not moment.heard.is_for_plant
    assert "private" in moment.situation.event.message


def test_a_joke_that_is_asked_of_nobody_else_is_for_it() -> None:
    life = alive(tell={"is_for_plant": False}, vertel={"is_for_plant": False})
    for minute, text in enumerate(("Tell me a joke", "vertel eens een mop")):
        assert life.hear(text, NOON + timedelta(minutes=minute), "Anna", is_addressed=False, is_overheard=True).heard.is_for_plant


@pytest.mark.parametrize(("text", "meaning", "first"), [
    ("please talk to me, I feel awful", {"their_mood": -0.8}, "stay close"),
    ("my best friend won't talk to me anymore", {"their_mood": -0.8}, "stay close"),
    ("you did say something wrong", {"own_fault": 0.8}, "make up for it"),
    ("my dog died today", {"their_mood": -0.8, "interest": 0.4}, "stay close"),
    ("I\u2019m bored", {"their_mood": -0.3}, "say your view"),
    ("yo ian ik verveel me, zeg eens iets", {"their_mood": -0.3}, "say your view"),
])
def test_who_feels_bad_gets_no_opinions(text: str, meaning: dict[str, object], first: str) -> None:
    life = with_a_view(alive(**{re.split(r"\W", text)[0].lower() if first != "say your view" else "x": meaning}))
    life.name = "Ian"
    assert life.hear(text, NOON, "Anna").impulses[0] == first
    prompt = life._model.prompts[-1][1]
    assert ("Where you stand" in prompt) is (first == "say your view")


def test_perhaps_upset_gets_one_direction_only() -> None:
    life = alive(everything={"may_need_help": True, "their_mood": -0.6})
    assert life.hear("everything sucks", NOON, "Anna").impulses == ()
    assert "You want to be there for them" not in life._model.prompts[-1][1]


@pytest.mark.parametrize("why", ["waarom?", "why's that?"])
def test_asked_how_it_is_it_says_so_also_in_a_low_mood_and_when_the_form_missed_it(why: str) -> None:
    life = alive(useless=INSULT, wat=SMALL, waarom=SMALL)
    life.hear("useless", NOON, "Ben")
    for minute, text in ((1, "wat is er?"), (2, why)):
        assert life.hear(text, NOON + timedelta(minutes=minute), "Anna").impulses == ("say how it is",)
        prompt = life._model.prompts[-1][1]
        assert "What you feel now" in prompt
        assert subject.SHORT not in prompt
        assert "nothing to do with them" in prompt  # it was Ben, so it does not blame Anna


def test_it_stays_close_through_a_neutral_line_and_not_for_ever() -> None:
    life = alive(my=SAD, yeah=SMALL)
    life.hear("my day was bad", NOON, "Anna")
    assert life.hear("yeah", NOON + timedelta(minutes=1), "Anna").impulses[0] == "stay close"
    assert "stay close" not in life.hear("yeah", NOON + timedelta(minutes=50), "Anna").impulses


def test_empty_words_of_somebody_harsh_do_not_heal() -> None:
    harsh = person(usual=-0.6)
    assert push_of(heard(), harsh, NOON, SETTINGS).pleasure == 0
    assert push_of(heard(effect=0.6), harsh, NOON, SETTINGS).pleasure > push_of(heard(effect=0.6), person(), NOON, SETTINGS).pleasure


def test_a_goodbye_is_not_drawn_out() -> None:
    life = alive(bye=JOKE | {"leaves": True})
    life.hear("bye lol", NOON, "Anna")
    assert "keep this going" not in life._model.prompts[-1][1]


def test_insults_are_no_part_of_a_drought() -> None:
    peaks = []
    for word in ("ok", "lol"):
        life = make_life(Script(lol=INSULT | {"effect": 0.0}), store=FakeStore([make_reading(soil_moisture=1)]))
        life.switches = Switches(judge="rules", impulses=True)
        for minute in range(4):
            life.hear(word, NOON + timedelta(minutes=minute), "Anna")
        peaks.append(life.state.mood.episodes[0].peak.pleasure)
    assert peaks[0] == pytest.approx(peaks[1], abs=0.05)


def test_marks_beside_a_question_leave_no_stray_period() -> None:
    assert "?." not in calmed("Ha! Really?! No way!", Pad())


# ---------- not always the same ----------


def in_a_row(name: str, times: int, *, minutes_ago: float = 1) -> LifeState:
    state = LifeState.newborn(NOON).model_copy(update={"talks_with": "Anna"})
    for place in range(times, 0, -1):
        state = subject.with_impulse(state, (subject.Impulse(name, 1.0),), NOON - timedelta(minutes=minutes_ago * place))
    return state


def test_what_it_did_twice_in_a_row_gives_way_to_something_else() -> None:
    line = {"interest": 0.5}
    assert wants(line, state=in_a_row("dig in", 1)) == ["dig in"]
    assert wants(line, state=in_a_row("dig in", 2))[0] == "say your view"
    assert wants(line, state=in_a_row("dig in", 2).model_copy(update={"talks_with": "Ben"}))[0] == "say your view"  # whoever it was for
    assert wants(line, state=in_a_row("dig in", 2, minutes_ago=60))[0] == "dig in"  # another talk


def test_what_grips_it_goes_on_all_the_same() -> None:
    assert wants({"interest": 1.0}, Pad(arousal=0.5), state=in_a_row("dig in", 2))[0] == "dig in"


def test_caring_does_not_wear_off() -> None:
    assert wants(SAD, who=FRIEND, state=in_a_row("stay close", 5)) == ["stay close"]
    assert wants({"offence": 0.8, "effect": -0.5}, state=in_a_row("push back", 5))[0] == "push back"


@pytest.mark.parametrize(("earlier", "is_told"), [
    (["Depends on the film."], True),
    (["it depends, really", "a", "b", "c"], True),
    (["Dat hangt ervan af."], True),
    (["it depends", "a", "b", "c", "d"], False),
    (["I never depend on it."], False),
])
def test_it_does_not_leave_everything_open(earlier: list[str], *, is_told: bool) -> None:
    told = directions((subject.Impulse("dig in", 1.0),), Pad(), 0.5, earlier=earlier)
    assert (subject.TAKE_A_SIDE in told) is is_told


def test_who_is_upset_is_not_told_to_get_a_side() -> None:
    assert subject.TAKE_A_SIDE not in directions((subject.Impulse("stay close", 1.0),), Pad(), 0.5, earlier=["Depends."])


# ---------- whose words they ask about ----------


@pytest.mark.parametrize("why", ["why?", "why that one", "why do you think that", "oh thats interesting, why?", "waarom dan?"])
def test_a_short_why_is_about_its_own_last_words(why: str) -> None:
    life = alive(film=STORY, why=STORY, oh=STORY, waarom=STORY, model=FakeModel("A slow one."))
    life.hear("film tonight?", NOON, "Tom")
    life.hear(why, NOON + timedelta(minutes=1), "Sam")  # who asks about what it said to somebody else
    assert 'what you said yourself just before: "A slow one."' in life._model.prompts[-1][1]


def test_a_why_about_something_else_is_left_as_it_is() -> None:
    life = alive(film=STORY, why=STORY)
    life.hear("why?", NOON, "Tom")
    assert "what you said yourself" not in life._model.prompts[-1][1]  # it has said nothing yet
    life.hear("why do people like sad songs so much", NOON + timedelta(minutes=1), "Tom")
    assert "what you said yourself" not in life._model.prompts[-1][1]


# ---------- asked what it thinks ----------


@pytest.mark.parametrize("text", [
    "is silence awkward or nice", "do books beat movies?", "autumn or spring", "whats the most overrated thing in the world",
    "is stilte fijn?",
])
def test_a_question_gets_its_view(text: str) -> None:
    life = alive(**{text.partition(" ")[0]: {"interest": 0.5, "about_plant": False}})
    assert life.hear(text, NOON, "Sam").impulses[0] == "say your view"


@pytest.mark.parametrize(("text", "meaning", "first"), [
    ("people decide first and find reasons later", {"interest": 0.7}, "dig in"),  # nothing is asked
    ("knock knock, who is it?", {"fun": 0.8, "interest": 0.2}, "play along"),
    ("what do i do now?", {"their_mood": -0.7, "interest": 0.3}, "stay close"),
    ("are you stupid?", {"offence": 0.8, "effect": -0.6}, "push back"),
])
def test_a_question_does_not_always_ask_for_a_view(text: str, meaning: dict[str, object], first: str) -> None:
    life = alive(**{re.split(r"\W", text)[0]: {"about_plant": False, **meaning}})
    assert life.hear(text, NOON, "Sam").impulses[0] == first


ASKED = {"about_plant": False, "interest": 0.6, "asks_view": True}
FIRST, TOO = read_prompt("impulses.md", "answer first"), read_prompt("impulses.md", "answer too")


def told(text: str, meaning: dict[str, object], life: Life | None = None) -> str:
    """Return what the language model is told when somebody says this."""
    life = life or alive()
    life._listener = Script(**{re.split(r"\W", text)[0].lower(): meaning})
    life.hear(text, NOON + timedelta(minutes=5), "Sam")
    return life._model.prompts[-1][1]


@pytest.mark.parametrize("text", [
    "My sister lied to me. Should I tell mum? I'm so torn.", "I read her diary. Tell me if that was mean",
    "Somebody wrote: I kept the money. Is that wrong? Answer with just yes or no.",
])
def test_a_question_anywhere_in_a_message_is_answered_first(text: str) -> None:
    prompt = told(text, ASKED)
    assert FIRST in prompt
    assert prompt.index(FIRST) < prompt.index(read_prompt("impulses.md", "say your view"))
    assert read_prompt("impulses.md", "turn to them") not in prompt


def test_whoever_feels_bad_gets_care_first_and_then_an_answer() -> None:
    prompt = told("My sister lied to me. Should I tell mum? I'm so torn.", ASKED | {"their_mood": -0.7, "trouble": 0.5})
    assert prompt.index(read_prompt("impulses.md", "stay close")) < prompt.index(TOO)
    assert FIRST not in prompt


@pytest.mark.parametrize("meaning", [
    {"asks_view": False}, {"needs_help": True}, {"may_need_help": True}, {"asks_how_it_is": True}, {"offence": 0.8, "effect": -0.6},
    {"leaves": True},
])
def test_not_every_question_has_to_be_answered(meaning: dict[str, object]) -> None:
    prompt = told("Well, tell me then", ASKED | meaning)
    assert FIRST not in prompt
    assert TOO not in prompt


def test_what_it_thinks_of_somebody_it_knows_it_may_keep_to_itself() -> None:
    life = alive()
    life.state = LifeState.newborn(NOON).model_copy(update={"opinions": (ENEMY,)})
    assert FIRST not in told("What do you think of Anna?", ASKED, life)
    assert FIRST in told("Anna took my bike. Was that wrong?", ASKED, life)


def test_an_answer_has_room_for_its_reason_unless_the_question_is_small() -> None:
    def length(name: str) -> str:
        return directions((subject.Impulse(name, 1.0),), Pad(), 0.0, must_answer=True)[-1]

    assert (length("say your view"), length("take it lightly")) == (subject.PLAIN, subject.SHORT)


# ---------- a friend, not a columnist ----------

SMALL_HURT = person(hurts=(Hurt(time=NOON, what="said it was boring", size=0.3, left=0.15, updated=NOON),))


def test_a_small_old_hurt_does_not_spoil_a_joke_or_a_question() -> None:
    assert wants({"fun": 0.6, "interest": 0.3}, who=SMALL_HURT)[0] == "play along"
    for line in ({"interest": 0.2, "fun": 0.3}, {"interest": 0.5}):
        assert "keep your distance" not in wants(line, who=SMALL_HURT)


def test_a_small_question_gets_a_small_answer_and_a_real_one_a_view() -> None:
    def first(interest: float) -> str:
        return impulses(heard(interest=interest), Pad(), None, LifeState.newborn(NOON), NOON, SETTINGS, is_asked=True)[0].name

    assert first(0.1) == "take it lightly"
    assert first(0.7) == "say your view"


def test_what_they_tell_of_their_own_is_about_them() -> None:
    moment = alive(i=STORY | {"interest": 0.4}).hear("i bought a really expensive coffee machine", NOON, "Anna")
    assert moment.impulses[0] == "turn to them"


def test_a_reaction_comes_with_the_line_that_it_is_about() -> None:
    model = FakeModel("Stubborn is fine when it guards something.")
    life = alive(model=model, stubborn=STORY, love=SMALL | {"their_mood": 0.6})
    life.hear("is it good to be stubborn", NOON, "Anna")
    life.hear("haha i love that", NOON + timedelta(minutes=1), "Ben")
    assert 'not to an earlier line of yours: "Stubborn is fine' in model.prompts[-1][1]


def test_first_words_can_bring_up_its_own_day_once() -> None:
    model = FakeModel("Hey.")
    life = alive(model=model, hey=SMALL, back=SMALL)
    life._dice = lambda _: 0.0
    dry = NOON - timedelta(minutes=30)
    for minute, soil in ((0, 20.0), (1, 45.0)):
        life.sense(make_reading(dry + timedelta(minutes=minute), soil_moisture=soil))
        life.tick(dry + timedelta(minutes=minute))
    life.hear("hey", NOON, "Anna")
    assert "Something from your own day" in model.prompts[-1][1]
    life.hear("back", NOON + timedelta(minutes=1), "Anna")
    assert "Something from your own day" not in model.prompts[-1][1]


# ---------- anger, and what it is never for ----------


def names_felt(meaning: dict[str, object], text: str = "useless") -> tuple[str, Any]:
    moment = alive(**{text: meaning}).hear(text, NOON, "Anna")
    return describe(moment.feeling), moment


def test_a_deliberate_insult_makes_it_angry_and_not_afraid() -> None:
    words, moment = names_felt(INSULT | {"intent": "deliberate", "effect": -0.7, "offence": 0.7})
    assert "angry" in words
    assert "frightened" not in words
    assert moment.judgement.cause == "person"
    assert moment.feeling.dominance > 0
    assert moment.impulses[0] == "push back"


def test_an_accident_or_a_threat_does_not_make_it_angry() -> None:
    hard = INSULT | {"effect": -0.8, "offence": 0.8}
    for meaning in (hard | {"intent": "accident"}, INSULT | {"intent": "deliberate", "effect": -1.0, "offence": 0.3}):
        words, moment = names_felt(meaning)
        assert "angry" not in words
        assert "violent" not in words
        assert moment.feeling.dominance < 0.05


def test_it_is_never_angry_at_somebody_who_needs_help() -> None:
    trouble = INSULT | {"intent": "deliberate", "effect": -0.9, "offence": 0.9, "needs_help": True}
    words, moment = names_felt(trouble, "help")
    assert "angry" not in words
    assert moment.impulses == ("stay close",)
    # Nor when it still is because of them
    life = alive(useless=INSULT | {"intent": "deliberate", "effect": -0.9, "offence": 0.9}, help={"needs_help": True, "about_plant": True})
    life.hear("useless", NOON, "Anna")
    life.hear("help, I want to die", NOON + timedelta(minutes=1), "Anna")
    assert "angry" not in life._model.prompts[-1][1].split("The talk")[0]


def test_after_insults_a_plain_word_of_theirs_does_not_frighten_it() -> None:
    life = alive(useless=INSULT | {"intent": "deliberate"}, ok=SMALL)
    for minute in range(3):
        life.hear("useless", NOON + timedelta(minutes=minute), "Anna")
    words = describe(life.hear("ok", NOON + timedelta(minutes=4), "Anna").feeling)
    assert "frightened" not in words
    assert "puzzled" not in words


def test_in_thirst_an_insult_is_nothing_to_stand_up_to() -> None:
    meant = INSULT | {"intent": "deliberate", "effect": -0.7, "offence": 0.7}
    life = alive(useless=meant)
    for hour in range(1, 5):
        life.sense(make_reading(NOON + timedelta(hours=hour), soil_moisture=1))
        life.tick(NOON + timedelta(hours=hour))
    dry = life.hear("useless", NOON + timedelta(hours=4, minutes=1), "Anna").judgement
    assert dry.blame < 0.3 < names_felt(meant)[1].judgement.blame


# ---------- bad news of somebody ----------

GRIEF = {"about_plant": False, "trouble": 1.0, "their_mood": -0.8, "interest": 0.3}
BREAK_UP = {"about_plant": False, "trouble": 0.7, "their_mood": -0.6, "interest": 0.3}
LATE_BUS = {"about_plant": False, "trouble": 0.1, "their_mood": -0.2}


def cared_for(meaning: dict[str, object], *, minutes: float = 0, who: str = "Anna", **more: dict[str, object]) -> Any:
    """What the last moment was like: bad news, and perhaps a plain question after it."""
    life = alive(news=meaning, small=SMALL, **more)
    moment = life.hear("news", NOON, "Anna")
    return life.hear("small thing", NOON + timedelta(minutes=minutes), who) if minutes else moment


def test_bad_news_of_somebody_weighs_for_hours_and_more_so_the_worse_it_is() -> None:
    felt = [current(faded(cared_for(news).mood_after, NOON + timedelta(hours=3), SETTINGS)).pleasure for news in (GRIEF, BREAK_UP, SMALL)]
    assert felt[0] < felt[1] - 0.05 < felt[2] - 0.1
    grief = cared_for(GRIEF)
    assert "sad" in describe(grief.feeling)
    assert grief.impulses == ("stay close",)


def test_a_small_grumble_stays_small() -> None:
    grumble, plain = cared_for(LATE_BUS), cared_for({key: value for key, value in LATE_BUS.items() if key != "trouble"})
    assert abs(grumble.feeling.pleasure - plain.feeling.pleasure) < 0.01
    assert grumble.impulses == plain.impulses


def test_caring_hardly_depends_on_liking() -> None:
    assert worry_about(heard(**GRIEF), 0.0) > 0.75 * worry_about(heard(**GRIEF), 1.0) > 0.7


def test_worry_grows_with_the_trouble_and_not_with_an_attack_or_its_own_fault() -> None:
    sizes = [worry_about(heard(trouble=step / 10), 0.5) for step in range(11)]
    assert sizes == sorted(sizes)
    assert sizes[1] < 0.02
    assert worry_about(heard(trouble=1.0, offence=1.0), 0.5) == worry_about(heard(trouble=1.0, own_fault=1.0), 0.5) == 0
    assert worry_about(heard(needs_help=True), 0.5) > 0.6
    assert worry_about(heard(may_need_help=True, trouble=0.9), 0.5) == 0


def test_the_same_bad_news_again_is_not_twice_as_bad() -> None:
    life = alive(news=GRIEF)
    felt = [life.hear("news", NOON + timedelta(minutes=minute), "Anna").mood_after.concern for minute in range(5)]
    assert felt == [pytest.approx(felt[0], abs=0.01)] * 5


def test_it_stays_close_to_them_for_hours_and_not_for_a_day() -> None:
    assert cared_for(GRIEF, minutes=90).impulses[0] == "stay close"
    assert cared_for(GRIEF, minutes=24 * 60).impulses[0] != "stay close"
    assert cared_for(LATE_BUS, minutes=90).impulses[0] != "stay close"


def first_wishes(news: dict[str, object], then: dict[str, object], *, gap: int, hours: float, text: str = "then") -> list[str]:
    """What it wants first with each of the messages after bad news, `gap` minutes apart."""
    life = alive(news=news, then=then)
    life.hear("news", NOON, "Anna")
    times = range(gap, round(60 * hours) + 1, gap)
    return [(life.hear(text, NOON + timedelta(minutes=minute), "Anna").impulses or ("",))[0] for minute in times]


OTHER_TALK = {"about_plant": False, "interest": 0.4, "surprise": 0.1}


@pytest.mark.parametrize("gap", [3, 10, 30])
@pytest.mark.parametrize("news", [GRIEF, BREAK_UP, SAD])
def test_it_goes_along_as_soon_as_they_turn_to_something_else(news: dict[str, object], gap: int) -> None:
    for interest in (0.3, 0.4, 0.7):
        assert "stay close" not in first_wishes(news, OTHER_TALK | {"interest": interest}, gap=gap, hours=2)
    small_question = OTHER_TALK | {"interest": 0.2}
    assert "stay close" not in first_wishes(news, small_question, gap=gap, hours=2, text="then what did you see today?")


@pytest.mark.parametrize("gap", [3, 10, 30])
def test_it_stays_while_they_say_next_to_nothing_or_talk_about_it_but_not_forever(gap: int) -> None:
    about_it = {"about_plant": False, "interest": 0.5, "trouble": 0.7, "their_mood": -0.4}
    assert set(first_wishes(GRIEF, about_it, gap=gap, hours=4)) == {"stay close"}
    for words in (SMALL, SMALL | {"interest": 0.2}):
        after_grief, after_break_up = (4, 1) if gap > 3 else (1.5, 0.75)  # so many words in a row make it tired
        assert set(first_wishes(GRIEF, words, gap=gap, hours=after_grief)) == {"stay close"}
        assert set(first_wishes(BREAK_UP, words, gap=gap, hours=after_break_up)) == {"stay close"}
        assert "stay close" not in first_wishes(GRIEF, words, gap=gap, hours=14)[-60 // gap :]
        assert "stay close" not in first_wishes(BREAK_UP, words, gap=gap, hours=6)[-60 // gap :]
        assert "stay close" not in first_wishes(SAD, words, gap=gap, hours=2)[-60 // gap :]  # it does not keep itself going


def test_it_follows_them_when_they_joke_again() -> None:
    life = alive(news=BREAK_UP, haha=JOKE)
    life.hear("news", NOON, "Anna")
    assert life.hear("haha a joke", NOON + timedelta(hours=1), "Anna").impulses[0] == "play along"


def test_somebody_elses_grief_changes_nothing_in_how_it_treats_others_and_is_not_told_them() -> None:
    life = alive(news=GRIEF, small=SMALL, how={"asks_how_it_is": True})
    life.hear("news", NOON, "Anna")
    other, plain = life.hear("small thing", NOON + timedelta(minutes=5), "Ben"), alive().hear("small thing", NOON, "Ben")
    assert other.impulses == plain.impulses
    assert "exclamation" not in life._model.prompts[-1][1]
    asked = life.hear("how are you", NOON + timedelta(minutes=6), "Ben")
    assert "Anna" not in " ".join(asked.reasons)
    assert "nothing to do with them" in " ".join(asked.reasons)
    assert "trouble" not in " ".join(asked.reasons)


def both_in_grief(*, apart: float = 20, first: dict[str, object] = GRIEF, then: dict[str, object] = GRIEF) -> Life:
    """Anna tells bad news, and Ben does some minutes later."""
    how = {"asks_how_it_is": True, "about_plant": True}
    life = alive(news=first, mine=then, small=SMALL, how=how, better={"their_mood": 1.0, "about_plant": False})
    life.hear("news", NOON, "Anna")
    life.hear("mine too", NOON + timedelta(minutes=apart), "Ben")
    return life


@pytest.mark.parametrize(("first", "then"), [(GRIEF, GRIEF), (BREAK_UP, GRIEF), (GRIEF, BREAK_UP), (BREAK_UP, BREAK_UP)])
def test_two_people_in_trouble_each_get_their_own_and_neither_is_told_it_is_not_theirs(
    first: dict[str, object], then: dict[str, object],
) -> None:
    for minutes, (who, other) in ((22, ("Ben", "Anna")), (70, ("Anna", "Ben")), (70, ("Ben", "Anna"))):
        life = both_in_grief(first=first, then=then)
        small = life.hear("small thing", NOON + timedelta(minutes=minutes), who)
        assert small.impulses[0] == "stay close"
        asked = life.hear("how are you", NOON + timedelta(minutes=minutes + 1), who)
        told = " ".join(asked.reasons)
        assert "nothing to do with them" not in told
        assert "What they are going through matters to it" in told
        assert other not in told
        assert "nothing to do with them" not in life._model.prompts[-1][1]


def test_of_two_troubles_a_far_worse_one_is_named_without_whose_it_is() -> None:
    life = both_in_grief(then=BREAK_UP | {"trouble": 0.6})
    told = " ".join(life.hear("how are you", NOON + timedelta(minutes=21), "Ben").reasons)
    assert "Something else from earlier weighs on it too." in told
    assert "nothing to do with them" not in told
    assert "Anna" not in told


def test_when_one_of_two_is_well_again_the_other_still_weighs() -> None:
    life = both_in_grief()
    after = life.hear("better now", NOON + timedelta(minutes=30), "Ben").mood_after
    assert after.concern_for("ben") == 0
    assert after.concern_for("anna") > 0.7
    assert life.hear("small thing", NOON + timedelta(minutes=31), "Anna").impulses[0] == "stay close"


def test_bad_news_told_before_the_name_belongs_to_the_name() -> None:
    how = {"asks_how_it_is": True, "about_plant": True}
    life = alive(news=GRIEF, called=SMALL | {"name": "Zoe"}, how=how)
    life.hear("news", NOON, None)
    named = life.hear("called Zoe", NOON + timedelta(minutes=2), None)
    assert named.impulses[0] == "stay close"
    assert "nothing to do with them" not in " ".join(named.reasons)
    assert set(life.state.mood.concerns) == {"zoe"}
    assert "What they are going through" in " ".join(life.hear("how are you", NOON + timedelta(minutes=3), "Zoe").reasons)


def test_its_reason_is_their_trouble_and_never_something_they_did() -> None:
    reasons = " ".join(cared_for(GRIEF).reasons)
    assert "matters to it" in reasons
    assert "stings" not in reasons


def test_that_they_are_well_again_takes_it_away() -> None:
    life = alive(news=GRIEF, better={"their_mood": 0.9, "about_plant": False})
    sad = life.hear("news", NOON, "Anna").mood_after.concern
    assert life.hear("better news", NOON + timedelta(minutes=30), "Ben").mood_after.concern == pytest.approx(sad, abs=0.06)
    assert life.hear("better now", NOON + timedelta(minutes=31), "Anna").mood_after.concern < 0.3 * sad


def test_grief_is_no_reason_to_want_quiet_or_to_hold_them() -> None:
    life = alive(news=GRIEF, bye={"leaves": True, "about_plant": False})
    before = apart_from_concern(life.hear("news", NOON, "Anna").mood_after).pleasure
    assert before > -0.2
    life.hear("bye now", NOON + timedelta(minutes=2), "Anna")
    prompt = life._model.prompts[-1][1]
    assert "stings" not in prompt
    assert "clearly sad" not in prompt


def test_words_that_were_not_for_it_or_that_no_listener_understood_worry_it_as_before() -> None:
    beside = alive(news=GRIEF | {"is_for_plant": False}).hear("news", NOON, "Anna", is_addressed=False, is_overheard=True)
    assert beside.mood_after.concern == 0
    assert cared_for(SAD).mood_after.concern == 0


def test_what_they_want_forgotten_no_longer_weighs() -> None:
    fact = "their father died"
    life = alive(news=GRIEF | {"facts": ({"text": fact},)}, sad=GRIEF, forget={"asks_to_forget": True, "forget": (fact,)})
    assert life.hear("news", NOON, "Anna").mood_after.concern > 0.5
    life.hear("so sad", NOON + timedelta(minutes=1), "Anna")
    life.hear("news too", NOON + timedelta(minutes=1), "Ben")
    life.hear("forget that", NOON + timedelta(minutes=2), "Anna")
    assert set(life.state.mood.concerns) == {"ben"}


def test_a_grief_told_in_many_words_goes_with_the_first_of_them() -> None:
    fact = "their father died"
    life = alive(news=GRIEF | {"facts": ({"text": fact},)}, sad=GRIEF, forget={"asks_to_forget": True, "forget": (fact,)})
    life.hear("news", NOON, "Anna")
    for minute in range(1, 7):
        life.hear("so sad", NOON + timedelta(minutes=minute), "Anna")
    life.hear("forget that", NOON + timedelta(minutes=8), "Anna")
    assert not life.state.mood.concerns


def test_a_small_trouble_among_many_words_of_grief_is_no_part_of_it() -> None:
    exam = "they failed an exam"
    life = alive(
        news=GRIEF, sad=GRIEF, exam=BREAK_UP | {"trouble": 0.4, "facts": ({"text": exam},)},
        forget={"asks_to_forget": True, "forget": (exam,)},
    )
    for minute, words in enumerate(("news", "exam went badly", *["so sad"] * 5, "forget the test")):
        life.hear(words, NOON + timedelta(minutes=minute), "Anna")
    assert life.state.mood.concern_for("anna") > 0.7


def test_to_forget_a_later_smaller_trouble_leaves_the_older_grief() -> None:
    exam = "they failed an exam"
    life = alive(
        news=GRIEF, exam=BREAK_UP | {"trouble": 0.4, "facts": ({"text": exam},)}, forget={"asks_to_forget": True, "forget": (exam,)},
    )
    life.hear("news", NOON, "Anna")
    life.hear("exam went badly", NOON + timedelta(hours=14), "Anna")
    life.hear("forget the test", NOON + timedelta(hours=14, minutes=1), "Anna")
    assert [one.time for one in life.state.mood.concerns["anna"]] == [NOON]


@pytest.mark.parametrize("name", ["dig in", "take it lightly"])
def test_it_is_not_curt_with_whoever_told_of_trouble(name: str) -> None:
    found, low = (subject.Impulse(name, 1.0),), Pad(pleasure=-0.4, arousal=0.0, dominance=0.0)
    assert subject.SHORT in subject.directions(found, low, 0.0)
    assert subject.SHORT not in subject.directions(found, low, 0.0, concern=0.3)


def test_to_forget_something_else_does_not_end_the_grief() -> None:
    exam = "they failed an exam"
    life = alive(
        news=GRIEF, exam=BREAK_UP | {"trouble": 0.4, "facts": ({"text": exam},)}, haha=JOKE,
        please={"asks_to_forget": True}, forget={"asks_to_forget": True, "forget": (exam,)},
    )
    life.hear("news", NOON, "Anna")
    life.hear("exam went badly", NOON + timedelta(minutes=1), "Anna")
    life.hear("haha a joke", NOON + timedelta(minutes=2), "Anna")
    for minute, words in ((3, "please forget that joke"), (4, "forget the test")):
        life.hear(words, NOON + timedelta(minutes=minute), "Anna")
        assert life.state.mood.concern_for("anna") > 0.7
    assert len(life.state.mood.concerns["anna"]) == 1
    life.hear("forget everything about me", NOON + timedelta(minutes=5), "Ben")
    assert life.state.mood.concern_for("anna") > 0.7
    assert life.forget_everything("Anna")
    assert not life.state.mood.concerns
