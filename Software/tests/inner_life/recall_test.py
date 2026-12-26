"""Which memories surface, which do not, and why."""

from __future__ import annotations

from datetime import timedelta
from random import Random
import time
from typing import TYPE_CHECKING

import pytest

from src.inner_life.config import Settings, Switches
from src.inner_life.ports import ServiceError
from src.inner_life.recall import Relation, recall, search
from src.inner_life.types import EventKind, Exchange, Need, Pad

from .fakes import AFRAID, HAPPY, NOON, WordEmbedder, make_body, make_memory, make_situation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.inner_life.types import Memory, RecalledMemory, Situation

SETTINGS = Settings()
NOW = NOON + timedelta(days=1)
DRY = make_situation(time=NOW, body=make_body(NOW, water=0.1))
COLD_MEMORY = {"needs": {Need.WATER: 1.0, Need.WARMTH: 0.1}, "facts": ("It is 4 C.",), "story": "I froze by the window."}
SHUFFLED = Switches(shuffled_recall=True, mood_bias=False)


class BrokenEmbedder(WordEmbedder):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        msg = f"no model for {len(texts)} texts, {self.name} is broken"
        raise ServiceError(msg)


class SameEmbedder(WordEmbedder):
    """Finds every text alike."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [super(SameEmbedder, self).embed(["same"])[0] for _ in texts]


def surfaced(situation: Situation, memories: Sequence[Memory], feeling: Pad | None = None, **changes: object) -> tuple[RecalledMemory, ...]:
    given = {"now": NOW, "embedder": WordEmbedder(), "settings": SETTINGS, "switches": Switches(), "rng": Random(1)}  # noqa: S311
    return recall(situation, feeling, memories, **{**given, **changes})


def ids(found: Sequence[RecalledMemory]) -> list[str]:
    return [one.memory.id for one in found]


# ---------- the situation ----------


def test_the_same_need_comes_back_and_another_does_not() -> None:
    found = surfaced(DRY, [make_memory("cold", **COLD_MEMORY), make_memory("dry")])
    assert ids(found) == ["dry"]
    assert found[0].likeness > 0.9
    assert "water" in " ".join(found[0].reasons)
    assert "need unmet" in " ".join(found[0].reasons)


def test_nothing_is_a_normal_result() -> None:
    assert surfaced(DRY, []) == ()
    assert surfaced(DRY, [make_memory("cold", **COLD_MEMORY)]) == ()


@pytest.mark.parametrize("kind", [EventKind.QUIET, EventKind.NIGHT_BEGAN, EventKind.REFLECTION])
def test_a_comfortable_routine_moment_surfaces_nothing(kind: EventKind) -> None:
    """All needs met then and now, the same event, the same words, and often recalled: still nothing to be reminded of."""
    text = "Soil moisture is 35%."
    for comfort in (1.0, 0.9):
        body = make_body(NOW, **dict.fromkeys(Need, comfort))
        memories = [make_memory(str(n), event_kind=kind, facts=(text,), needs=dict.fromkeys(Need, comfort), strength=2.0) for n in range(9)]
        assert surfaced(make_situation(text, kind=kind, body=body), [*memories, make_memory("dry", strength=2.0)], HAPPY) == ()


def test_a_touch_reminds_of_a_touch() -> None:
    touch = make_situation("The pot was tapped 2 times.", kind=EventKind.TOUCHED)
    memory = make_memory("touch", event_kind=EventKind.TOUCHED, facts=("The pot was tapped 1 time.",), needs={})
    assert ids(surfaced(touch, [make_memory("dry"), memory])) == ["touch"]


def test_needs_have_no_part_when_body_feeling_is_off() -> None:
    quiet = make_situation("Nothing happened.", kind=EventKind.QUIET, body=make_body(NOW, water=0.1))
    assert ids(surfaced(quiet, [make_memory()])) == ["m1"]
    assert surfaced(quiet, [make_memory()], switches=Switches(body=False)) == ()


def test_an_unreliable_need_has_no_part() -> None:
    needs = tuple(state.model_copy(update={"reliable": False}) for state in make_body(NOW, water=0.1).needs)
    quiet = make_situation("Nothing.", kind=EventKind.QUIET, body=make_body(NOW).model_copy(update={"needs": needs}))
    assert surfaced(quiet, [make_memory()]) == ()


def test_a_person_can_bring_back_a_memory_with_words() -> None:
    moved = make_memory("anna", story="Anna moved me to the kitchen window.", needs={}, facts=("The pot was moved.",))
    memories = [make_memory("dry"), moved]
    chat = make_situation("Soil moisture is 35%.", kind=EventKind.CHAT, message="Do you remember when Anna moved you to the window?")
    found = surfaced(chat, memories)
    assert ids(found) == ["anna"]
    assert "words" in " ".join(found[0].reasons)
    assert surfaced(chat.model_copy(update={"event": chat.event.model_copy(update={"message": "Hello!"})}), memories) == ()


def test_without_text_similarity_needs_and_kind_still_work() -> None:
    found = surfaced(DRY, [make_memory("dry"), make_memory("cold", **COLD_MEMORY)], embedder=BrokenEmbedder())
    assert ids(found) == ["dry"]
    assert any("no model" in reason for reason in found[0].reasons)
    touch = make_situation("Tapped.", kind=EventKind.TOUCHED)
    assert ids(surfaced(touch, [make_memory(event_kind=EventKind.TOUCHED, needs={})], embedder=BrokenEmbedder())) == ["m1"]


# ---------- strength and time ----------


def test_the_future_does_not_surface() -> None:
    memories = [make_memory("past"), make_memory("now", time=NOW), make_memory("future", time=NOW + timedelta(seconds=1))]
    assert set(ids(surfaced(DRY, memories))) == {"past", "now"}
    assert set(ids(surfaced(DRY, memories, switches=SHUFFLED))) == {"past", "now"}
    assert "future" not in ids(search("dry soil", memories, now=NOW, embedder=WordEmbedder(), settings=SETTINGS, n=9))


def test_a_faded_memory_does_not_surface_but_can_be_searched() -> None:
    faded = make_memory(strength=0.05)
    assert surfaced(DRY, [faded], settings=Settings(recall_floor=0)) == ()
    assert ids(search("dry soil", [faded], now=NOW, embedder=WordEmbedder(), settings=SETTINGS, n=3)) == ["m1"]


def test_fading_lets_a_memory_sink_below_a_fresh_one() -> None:
    found = surfaced(DRY, [make_memory("old", strength=0.6), make_memory("fresh")])
    assert ids(found) == ["fresh", "old"]
    assert found[1].score < found[0].score


def test_much_recalled_memories_do_not_crowd_out_better_matches() -> None:
    """Strength above 1 is a reserve against fading, not a way to surface in unlike situations."""
    worn = make_memory("worn", strength=2.0, needs={Need.WATER: 0.1, Need.WARMTH: 0.1}, facts=("It is 4 C.",))
    found = surfaced(DRY, [worn, make_memory("dry")])
    assert ids(found) == ["dry", "worn"]
    assert found[1].strength > 1.9
    assert surfaced(DRY, [make_memory("cold", strength=2.0, **COLD_MEMORY)]) == ()


# ---------- mood ----------


def test_mood_prefers_memories_that_felt_like_now() -> None:
    memories = [make_memory("happy", feeling=HAPPY), make_memory("sad", feeling=AFRAID)]
    one = Settings(recall_places=1)
    assert ids(surfaced(DRY, memories, AFRAID, settings=one)) == ["sad"]
    assert ids(surfaced(DRY, memories, HAPPY, settings=one)) == ["happy"]
    for quiet in (surfaced(DRY, memories, None), surfaced(DRY, memories, AFRAID, switches=Switches(mood_bias=False))):
        assert [found.mood_bonus for found in quiet] == [0, 0]


@pytest.mark.parametrize("limit", [0.0, 0.25, 1.0])
def test_the_mood_bonus_keeps_its_limit(limit: float) -> None:
    (found,) = surfaced(DRY, [make_memory()], AFRAID, settings=Settings(mood_bonus_limit=limit))
    assert found.mood_bonus <= limit * found.score + 1e-9
    assert found.score == pytest.approx(found.likeness * found.strength + found.mood_bonus)
    if limit == 0.25:
        assert found.mood_bonus == pytest.approx(0.25 * found.score)


def test_a_sad_plant_does_not_find_only_sad_memories() -> None:
    sad = [make_memory(f"sad{n}", feeling=AFRAID, strength=0.95) for n in range(20)]
    happy = [make_memory(f"happy{n}", feeling=HAPPY) for n in range(5)]
    found = surfaced(DRY, [*sad, *happy], AFRAID)
    assert len(found) == 3
    assert sum(one.memory.peak == HAPPY for one in found) == 1
    assert any("best match" in reason for one in found if one.memory.peak == HAPPY for reason in one.reasons)
    equal = [memory.model_copy(update={"strength": 1.0}) for memory in sad]  # nothing but the mood sets them apart
    assert {one.memory.peak for one in surfaced(DRY, [*equal, *happy], AFRAID)} == {AFRAID, HAPPY}


def test_mood_alone_brings_nothing_back() -> None:
    """The floor holds for the situation, so mood decides which memories surface, never how many."""
    weak = make_memory(strength=0.3)
    assert surfaced(DRY, [weak], AFRAID) == ()


# ---------- switches ----------


def test_recall_can_be_switched_off() -> None:
    assert surfaced(DRY, [make_memory()], switches=Switches(recall=False, memory=False)) == ()


def test_a_question_about_a_need_finds_when_it_went_unmet() -> None:
    memories = [make_memory("dry"), make_memory("cold", **COLD_MEMORY)]
    asked = make_situation("Soil moisture is 35%.", kind=EventKind.CHAT, message="Do you remember when you were thirsty?")
    assert ids(surfaced(asked, memories))[0] == "dry"
    assert "cold" not in ids(surfaced(asked, memories))


def test_shuffled_recall_returns_as_many_random_memories() -> None:
    dry = [make_memory(f"dry{n}") for n in range(2)]
    others = [make_memory(f"cold{n}", **COLD_MEMORY) for n in range(30)]
    faded = [make_memory(f"faded{n}", strength=0.01) for n in range(30)]
    draws = [ids(surfaced(DRY, [*dry, *others, *faded], switches=SHUFFLED, rng=Random(seed))) for seed in range(30)]  # noqa: S311
    assert {len(draw) for draw in draws} == {2}
    assert len({tuple(draw) for draw in draws}) > 20
    assert not [id_ for draw in draws for id_ in draw if id_.startswith("faded")]
    assert surfaced(DRY, others, switches=SHUFFLED) == ()
    assert "random" in " ".join(surfaced(DRY, dry, switches=SHUFFLED)[0].reasons)


@pytest.mark.parametrize("switches", [Switches(), SHUFFLED])
def test_equal_input_gives_equal_output(switches: Switches) -> None:
    memories = [make_memory(str(n), feeling=HAPPY if n % 2 else AFRAID) for n in range(40)]
    first = surfaced(DRY, memories, AFRAID, switches=switches)
    assert first == surfaced(DRY, memories, AFRAID, switches=switches)
    assert first == surfaced(DRY, memories[::-1], AFRAID, switches=switches)


# ---------- one trouble, told several times ----------


def test_a_trouble_that_goes_on_does_not_remind_of_itself() -> None:
    def still_dry(hours: float) -> Situation:
        body = make_body(NOW, water=0.1)
        needs = tuple(need.model_copy(update={"unmet_hours": hours}) if need.need == Need.WATER else need for need in body.needs)
        return make_situation(time=NOW, body=body.model_copy(update={"needs": needs}))

    memories = [make_memory("this_morning", time=NOW - timedelta(hours=5)), make_memory("last_month", time=NOW - timedelta(days=30))]
    assert ids(surfaced(still_dry(6), memories)) == ["last_month"]
    assert set(ids(surfaced(still_dry(2), memories))) == {"this_morning", "last_month"}
    asked = still_dry(6).event.model_copy(update={"kind": EventKind.CHAT, "message": "Do you remember being thirsty?"})
    assert "this_morning" in ids(surfaced(still_dry(6).model_copy(update={"event": asked}), memories))


def test_a_touch_in_a_drought_still_reminds_of_the_touch_before() -> None:
    body = make_body(NOW, water=0.0)
    needs = tuple(need.model_copy(update={"unmet_hours": 72.0}) if need.need == Need.WATER else need for need in body.needs)
    touch = make_situation("The pot was tapped 2 times.", kind=EventKind.TOUCHED, time=NOW, body=body.model_copy(update={"needs": needs}))
    facts = ("The pot was tapped 1 time.",)
    before = make_memory("touch", time=NOW - timedelta(hours=9), event_kind=EventKind.TOUCHED, facts=facts, needs={Need.WATER: 0.0})
    assert ids(surfaced(touch, [before])) == ["touch"]


def test_an_episode_a_moment_and_a_night_of_one_trouble_count_once() -> None:
    began, ended = NOON - timedelta(days=9), NOON - timedelta(days=5)
    memories = [
        make_memory(f"x/episode/{began.isoformat()}-water", time=ended),
        make_memory("moment", time=began + timedelta(days=1), kind="moment"),
        make_memory("night", time=ended + timedelta(hours=9), kind="night", event_kind=EventKind.NIGHT_BEGAN),
        make_memory("older", time=NOON - timedelta(days=40), kind="night"),
    ]
    found = ids(surfaced(DRY, memories))
    assert len(found) == 2
    assert "older" in found


# ---------- looking back on purpose ----------


def asked(message: str, **comfort: float) -> Situation:
    return make_situation("Soil moisture is 35%.", kind=EventKind.CHAT, time=NOW, message=message, body=make_body(NOW, **comfort))


DAYS_AGO = [
    make_memory(str(days), time=NOW - timedelta(days=days, hours=1), kind="night", importance=importance, facts=(f"Day {days}.",), story="")
    for days, importance in ((0, 0.3), (1, 0.6), (3, 1.0), (5, 0.9), (20, 1.0))
]  # NOW is a Monday


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("How has this week been for you?", ["3", "5", "1"]),
        ("How have you been lately?", ["3", "5", "1"]),
        ("How was your day?", ["0"]),
        ("How was yesterday?", ["1"]),
        ("How did last week go?", ["3", "5", "1"]),
        ("How do you look back on this month?", ["3", "20", "5"]),
        ("Were you thirsty? How was your week?", ["3", "5", "1"]),
        ("Good morning, how are you today?", []),
        ("I had a busy week.", []),
        ("Hello!", []),
        ("How was it?", []),
    ],
)
def test_only_a_person_who_asks_to_look_back_gets_that_time(message: str, expected: list[str]) -> None:
    found = surfaced(asked(message), DAYS_AGO)
    assert ids(found) == expected
    assert all("asked about" in " ".join(one.reasons) for one in found)


def test_looking_back_works_in_the_middle_of_trouble_and_keeps_to_the_need_that_is_asked_about() -> None:
    cold = make_memory("cold", **{**COLD_MEMORY, "time": NOW - timedelta(days=2)})
    assert ids(surfaced(asked("How was your week?", water=0.0), [*DAYS_AGO[:2], cold]))
    assert ids(surfaced(asked("Have you been cold? How was last week?"), [*DAYS_AGO, cold])) == ["cold"]


# ---------- searching ----------


@pytest.mark.parametrize("switches", [Switches(), SHUFFLED])
def test_a_time_without_memories_brings_up_no_other_time(switches: Switches) -> None:
    drought = make_memory("drought", time=NOW - timedelta(days=20))
    assert ids(surfaced(asked("Hello!", water=0.1), [drought], switches=switches)) == ["drought"]
    assert surfaced(asked("How was yesterday?", water=0.1), [drought], switches=switches) == ()


def test_the_day_on_which_something_happened_is_not_today() -> None:
    drought = make_memory("drought", time=NOW - timedelta(days=20))
    assert ids(surfaced(asked("Do you remember the day your soil was so dry?", water=0.1), [drought])) == ["drought"]


@pytest.mark.parametrize("limit", [0.9, 1.0])
def test_whoever_was_there_never_makes_the_whole_score(limit: float) -> None:
    memory = make_memory("dry", who=("Anna",))
    (found,) = surfaced(DRY, [memory], relation=Relation("Anna"), settings=Settings(relation_bonus_limit=limit))
    assert 0 < found.relation_bonus <= 0.9 * found.score


def test_search_finds_by_words_and_returns_the_best_first() -> None:
    memories = [
        make_memory("window", story="Anna moved me to the window.", facts=()),
        make_memory("dry"),
        make_memory("anna", story="Anna sang.", facts=()),
    ]
    given = {"now": NOW, "settings": SETTINGS}
    for embedder in (WordEmbedder(), BrokenEmbedder()):
        assert ids(search("Anna moved window", memories, embedder=embedder, n=2, **given)) == ["window", "anna"]
        assert search("xylophone", memories, embedder=embedder, n=2, **given) == ()
        assert search(" ", memories, embedder=embedder, n=2, **given) == ()
        assert search("Anna", memories, embedder=embedder, n=0, **given) == ()


def test_five_thousand_memories_are_fast() -> None:
    class ReadyEmbedder(WordEmbedder):
        """Known vectors, so that only recall itself is timed."""

        known: dict[str, list[float]]

        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            return [self.known[text] for text in texts]

    memories = [
        make_memory(str(n), facts=(f"Soil moisture is {n / 100}%.",), feeling=HAPPY if n % 2 else AFRAID, needs={Need.WATER: n / 5000})
        for n in range(5000)
    ]
    texts = [*DRY.fact_texts, *(memory.facts[0] for memory in memories)]
    ReadyEmbedder.known = dict(zip(texts, WordEmbedder().embed(texts), strict=True))
    started = time.perf_counter()
    assert len(surfaced(DRY, memories, AFRAID, embedder=ReadyEmbedder())) == 3
    assert time.perf_counter() - started < 0.8


# ---------- earlier talks ----------

TALKED = {"kind": "talk", "event_kind": EventKind.CHAT, "needs": {}, "who": ("Tom",), "story": ""}
PIZZA = {**TALKED, "facts": ("Tom and the plant talked for 31 minutes.", 'Tom said: "pineapple on pizza is the best thing ever"')}


def chat(message: str) -> Situation:
    return make_situation(kind=EventKind.CHAT, time=NOW, message=message)


def line(text: str) -> Exchange:
    return Exchange(time=NOW - timedelta(minutes=1), speaker="person", text=text, who="Tom")


@pytest.mark.parametrize("message", ["why?", "lol tom", "hm good point", "haha i love that", "why that one"])
def test_a_reaction_stays_in_the_talk_that_goes_on(message: str) -> None:
    assert not surfaced(chat(message), [make_memory(**PIZZA)], talk=[line("pineapple on pizza is the best thing ever")],
                        embedder=SameEmbedder())


def test_a_new_subject_does_not_bring_back_what_was_said_just_before_it() -> None:
    assert not surfaced(chat("do you believe in luck?"), [make_memory(**PIZZA)], talk=[line("pineapple on pizza is the best thing")])


def test_an_earlier_talk_comes_back_for_its_own_subject_also_soon_again() -> None:
    lately = make_memory(**PIZZA, times_recalled=1, last_recalled=NOW - timedelta(hours=1))
    assert surfaced(chat("still against pineapple on pizza?"), [lately], embedder=SameEmbedder())


def test_an_earlier_talk_rests_after_it_came_back() -> None:
    message = "the best thing ever is a thing on a thing"  # as chatty as that talk, and about nothing in it
    fresh = make_memory(**PIZZA)
    rested = fresh.model_copy(update={"times_recalled": 1, "last_recalled": NOW - timedelta(hours=1)})
    likely = SETTINGS.model_copy(update={"recall_floor": 0.01})
    found = [bool(surfaced(chat(message), [one], settings=likely, embedder=SameEmbedder())) for one in (fresh, rested)]
    assert found == [True, False]
