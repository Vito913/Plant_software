"""One current feeling: emotion that passes in hours on top of mood that passes in days."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.inner_life.appraisal import appraise
from src.inner_life.config import Settings, Switches
from src.inner_life.mood import (
    apart_from_concern,
    cared,
    close_episodes,
    concern_moved,
    current,
    faded,
    felt,
    lasting,
    reflected,
    with_concern_for,
)
from src.inner_life.types import (
    NEUTRAL,
    Appraisal,
    BodyState,
    EventKind,
    Fact,
    Judgement,
    LifeState,
    MoodState,
    Need,
    NeedState,
    Pad,
    RecalledMemory,
    Reflection,
    Sensor,
    Situation,
)

from .fakes import AFRAID, HAPPY, NOON, make_body, make_memory, make_situation

SETTINGS = Settings()
SERENE = Settings(temperament=Pad(pleasure=0.2, arousal=-0.1, dominance=0.1))
NEWBORN = MoodState(updated=NOON)
WORST = Pad(pleasure=-1, arousal=1, dominance=-1)
MIXED = MoodState(updated=NOON, emotion=Pad(pleasure=-0.6, arousal=0.8, dominance=-0.4), mood=Pad(pleasure=0.4, dominance=-0.2))


def later(hours: float) -> datetime:
    return NOON + timedelta(hours=hours)


def feeling(pad: Pad = AFRAID, strength: float = 0.9, importance: float = 0.3) -> Appraisal:
    return Appraisal(feeling=pad, strength=strength, importance=importance, emotion="frightened")


def dry(
    hours: float = 0,
    *,
    kind: EventKind = EventKind.NEED_UNMET,
    side: str = "too_little",
    unmet: float = 0,
    comfort: float = 0.1,
) -> Situation:
    time = later(hours)
    water = NeedState.model_validate({"need": "water", "comfort": comfort, "side": side, "unmet_hours": unmet})
    others = tuple(state for state in make_body(time).needs if state.need != Need.WATER)
    situation = make_situation(kind=kind, time=time, body=BodyState(time=time, needs=(water, *others), facts=()))
    return situation.model_copy(update={"event": situation.event.model_copy(update={"needs": (Need.WATER,)})})


def met_in_a_drought(hours: float = 0, *, water: float = 0.0) -> Situation:
    """Warm enough again, while the soil is as dry as `water` says."""
    time = later(hours)
    body = make_body(time, water=water, gut_strength=1 - water)
    situation = make_situation("The need for warmth is met again.", kind=EventKind.NEED_MET, time=time, body=body)
    return situation.model_copy(update={"event": situation.event.model_copy(update={"needs": (Need.WARMTH,)})})


def chat(hours: float = 0, body: BodyState | None = None) -> Situation:
    return make_situation("A person spoke.", kind=EventKind.CHAT, time=later(hours), message="I hate you", body=body)


def assert_close(first: Pad, second: Pad, tolerance: float = 1e-9) -> None:
    assert first.values == pytest.approx(second.values, abs=tolerance)


# ---------- fading ----------


def test_a_newborn_feels_its_temperament() -> None:
    assert current(LifeState.newborn(NOON, SERENE.temperament).mood) == SERENE.temperament


def test_emotion_and_mood_have_their_own_half_lives() -> None:
    after = faded(MIXED, later(3), SETTINGS)
    assert after.emotion.pleasure == pytest.approx(-0.3)
    assert faded(MIXED, later(48), SETTINGS).mood.pleasure == pytest.approx(0.2)
    assert after.updated == later(3)


def test_the_feeling_returns_to_the_temperament() -> None:
    assert_close(current(faded(MIXED, later(24 * 60), SERENE)), SERENE.temperament, 1e-6)
    resting = LifeState.newborn(NOON, SERENE.temperament).mood
    assert_close(current(faded(resting, later(500), SERENE)), SERENE.temperament)


def test_nothing_fades_past_its_goal() -> None:
    for hours in range(0, 400, 7):
        after = faded(MIXED, later(hours), SERENE)
        assert -0.6 <= after.emotion.pleasure <= 0
        assert 0.2 <= after.mood.pleasure <= 0.4


def test_many_small_steps_equal_one_big_step() -> None:
    state = felt(MIXED, feeling(importance=0.9), chat(), SERENE)
    stepped = state
    for minute in range(1, 1441):
        stepped = faded(stepped, later(minute / 60), SERENE)
    once = faded(state, later(24), SERENE)
    assert_close(stepped.emotion, once.emotion)
    assert_close(stepped.mood, once.mood)
    assert_close(stepped.episodes[0].end, once.episodes[0].end)


@pytest.mark.parametrize("hours", [0, -1, -1000])
def test_a_clock_that_goes_back_changes_nothing(hours: float) -> None:
    assert faded(MIXED, later(hours), SETTINGS) == MIXED


def test_summer_time_does_not_add_or_lose_an_hour() -> None:
    zone = ZoneInfo("Europe/Amsterdam")
    for start in (datetime(2025, 3, 30, 1, tzinfo=zone), datetime(2025, 10, 26, 1, tzinfo=zone)):
        end = datetime.fromtimestamp(start.timestamp() + 3 * 3600, zone)
        assert faded(MIXED.model_copy(update={"updated": start}), end, SETTINGS).emotion.pleasure == pytest.approx(-0.3)


# ---------- taking in a feeling ----------


@pytest.mark.parametrize("before", [NEWBORN, MIXED, felt(NEWBORN, feeling(HAPPY), chat(), SETTINGS)])
def test_a_strong_feeling_is_felt_at_once(before: MoodState) -> None:
    after = felt(before, feeling(), chat(), SETTINGS)
    assert current(after).distance(AFRAID) < 0.05


def test_mood_takes_its_share() -> None:
    after = felt(NEWBORN, feeling(), chat(), SETTINGS)
    assert_close(after.mood, NEUTRAL.towards(AFRAID, SETTINGS.mood_uptake))


def test_a_feeling_without_strength_changes_nothing() -> None:
    after = felt(MIXED, feeling(strength=0), chat(), SETTINGS)
    assert_close(current(after), current(MIXED))
    assert_close(after.mood, MIXED.mood)


def test_fading_until_the_event_is_included() -> None:
    assert_close(current(felt(MIXED, feeling(strength=0), chat(5), SETTINGS)), current(faded(MIXED, later(5), SETTINGS)))


@pytest.mark.parametrize("gap_hours", [0, 1 / 60, 1, 6, 48])
def test_repeating_an_event_stays_bounded_by_its_feeling(gap_hours: float) -> None:
    state = NEWBORN
    for turn in range(500):
        state = felt(state, feeling(), chat(turn * gap_hours), SETTINGS)
        for value, mood, limit in zip(current(state).values, state.mood.values, AFRAID.values, strict=True):
            assert abs(value) <= abs(limit) + 1e-9
            assert abs(mood) <= abs(limit) + 1e-9


def test_many_small_events_in_an_hour_do_no_more_than_one() -> None:
    small = feeling(strength=0.1)
    one = felt(NEWBORN, small, chat(), SETTINGS)
    many = NEWBORN
    for minute in range(60):
        many = felt(many, small, chat(minute / 60), SETTINGS)
    assert current(one).size == pytest.approx(0.2)
    assert current(many).size <= current(one).size + 1e-9
    assert many.mood.size <= 1.5 * one.mood.size


def test_a_strong_event_repeated_for_an_hour_hardly_moves_mood_further() -> None:
    one = felt(NEWBORN, feeling(), chat(), SETTINGS)
    many = NEWBORN
    for minute in range(60):
        many = felt(many, feeling(), chat(minute / 60), SETTINGS)
    assert many.mood.size <= 1.5 * one.mood.size


def test_mild_bad_news_does_not_cheer_up() -> None:
    afraid = felt(NEWBORN, feeling(), chat(), SETTINGS)
    after = felt(afraid, feeling(Pad(pleasure=-0.2, arousal=0.1, dominance=-0.1), strength=0.2), chat(), SETTINGS)
    assert_close(current(after), current(afraid))


def test_good_news_soothes_by_its_strength() -> None:
    afraid = felt(NEWBORN, feeling(), chat(), SETTINGS)
    a_little = current(felt(afraid, feeling(HAPPY, strength=0.1), chat(), SETTINGS)).pleasure
    fully = current(felt(afraid, feeling(HAPPY, strength=0.8), chat(), SETTINGS)).pleasure
    assert AFRAID.pleasure < a_little < 0 < fully


def test_a_met_need_is_felt_although_other_trouble_stays() -> None:
    awful = felt(NEWBORN, feeling(Pad(pleasure=-0.8, arousal=0.2, dominance=-0.6)), dry(), SETTINGS)
    better = feeling(Pad(pleasure=-0.6, arousal=0.2, dominance=-0.5))
    relieved = felt(awful, better, met_in_a_drought(1), SETTINGS)
    repeated = felt(awful, better, dry(1), SETTINGS)
    assert current(repeated).pleasure < -0.65
    assert current(relieved).pleasure == pytest.approx(-0.6)
    happy = felt(NEWBORN, feeling(HAPPY), chat(), SETTINGS)
    assert current(felt(happy, feeling(Pad(pleasure=0.2)), met_in_a_drought(0), SETTINGS)).pleasure == pytest.approx(HAPPY.pleasure)


# ---------- a trouble that stays, and a time in which nothing happens ----------

THIRST = Pad(pleasure=-0.7, arousal=0.2, dominance=-0.4)


def thirsty(rounds: int = 1, pad: Pad = THIRST) -> MoodState:
    """Soil that stays as dry as it was, told anew every three hours."""
    state = NEWBORN
    for place in range(rounds):
        state = felt(state, feeling(pad, strength=0.8), dry(3 * place), SETTINGS)
    return state


def test_a_need_that_stays_unmet_is_felt_evenly() -> None:
    state, felt_then = NEWBORN, []
    for place in range(8):
        state = felt(state, feeling(THIRST, strength=0.8), dry(3 * place), SETTINGS)
        felt_then += [current(faded(state, later(3 * place + step / 4), SETTINGS)).pleasure for step in range(13)]
    assert max(felt_then) - min(felt_then) < 0.03


def test_thirst_follows_the_body_down_and_up() -> None:
    worse = felt(thirsty(2), feeling(Pad(pleasure=-0.9, arousal=0.2, dominance=-0.5), strength=0.9), dry(6), SETTINGS)
    assert current(worse).pleasure == pytest.approx(-0.9)
    milder = felt(thirsty(2), feeling(Pad(pleasure=-0.3, arousal=0.1, dominance=-0.2), strength=0.4), dry(6), SETTINGS)
    assert current(faded(milder, later(9), SETTINGS)).pleasure > current(milder).pleasure + 0.1  # what is worse than the body fades


def test_nothing_holds_a_feeling_once_the_need_is_met_or_nobody_can_tell() -> None:
    watered = dry(3, kind=EventKind.WATERED, comfort=0.9)
    for relieved in (felt(thirsty(), feeling(Pad(pleasure=0.3)), watered, SETTINGS), felt(thirsty(), feeling(Pad()), chat(1), SETTINGS)):
        assert (relieved.held, relieved.held_until) == (NEUTRAL, None)
    # Without a word from the body for two rounds it fades like anything else
    assert abs(faded(thirsty(), later(3 + 24), SETTINGS).emotion.pleasure) < 0.05


def test_when_one_of_two_needs_is_met_the_other_still_holds() -> None:
    def cold(hours: float, comfort: float, *, kind: EventKind, soil: float = 0.1) -> Situation:
        dried = dry(hours, comfort=soil, kind=kind)
        others = tuple(one for one in dried.body.needs if one.need != Need.WARMTH)
        warmth = NeedState(need=Need.WARMTH, comfort=comfort, side="too_little" if comfort < 1 else "right")
        return dried.model_copy(update={"body": dried.body.model_copy(update={"needs": (warmth, *others)})})

    both = felt(NEWBORN, feeling(THIRST, strength=0.8), cold(0, 0.2, kind=EventKind.NEED_UNMET), SETTINGS)
    warm = felt(both, feeling(Pad(pleasure=-0.4, arousal=0.1), strength=0.6), cold(1, 1.0, kind=EventKind.NEED_MET), SETTINGS)
    still = [current(faded(warm, later(1 + step / 4), SETTINGS)).pleasure for step in range(13)]
    assert max(still) <= still[0] + 0.03  # it is as dry as before, so nothing gets better by the clock
    # But what is left counts, and not what is over
    little = felt(both, feeling(Pad(pleasure=0.2), strength=0.6), cold(1, 1.0, kind=EventKind.WATERED, soil=0.85), SETTINGS)
    assert -0.2 < little.held.pleasure < 0


def test_a_held_feeling_fades_the_same_in_many_steps_as_in_one() -> None:
    whole = state = felt(thirsty(), feeling(Pad(pleasure=-1, arousal=0.5), strength=1), chat(0.5, body=dry().body), SETTINGS)
    for step in range(1, 60):
        state = faded(state, later(0.5 + step / 4), SETTINGS)
    assert_close(state.emotion, faded(whole, later(0.5 + 59 / 4), SETTINGS).emotion, 1e-6)


def test_talk_in_a_drought_lifts_and_then_the_thirst_comes_back() -> None:
    kind = felt(thirsty(), feeling(Pad(pleasure=0.4), strength=0.5), chat(1, body=dry(1).body), SETTINGS)
    after = [current(faded(kind, later(1 + hours), SETTINGS)).pleasure for hours in (0, 1, 3)]
    assert after == sorted(after, reverse=True)
    assert after[0] > 0.2


@pytest.mark.parametrize("kind", [EventKind.QUIET, EventKind.NIGHT_BEGAN, EventKind.NIGHT_ENDED])
@pytest.mark.parametrize("size", [0.1, 0.2, 0.3, 0.6])
@pytest.mark.parametrize("ease", [0.2, 0.05, -0.1])
def test_quiet_does_not_wear_down_hurt_faster_than_pleasure(kind: EventKind, size: float, ease: float) -> None:
    calm = feeling(Pad(pleasure=ease, arousal=-0.1, dominance=0.1), strength=0.1)
    situation = make_situation("Nothing has happened.", kind=kind, time=NOON)
    hurt, glad = (MoodState(updated=NOON, emotion=Pad(pleasure=sign * size)) for sign in (-1, 1))
    lost_hurt = current(felt(hurt, calm, situation, SETTINGS)).pleasure + size
    lost_joy = size - current(felt(glad, calm, situation, SETTINGS)).pleasure
    assert lost_hurt <= max(0.0, lost_joy) + 1e-9
    if ease == 0.05:
        assert lost_hurt == lost_joy == 0  # a calm hour takes nothing from either


def test_quiet_still_brings_ease_when_nothing_hurts() -> None:
    calm = feeling(Pad(pleasure=0.2, arousal=-0.1, dominance=0.1), strength=0.1)
    after = felt(NEWBORN, calm, make_situation("Nothing has happened.", kind=EventKind.QUIET), SETTINGS)
    assert current(after).pleasure > 0.15


# ---------- the loop of bad mood, sad memories, worse mood ----------


def neutral_round(state: MoodState, situation: Situation, settings: Settings, past: Pad) -> MoodState:
    """A moment in which nothing happens but three full-strength memories surface."""
    judgement = Judgement(unexpected=0, helps=0, relief=1, matters=0, cause="unknown", emotion="neutral", judge="test")
    memory = make_memory(feeling=past)
    recalled = tuple(RecalledMemory(memory=memory, score=1, likeness=1, strength=2, reasons=()) for _ in range(3))
    appraisal = appraise(situation, judgement, recalled, settings=settings, switches=Switches())
    assert appraisal is not None
    return felt(state, appraisal, situation, settings)


@pytest.mark.parametrize("gap_hours", [0, 1 / 60, 1, 12])
def test_the_spiral_dies_out(gap_hours: float) -> None:
    """Every round recalls moments that felt exactly like now, starting from the worst possible mood."""
    state = MoodState(updated=NOON, mood=WORST)
    size = current(state).size
    for turn in range(1, 1001):
        state = neutral_round(state, make_situation(time=later(turn * gap_hours)), SETTINGS, current(state))
        assert state.mood.size <= WORST.size + 1e-9
        if gap_hours == 0:
            assert current(state).size <= size + 1e-9
        size = current(state).size
    assert size < (0.02 if gap_hours != 1 / 60 else 0.6 * WORST.size)
    assert current(faded(state, state.updated + timedelta(days=30), SETTINGS)).size < 0.01


@pytest.mark.parametrize("gap_hours", [0, 1 / 60, 1, 12])
def test_the_worst_memory_forever_gives_at_most_its_quarter(gap_hours: float) -> None:
    state = NEWBORN
    for turn in range(1000):
        state = neutral_round(state, make_situation(time=later(turn * gap_hours)), SETTINGS, WORST)
        assert max(map(abs, current(state).values)) <= SETTINGS.recalled_limit + 1e-9
        assert max(map(abs, state.mood.values)) <= SETTINGS.recalled_limit + 1e-9


@pytest.mark.parametrize("gap_hours", [0, 1, 12])
def test_real_thirst_with_memories_of_itself_never_exceeds_thirst(gap_hours: float) -> None:
    thirst = Pad(pleasure=-0.5, arousal=0.3, dominance=-0.3)
    state = NEWBORN
    for turn in range(500):
        time = later(turn * gap_hours)
        situation = make_situation(time=time, body=make_body(time, water=0.3, gut=thirst, gut_strength=0.5))
        state = neutral_round(state, situation, SETTINGS, current(state))
        assert all(abs(value) <= abs(limit) + 1e-9 for value, limit in zip(current(state).values, thirst.values, strict=True))


# ---------- episodes ----------


def test_an_important_feeling_opens_an_episode_with_a_cause() -> None:
    state = felt(NEWBORN, feeling(importance=0.6), dry(unmet=5 * 24), SETTINGS)  # NOON is a Sunday
    (episode,) = state.episodes
    assert episode.cause == "dry soil since Tuesday"
    assert (episode.need, episode.event_kind) == (Need.WATER, EventKind.NEED_UNMET)
    assert episode.facts == ("Soil moisture is 3%.",)
    assert (episode.started, episode.ended) == (NOON, None)
    assert (episode.before, episode.peak) == (NEUTRAL, current(state))


def test_an_unimportant_feeling_opens_none() -> None:
    assert felt(NEWBORN, feeling(importance=0.59), dry(), SETTINGS).episodes == ()


def test_causes_follow_the_side_and_an_old_start_gets_a_date() -> None:
    assert felt(NEWBORN, feeling(importance=1), dry(side="too_much"), SETTINGS).episodes[0].cause == "wet soil since Sunday"
    assert felt(NEWBORN, feeling(importance=1), dry(unmet=24 * 10), SETTINGS).episodes[0].cause == "dry soil since 22 May"
    assert felt(NEWBORN, feeling(importance=1), chat(), SETTINGS).episodes[0].cause == "words of a person on Sunday"


def test_the_same_need_extends_its_episode() -> None:
    mild = Pad(pleasure=-0.3, arousal=0.2, dominance=-0.1)
    state = felt(NEWBORN, feeling(mild, importance=0.6), dry(), SETTINGS)
    state = felt(state, feeling(importance=0.8), dry(4), SETTINGS)
    worst = current(state)
    state = felt(state, feeling(mild, importance=0.2), dry(12), SETTINGS)
    (episode,) = state.episodes
    assert episode.started == NOON
    assert episode.before == NEUTRAL
    assert episode.peak == worst
    assert episode.end == current(state)
    assert episode.importance == 0.8


def test_cruel_words_during_a_drought_are_their_own_episode() -> None:
    state = felt(NEWBORN, feeling(importance=0.8), dry(), SETTINGS)
    state = felt(state, feeling(importance=0.8), chat(1, dry(1).body), SETTINGS)
    state = felt(state, feeling(importance=0.8), chat(2, dry(2).body), SETTINGS)
    assert [episode.need for episode in state.episodes] == [Need.WATER, None]
    assert len({episode.id for episode in state.episodes}) == 2


def test_the_pain_of_a_drought_is_not_told_as_a_need_met_again_or_a_kind_word() -> None:
    hello = chat(2, make_body(later(2), water=0.0, gut_strength=0.85))
    for start in (NEWBORN, felt(NEWBORN, feeling(importance=0.9), dry(), SETTINGS)):
        state = felt(start, feeling(importance=0.9), met_in_a_drought(1), SETTINGS)
        state = felt(state, feeling(importance=0.9), hello, SETTINGS)
        assert [episode.need for episode in state.episodes] == [Need.WATER]
        assert "soil" in state.episodes[0].cause


def test_a_touch_stays_a_touch_when_the_soil_is_only_a_little_dry() -> None:
    def needs_told(water: float) -> list[Need | None]:
        situation = make_situation("The plant was touched.", kind=EventKind.TOUCHED, body=make_body(calm=0.83, water=water))
        event = situation.event.model_copy(update={"needs": (Need.CALM, Need.WATER)})
        state = felt(NEWBORN, feeling(importance=0.6), situation.model_copy(update={"event": event}), SETTINGS)
        return [episode.need for episode in state.episodes]

    assert needs_told(0.8) == [Need.CALM]
    assert needs_told(0.1) == [Need.WATER]


def test_nightfall_is_never_the_cause_of_a_bad_feeling() -> None:
    for kind in (EventKind.NIGHT_BEGAN, EventKind.NIGHT_ENDED, EventKind.QUIET):
        assert felt(NEWBORN, feeling(importance=0.9), make_situation(kind=kind), SETTINGS).episodes == ()


def test_good_news_lasts_as_good_news_only() -> None:
    joy = felt(NEWBORN, feeling(HAPPY, importance=0.7), met_in_a_drought(water=1.0), SETTINGS)
    assert [episode.cause for episode in joy.episodes] == ["the need for warmth met again on Sunday"]
    assert felt(NEWBORN, feeling(AFRAID, importance=0.7), met_in_a_drought(water=1.0), SETTINGS).episodes == ()


def test_an_episode_tells_of_its_own_need_first() -> None:
    touched = met_in_a_drought()
    facts = (Fact(text="The plant was touched.", sensors=(Sensor.SHOCKS,)),)
    soil = Fact(text="Soil moisture is 0%.", sensors=(Sensor.SOIL_MOISTURE,))
    touched = touched.model_copy(
        update={
            "event": touched.event.model_copy(update={"kind": EventKind.TOUCHED, "facts": facts, "needs": (Need.CALM, Need.WATER)}),
            "body": touched.body.model_copy(update={"facts": (soil,)}) if touched.body else None,
        },
    )
    (episode,) = felt(NEWBORN, feeling(importance=0.9), touched, SETTINGS).episodes
    assert episode.facts == ("Soil moisture is 0%.", "The plant was touched.")
    assert episode.event_kind == EventKind.NEED_UNMET


def test_the_need_is_found_in_the_body_when_the_event_does_not_name_it() -> None:
    situation = make_situation(kind=EventKind.QUIET, body=make_body(water=0.5, light=0.2))
    assert felt(NEWBORN, feeling(importance=0.8), situation, SETTINGS).episodes[0].need == Need.LIGHT


def test_a_met_need_closes_its_episode_with_the_relief_as_its_end() -> None:
    state = felt(NEWBORN, feeling(importance=0.8), dry(), SETTINGS)
    watered = dry(5, kind=EventKind.WATERED, side="right", comfort=1)
    state = felt(state, feeling(HAPPY, strength=0.8, importance=0.7), watered, SETTINGS)
    assert len(state.episodes) == 1
    assert watered.body is not None
    after, closed = close_episodes(state, watered.body, later(5), SETTINGS)
    assert after.episodes == ()
    assert closed[0].ended == later(5)
    assert closed[0].end == current(after)
    assert closed[0].end.pleasure > 0 > closed[0].peak.pleasure


def test_an_unmet_need_keeps_its_episode_open_also_while_it_does_not_apply() -> None:
    state = felt(NEWBORN, feeling(importance=0.8), dry(), SETTINGS)
    late = later(24 * 30)
    unknown = NeedState(need=Need.WATER, comfort=None)
    bodies = [dry(24 * 30).body, BodyState(time=late, needs=(unknown,), facts=())]
    for body in bodies:
        after, closed = close_episodes(state, body, late, SETTINGS)
        assert closed == ()
        assert len(after.episodes) == 1


def test_an_episode_of_a_need_that_cannot_be_known_ends_when_its_feeling_is_gone() -> None:
    state = felt(NEWBORN, feeling(importance=0.8), dry(), SETTINGS)
    unreliable = NeedState(need=Need.WATER, comfort=1, reliable=False)
    for body in (None, BodyState(time=NOON, needs=(unreliable,), facts=())):
        assert close_episodes(state, body, later(1), SETTINGS)[1] == ()
        assert len(close_episodes(state, body, later(24), SETTINGS)[1]) == 1


def test_other_episodes_close_when_their_feeling_is_gone() -> None:
    state = felt(NEWBORN, feeling(importance=0.8), chat(), SETTINGS)
    assert close_episodes(state, make_body(), later(3), SETTINGS)[1] == ()
    after, closed = close_episodes(state, make_body(), later(12), SETTINGS)
    assert after.episodes == ()
    assert closed[0].ended == later(12)
    assert closed[0].end == current(after)


def test_old_words_close_although_a_drought_still_hurts() -> None:
    state = felt(NEWBORN, feeling(importance=0.8), chat(), SETTINGS)
    for hours in (4, 8, 12, 16):
        state = felt(state, feeling(importance=0.8), dry(hours), SETTINGS)
    after, closed = close_episodes(state, dry(16).body, later(16), SETTINGS)
    assert [episode.need for episode in closed] == [None]
    assert [episode.need for episode in after.episodes] == [Need.WATER]


# ---------- reflection ----------


def test_reflection_is_limited_and_leaves_mood_alone() -> None:
    after = reflected(NEWBORN, Reflection(pleasure=1, arousal=-1, dominance=0.1), SETTINGS)
    assert_close(current(after), Pad(pleasure=0.05, arousal=-0.15, dominance=0.1))
    assert after.mood == NEWBORN.mood


def test_words_can_calm_but_not_talk_a_feeling_up_forever() -> None:
    state = felt(NEWBORN, feeling(), chat(), SETTINGS)
    calmed = reflected(state, Reflection(arousal=-0.15, dominance=0.15), SETTINGS)
    assert_close(current(calmed), Pad(pleasure=-0.64, arousal=0.45, dominance=-0.27))
    for _ in range(100):
        state = reflected(state, Reflection(pleasure=0.05, arousal=0.15, dominance=0.15), SETTINGS)
    assert_close(current(state), Pad(pleasure=0.5, arousal=0.6, dominance=0.5))


def test_worked_example_2_of_math_md() -> None:
    state = felt(NEWBORN, feeling(Pad(pleasure=-0.6), strength=0.8), chat(), SETTINGS)
    assert (state.emotion.pleasure, state.mood.pleasure) == pytest.approx((-0.51, -0.09))
    state = faded(state, later(3), SETTINGS)
    assert current(state).pleasure == pytest.approx(-0.3412, abs=1e-4)
    state = felt(state, feeling(Pad(pleasure=0.4), strength=0.25), chat(3), SETTINGS)
    assert current(state).pleasure == pytest.approx(0.0294, abs=1e-4)
    assert state.mood.pleasure == pytest.approx(-0.0306, abs=1e-4)


# ---------- caring about somebody ----------


def test_caring_fades_by_itself_and_is_no_part_of_what_the_body_or_the_day_felt_like() -> None:
    state = cared(NEWBORN, 0.8, "anna", NOON)
    assert (state.concern, state.concern_for("anna"), state.concern_for("ben")) == (0.8, 0.8, 0.0)
    assert lasting(state) == lasting(NEWBORN) == apart_from_concern(state)
    assert current(state).pleasure < -0.25
    whole = faded(state, later(6), SETTINGS)
    assert whole.concern == pytest.approx(0.4)
    halfway = faded(faded(state, later(2), SETTINGS), later(6), SETTINGS)
    assert halfway.concern == pytest.approx(0.4)
    assert faded(state, later(48), SETTINGS).concerns == {}
    assert felt(state, feeling(Pad(pleasure=0.5)), dry(0, kind=EventKind.WATERED, comfort=0.9), SETTINGS).concern == 0.8


def test_each_persons_trouble_is_kept_and_the_worst_of_all_is_felt() -> None:
    state = cared(cared(NEWBORN, 0.8, "anna", NOON), 0.7, "ben", NOON)
    assert (state.concern, state.concern_for("anna"), state.concern_for("ben")) == (0.8, 0.8, 0.7)
    assert current(state) == current(cared(NEWBORN, 0.8, "anna", NOON))
    assert with_concern_for(state, "ben") == current(cared(NEWBORN, 0.7, "ben", NOON))
    assert with_concern_for(state, "cleo") == apart_from_concern(state)
    assert cared(state, -1.0, "cleo", NOON) == state
    well = cared(state, -1.0, "anna", NOON)
    assert (well.concern, well.concern_for("anna")) == (0.7, 0.0)


def test_only_a_few_troubles_are_kept_and_the_worst_of_them() -> None:
    state = NEWBORN
    for place in range(30):
        for step in range(1, 9):
            state = cared(state, step / 10, f"person {place}", later(place + step / 60))
    assert len(state.concerns) <= 8
    assert all(len(told) <= 3 for told in state.concerns.values())
    assert state.concern_for("person 29") == 0.8


def test_what_somebody_told_before_they_gave_their_name_goes_with_the_name() -> None:
    state = cared(cared(NEWBORN, 0.5, "someone", NOON), 0.8, "someone", later(3))
    named = concern_moved(state, "someone", "zoe", later(2))
    assert (named.concern_for("zoe"), named.concern_for("someone")) == (0.8, 0.5)  # that of an earlier talk can be anybody's
    assert concern_moved(NEWBORN, "someone", "zoe", NOON) == NEWBORN


def test_a_life_that_was_saved_before_there_was_caring_still_loads() -> None:
    saved = NEWBORN.model_dump(mode="json")
    for name in ("concerns", "held", "held_until"):
        saved.pop(name)
    assert MoodState.model_validate(saved) == NEWBORN
    state = cared(NEWBORN, 0.8, "anna", NOON)
    assert MoodState.model_validate_json(state.model_dump_json()) == state
