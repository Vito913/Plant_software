"""Character: what months do to the plant, and why one event cannot. Whole simulated months are in tests/lab."""

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta

import pytest

from src.inner_life.body import look
from src.inner_life.character import after_night, changes, is_asked, is_well, rest_in_words, settled, traits_of, trusting
from src.inner_life.config import Comfort, Settings, Switches
from src.inner_life.types import (
    NEUTRAL,
    BodyState,
    Character,
    Event,
    EventKind,
    Exchange,
    Influence,
    Judgement,
    LifeState,
    Moment,
    MoodState,
    Need,
    Pad,
    Situation,
)
from src.lab.simulator import Scenario, Simulator

from .fakes import NOON, FakeModel, FakeStore, make_body, make_reading
from .moment_test import SCENARIOS, live, make_life

SETTINGS = Settings()
COMFORT = Comfort.from_plant_config()
EVENING = NOON + timedelta(hours=9)
NEGLECTED = Character(
    influences=(
        Influence(part="pleasure", reason="days in which water was not right", shift=-0.1, nights=80, first=NOON, last=NOON),
        Influence(part="trust", need=Need.WATER, reason="days that ended while water was not right", shift=-0.3, first=NOON, last=NOON),
        Influence(part="sensitivity", need=Need.WATER, reason="long days", shift=0.2, first=NOON, last=NOON),
    ),
)


def moment(time: datetime, feeling: Pad = NEUTRAL, *, unmet_hours: float = 0.0, **comfort: float) -> Moment:
    """A moment that leaves a feeling behind as a mood, with a body that is well except for the needs given."""
    body = make_body(time, **comfort)
    needs = tuple(need.model_copy(update={"unmet_hours": unmet_hours if need.comfort < 0.9 else 0.0}) for need in body.needs)
    mood = MoodState(updated=time, mood=feeling)
    return Moment(
        id=time.isoformat(),
        time=time,
        situation=Situation(time=time, event=Event(kind=EventKind.QUIET, time=time), body=body.model_copy(update={"needs": needs})),
        appraisal={"feeling": feeling, "strength": 0.5, "importance": 0.5, "emotion": "neutral"},
        mood_before=mood,
        mood_after=mood,
        feeling=feeling,
    )


def day(start: datetime, feeling: Pad = NEUTRAL, hours: Iterable[int] = range(0, 24, 3), **comfort: float) -> list[Moment]:
    return [moment(start + timedelta(hours=hour), feeling, unmet_hours=hour, **comfort) for hour in hours]


def months(days: Sequence[dict], character: Character | None = None) -> Character:
    character = character or Character()
    for number, given in enumerate(days):
        begin = EVENING + timedelta(days=number)
        character, _ = after_night(character, day(begin, **given), begin + timedelta(days=1), SETTINGS)
    return character


def trust(character: Character, need: Need = Need.WATER) -> float:
    return traits_of(character, SETTINGS).trust.get(need, 0.5)


def sensitivity(character: Character, need: Need = Need.WATER) -> float:
    return traits_of(character, SETTINGS).sensitivity.get(need, 1.0)


GOOD = {"feeling": Pad(pleasure=0.2)}
DRY = {"feeling": Pad(pleasure=-0.6, dominance=-0.5), "water": 0.2}
HELPED = [moment(EVENING + timedelta(hours=1), water=0.2, unmet_hours=1), moment(EVENING + timedelta(hours=20))]


# ---------- pace, limits and the way back ----------


def test_it_is_born_as_the_settings_say_and_nothing_acts() -> None:
    traits = traits_of(Character(), SETTINGS)
    assert (traits.rest, traits.trust, traits.sensitivity) == (NEUTRAL, {}, {})
    assert settled(SETTINGS, Character()) is SETTINGS
    assert changes(Character(), SETTINGS) == ()


def test_it_is_noticeable_after_three_weeks_and_clear_after_three_months() -> None:
    three_weeks, three_months = months([DRY] * 21), months([DRY] * 90)
    for character, least in ((three_weeks, 0.1), (three_months, 0.35)):
        traits = traits_of(character, SETTINGS)
        assert -traits.rest.pleasure / 0.15 >= least
        assert (0.5 - traits.trust[Need.WATER]) / 0.5 >= least
        assert (traits.sensitivity[Need.WATER] - 1) / 0.3 >= least
    assert "clearly" in changes(three_months, SETTINGS)[-1] or "much" in changes(three_months, SETTINGS)[-1]


def test_no_life_can_pass_the_limits() -> None:
    worst = {"feeling": Pad(pleasure=-1, arousal=1, dominance=-1), **dict.fromkeys(("water", "warmth", "light"), 0.0)}
    traits = traits_of(months([worst] * 1500), SETTINGS)
    assert traits.rest.values == pytest.approx((-0.15, 0.15, -0.15), abs=1e-3)
    assert 0 <= traits.trust[Need.WATER] < 0.01
    assert 1.29 < traits.sensitivity[Need.WATER] <= 1.3


def test_a_night_is_one_small_step_however_terrible_the_day() -> None:
    character = months([GOOD] * 30)
    terrible = {"feeling": Pad(pleasure=-1, arousal=1, dominance=-1), **{need.value: 0.0 for need in Need}}
    begin = EVENING + timedelta(days=30)
    _, steps = after_night(character, day(begin, **terrible), begin + timedelta(days=1), SETTINGS)
    width = {"trust": 1.0, "sensitivity": 0.6}
    assert len(steps) >= 9
    assert all(abs(step.new - step.old) <= 0.015 * width.get(step.part, 0.3) + 1e-12 for step in steps)


def test_equal_days_the_other_way_undo_it_and_untaught_parts_go_back_slowly() -> None:
    hurt = months([DRY] * 60)
    assert traits_of(months([GOOD] * 60, hurt), SETTINGS).rest.pleasure > 0
    # Water is always met now, so nothing teaches about it: half of the way back in 180 days, but for the first day's relief
    assert 1 - sensitivity(hurt) == pytest.approx(2 * (1 - sensitivity(months([GOOD] * 180, hurt))), rel=0.01)


def test_each_missed_night_is_a_step_without_evidence() -> None:
    nothing_known, steps = after_night(NEGLECTED, [], NOON, SETTINGS, nights=180)
    assert trust(nothing_known) == pytest.approx(0.35, abs=0.001)
    assert steps[0].nights == 179
    assert "Nothing is known" in steps[0].reason
    one_by_one = NEGLECTED
    for _ in range(180):
        one_by_one, _ = after_night(one_by_one, [], NOON, SETTINGS)
    assert trust(one_by_one) == pytest.approx(trust(nothing_known))


# ---------- what teaches what ----------


def test_the_resting_mood_counts_from_itself_so_a_low_one_is_no_bad_day() -> None:
    low = months([DRY] * 90)
    rest = traits_of(low, SETTINGS).rest
    quiet, _ = after_night(low, day(EVENING, rest), EVENING + timedelta(days=1), SETTINGS)
    assert abs(traits_of(quiet, SETTINGS).rest.pleasure) < abs(rest.pleasure)


def test_what_is_left_of_a_terrible_day_does_not_count_as_a_second_one() -> None:
    left = MoodState(updated=EVENING, mood=Pad(pleasure=-0.5))
    first = moment(EVENING).model_copy(update={"mood_after": left})
    better = moment(EVENING + timedelta(hours=2)).model_copy(
        update={"mood_after": MoodState(updated=EVENING + timedelta(hours=2), mood=Pad(pleasure=-0.4))},
    )
    character, _ = after_night(Character(), [first, better], EVENING + timedelta(days=1), SETTINGS)
    assert traits_of(character, SETTINGS).rest.pleasure > 0  # it felt bad all day, and the day itself made it better


@pytest.mark.parametrize("days", [1, 2, 3, 4, 5])
def test_hardship_that_was_followed_by_help_raises_trust(days: int) -> None:
    during = months([DRY] * days)
    begin = EVENING + timedelta(days=days)
    dry = moment(begin + timedelta(hours=9), water=0.2, unmet_hours=24 * days + 9)
    after, steps = after_night(during, [dry, moment(begin + timedelta(hours=12))], begin + timedelta(days=1), SETTINGS)
    assert trust(during) < 0.5 < trust(after)
    assert any(step.part == "trust" and step.reason == "relief that came after water was not right" for step in steps)


def test_help_that_came_soon_raises_trust_more() -> None:
    soon, _ = after_night(Character(), HELPED, EVENING + timedelta(days=1), SETTINGS)
    late, _ = after_night(Character(unmet_days={Need.WATER: 8}), HELPED, EVENING + timedelta(days=1), SETTINGS)
    assert 0.5 < trust(late) < trust(soon)


def test_short_harmless_trouble_makes_it_less_sensitive_and_long_trouble_more() -> None:
    harmless = [moment(EVENING + timedelta(hours=1), water=0.8, unmet_hours=0.5), moment(EVENING + timedelta(hours=2))]
    calm, _ = after_night(Character(), harmless, EVENING + timedelta(days=1), SETTINGS)
    assert sensitivity(calm) < 1 < sensitivity(months([DRY]))


def test_a_need_that_nobody_measured_teaches_nothing() -> None:
    blind = [one.model_copy(update={"situation": one.situation.model_copy(update={"body": None})}) for one in day(EVENING, **DRY)]
    assert after_night(Character(), blind, EVENING + timedelta(days=1), SETTINGS) == (Character(), ())


# ---------- what it acts on ----------


def test_facts_and_comfort_never_change_with_character() -> None:
    store = FakeStore([make_reading(NOON, soil_moisture=4)])
    born = look(NOON, store, None, comfort=COMFORT, settings=SETTINGS)
    sensitive = look(NOON, store, None, comfort=COMFORT, settings=SETTINGS, sensitivity={Need.WATER: 1.3})
    assert born.needs == sensitive.needs
    assert born.facts == sensitive.facts
    assert sensitive.gut.pleasure < born.gut.pleasure
    assert sensitive.gut_strength < 1


@pytest.mark.parametrize(("shift", "relief"), [(0.5, 0.6), (-0.5, 0.2), (0.0, 0.4)])
def test_trust_moves_the_expected_relief_by_at_most_a_fifth(shift: float, relief: float) -> None:
    judged = Judgement(unexpected=0, helps=-1, relief=0.4, matters=1, cause="nature", emotion="sad", judge="x")
    character = Character(influences=(Influence(part="trust", need=Need.WATER, reason="x", shift=shift, first=NOON, last=NOON),))
    traits = traits_of(character, SETTINGS)
    counted_on = trusting(judged, make_body(water=0.2), traits, SETTINGS)
    assert counted_on.relief == pytest.approx(relief)
    assert counted_on.model_copy(update={"relief": 0.4}) == judged
    assert trusting(judged, make_body(), traits, SETTINGS) == judged  # nothing is wrong, so there is nothing to hope for
    assert trusting(judged, make_body(warmth=0.2), traits, SETTINGS) == judged  # each need has its own trust


def test_well_means_that_every_known_need_is_met() -> None:
    assert is_well(make_body())
    assert not is_well(make_body(calm=0.5))
    assert not is_well(None)
    assert not is_well(BodyState(time=NOON, needs=(), facts=()))


# ---------- in a life ----------


def start(store: FakeStore, rest: float, time: datetime) -> None:
    earlier = Influence(part="pleasure", reason="earlier", shift=rest or 1e-9, first=time, last=time)
    store.state = LifeState.newborn(time, Pad(pleasure=rest)).model_copy(update={"character": Character(influences=(earlier,))})


@pytest.mark.parametrize("name", ["good_week", "bad_week"])
def test_there_is_no_loop_between_the_resting_mood_and_the_day(name: str) -> None:
    """Every start ends at nearly the same resting mood. Steps are 30 times as large as real ones: a loop would show sooner."""
    ends = []
    for rest in (-0.15, 0.0, 0.15):
        scenario, store = Scenario.load(SCENARIOS / f"{name}.yaml"), FakeStore()
        start(store, rest, scenario.starts_at)
        life = make_life(store, settings=Settings(resting_share=0.3, character_share=0.3))
        for step in Simulator(scenario, 1).run():
            live(life, step)
        ends.append(life.traits.rest)
    assert max(one.distance(other) for one in ends for other in ends) < 0.15 * 0.25  # they began 0.3 apart
    if name == "good_week":
        assert min(one.pleasure for one in ends) > 0


def test_off_is_as_born_whatever_was_saved_before() -> None:
    store = FakeStore([make_reading(NOON, soil_moisture=4)])
    store.state = LifeState.newborn(NOON - timedelta(days=1)).model_copy(update={"character": NEGLECTED})
    life = make_life(store, switches=Switches(judge="rules", character=False))
    said = life.hear("Have you changed?", EVENING + timedelta(hours=1))
    assert life.traits == traits_of(Character(), SETTINGS)
    assert said.traits is None
    assert not said.character_steps
    assert life.state.character == NEGLECTED  # kept, for when it is switched on again


def test_the_first_moment_of_a_night_saves_each_step_with_its_reason_once() -> None:
    life = make_life()
    for hour in range(16):
        time = NOON + timedelta(hours=hour)
        life.sense(make_reading(time, soil_moisture=3, light_lux=1000 if hour < 8 else 0))
        life.tick(time)
    nights = [one for one in life.store.saved if one.character_steps]
    assert len(nights) == 1
    water = next(step for step in nights[0].character_steps if step.part == "sensitivity" and step.need == Need.WATER)
    assert (water.old, water.reason) == (1.0, "days in which water was not right for long")
    assert water.new == life.traits.sensitivity[Need.WATER]
    assert nights[0].traits is None  # it counts from the next moment on


# ---------- telling it ----------


@pytest.mark.parametrize(
    "message",
    [
        "Have you changed?",
        "How have you changed since we met?",
        "What are you like?",
        "Do you still trust me?",
        "Ben je veranderd?",
        "Vertrouw je mij?",
    ],
)
def test_it_is_told_when_somebody_asks(message: str) -> None:
    prompts = []
    model = FakeModel(lambda system, prompt: prompts.append((system, prompt)) or "I am.")
    store = FakeStore([make_reading(NOON)])
    store.state = LifeState.newborn(NOON).model_copy(update={"character": NEGLECTED})
    life = make_life(store, model=model)
    life.hear("Good morning", NOON)
    life.hear(message, NOON + timedelta(minutes=1))
    life.hear("why?", NOON + timedelta(minutes=2))
    life.hear("The soil has changed and so has the light", NOON + timedelta(minutes=3))
    change = "Trust that trouble with water passes is clearly smaller than at the start, through days that ended"
    told = [change in prompt for _, prompt in prompts]
    assert told == [False, True, True, False]
    assert ["The person asks what you are like" in system for system, _ in prompts] == told


def test_it_never_tells_of_more_days_than_there_were() -> None:
    def told(nights: int, days: int) -> str:
        one = Influence(part="pleasure", reason="hard days", shift=-0.1, nights=nights, first=NOON - timedelta(days=days - 1), last=NOON)
        return changes(Character(influences=(one,)), SETTINGS)[0]

    assert "through hard days (16 of 17 days)." in told(16, 17)  # "16 days in 2 weeks" cannot be
    assert "(70 days in a row)" in told(70, 70)
    assert "(one day)" in told(1, 1)


def test_a_newborn_that_is_asked_says_that_nothing_has_changed_yet() -> None:
    model = FakeModel()
    make_life(FakeStore([make_reading(NOON)]), model=model).hear("Have you changed?", NOON)
    assert "Nothing has clearly changed yet" in model.prompts[-1][1]


def test_a_shifted_resting_mood_is_named_as_a_reason() -> None:
    store = FakeStore([make_reading(NOON)])
    store.state = LifeState.newborn(NOON, Pad(pleasure=-0.1)).model_copy(update={"character": NEGLECTED})
    said = make_life(store).hear("Hello", NOON)
    assert any(reason.startswith("The resting mood is clearly less pleasant than at the start") for reason in said.reasons)
    assert rest_in_words(Character(), SETTINGS) is None


def test_only_a_question_about_the_plant_counts() -> None:
    def asked(message: str, *before: str) -> bool:
        talk = [Exchange(time=NOON, speaker="person", text=text) for text in before]
        situation = Situation(time=NOON, event=Event(kind=EventKind.CHAT, time=NOON, message=message))
        return is_asked(situation, talk)

    assert not asked("Has the weather changed?")
    assert not asked("How are you today?")
    assert asked("hoezo?", "Ben je veranderd?")
    assert not asked("why?", "How are you?")
    assert not asked("good night", "Have you changed?")
