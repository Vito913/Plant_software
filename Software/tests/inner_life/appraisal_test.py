"""A feeling is half body, half reasoning, coloured a little by how similar moments felt."""

import pytest

from src.inner_life.appraisal import appraise, reasoned
from src.inner_life.config import Settings, Switches
from src.inner_life.emotions import closest_emotion
from src.inner_life.ports import JudgeInput
from src.inner_life.types import NEUTRAL, Appraisal, Judgement, Need, NeedState, Pad, RecalledMemory, Situation

from .fakes import AFRAID, HAPPY, FakeJudge, make_body, make_memory, make_situation

SETTINGS = Settings()
ALL_ON = Switches()
NO_MEMORY = Switches(memory=False, recall=False)
THIRST = Pad(pleasure=-0.8, arousal=0.4, dominance=-0.3)
THIRSTY = make_situation(body=make_body(water=0.1, gut=THIRST, gut_strength=0.8))
WELL = make_situation("The soil is moist.", body=make_body(gut=Pad(pleasure=0.2, arousal=-0.1, dominance=0.1), gut_strength=0.1))


def judged(**answers: object) -> Judgement:
    return Judgement.model_validate({
        "unexpected": 0,
        "helps": 0,
        "relief": 1,
        "matters": 0,
        "cause": "unknown",
        "emotion": "neutral",
        "judge": "test",
        **answers,
    })


def surfaced(score: float = 1.0, strength: float = 1.0, **memory: object) -> RecalledMemory:
    return RecalledMemory(memory=make_memory(**memory), score=score, likeness=1, strength=strength, reasons=("same need",))


def feel(
    situation: Situation = THIRSTY,
    judgement: Judgement | None = None,
    recalled: tuple[RecalledMemory, ...] = (),
    *,
    switches: Switches = ALL_ON,
) -> Appraisal:
    appraisal = appraise(situation, judgement, recalled, settings=SETTINGS, switches=switches)
    assert appraisal is not None
    return appraisal


# ---------- reasoned ----------


def test_relief_in_sight_turns_fear_into_anger() -> None:
    hopeless = reasoned(judged(helps=-1, matters=1, relief=0, unexpected=0.8, cause="person"))
    hopeful = reasoned(judged(helps=-1, matters=1, relief=1, unexpected=0.8, cause="person"))
    assert closest_emotion(hopeless) == "frightened"
    assert closest_emotion(hopeful) == "angry"
    assert hopeful.pleasure == hopeless.pleasure
    assert hopeful.dominance > 0 > hopeless.dominance


def test_an_insult_that_it_can_stand_up_to_angers_and_does_not_frighten() -> None:
    insult = {"helps": -0.6, "matters": 0.6, "relief": 0.4, "unexpected": 0.3, "cause": "person"}
    before, blamed, accident = (reasoned(judged(**insult, blame=blame)) for blame in (None, 1.0, 0.0))
    assert closest_emotion(blamed) == "angry"
    assert blamed.dominance > 0 > before.dominance
    assert blamed.pleasure == before.pleasure == accident.pleasure  # it hurts no more for that
    assert closest_emotion(accident) != "angry"
    assert accident.arousal <= before.arousal


@pytest.mark.parametrize("blame", [None, 0.0])
@pytest.mark.parametrize("relief", [0.0, 0.4, 0.7, 1.0])
@pytest.mark.parametrize("unexpected", [0.0, 0.5, 1.0])
def test_a_storm_angers_it_at_nobody(blame: float | None, relief: float, unexpected: float) -> None:
    for cause in ("nature", "unknown"):
        storm = reasoned(judged(helps=-0.9, matters=1, relief=relief, unexpected=unexpected, cause=cause, blame=blame))
        assert closest_emotion(storm) not in {"angry", "violent"}
        assert storm.dominance < 0


def test_expected_harm_without_relief_is_sad() -> None:
    assert closest_emotion(reasoned(judged(helps=-1, matters=1, relief=0))) == "sad"


def test_help_is_pleasant_and_nothing_is_neutral() -> None:
    assert reasoned(judged(helps=1, matters=0.8)).pleasure > 0.5
    assert reasoned(judged()) == NEUTRAL
    assert reasoned(judged(relief=0)) == NEUTRAL


def test_what_matters_more_is_felt_more() -> None:
    assert reasoned(judged(helps=-0.5, matters=0.9)).size > reasoned(judged(helps=-0.5, matters=0.1)).size


@pytest.mark.parametrize("unexpected", [0, 1])
@pytest.mark.parametrize("helps", [-1, 1])
@pytest.mark.parametrize("relief", [0, 1])
@pytest.mark.parametrize("matters", [0, 1])
def test_the_table_never_needs_clipping(unexpected: float, helps: float, relief: float, matters: float) -> None:
    feeling = reasoned(judged(unexpected=unexpected, helps=helps, relief=relief, matters=matters))
    assert max(map(abs, feeling.values)) < 1


def test_the_classifiers_exact_feeling_is_used() -> None:
    judgement = judged(helps=1, matters=1, raw={"pad": AFRAID.model_dump()})
    assert reasoned(judgement) == AFRAID


# ---------- body and reasoning ----------


def test_equally_strong_halves_count_half() -> None:
    judgement = judged(helps=-0.8, matters=1, relief=0.5)  # strength 0.8, like the body
    appraisal = feel(judgement=judgement)
    assert appraisal.gut == THIRST
    assert appraisal.reasoned == reasoned(judgement)
    assert appraisal.feeling.values == pytest.approx(THIRST.towards(reasoned(judgement), 0.5).values)
    assert appraisal.strength == pytest.approx(0.8)


def test_comfort_does_not_silence_cruel_words() -> None:
    cruel = judged(helps=-1, matters=0.9, relief=0.2)
    appraisal = feel(WELL, cruel)
    assert appraisal.feeling.pleasure < 0.8 * reasoned(cruel).pleasure
    assert appraisal.strength > 0.8
    assert appraisal.importance == pytest.approx(0.9)


def test_a_neutral_judgement_does_not_halve_thirst() -> None:
    appraisal = feel(THIRSTY, judged())
    assert appraisal.feeling == THIRST
    assert appraisal.strength == appraisal.importance == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("switches", "judgement"),
    [(ALL_ON, None), (Switches(reasoning=False, opinions=False), judged(helps=-1, matters=1))],
)
def test_without_reasoning_the_body_counts_fully(switches: Switches, judgement: Judgement | None) -> None:
    appraisal = feel(judgement=judgement, switches=switches)
    assert appraisal.feeling == THIRST
    assert appraisal.reasoned is None


def test_without_body_feeling_the_reasoning_counts_fully() -> None:
    judgement = judged(helps=-0.5, matters=0.3)
    appraisal = feel(judgement=judgement, switches=Switches(body=False))
    assert appraisal.feeling == reasoned(judgement)
    assert appraisal.gut is None
    assert appraisal.importance == pytest.approx(0.3)


def test_nothing_to_feel_with_gives_none() -> None:
    assert appraise(THIRSTY, None, (surfaced(),), settings=SETTINGS, switches=Switches(body=False)) is None
    no_body = THIRSTY.model_copy(update={"body": None})
    assert appraise(no_body, None, (), settings=SETTINGS, switches=ALL_ON) is None


def test_unknown_needs_are_a_missing_body_not_a_calm_one() -> None:
    needs = tuple(NeedState(need=need, comfort=None, reliable=False) for need in Need)
    unknown = make_situation(body=make_body().model_copy(update={"needs": needs}))
    assert appraise(unknown, None, (), settings=SETTINGS, switches=ALL_ON) is None


# ---------- memories ----------


def test_memories_move_the_feeling_at_most_the_limit() -> None:
    plain = feel()
    many = feel(recalled=tuple(surfaced(id_=str(n), strength=2, feeling=HAPPY) for n in range(3)))
    assert many.recalled_share == SETTINGS.recalled_limit
    assert many.feeling.values == pytest.approx(plain.feeling.towards(HAPPY, 0.25).values)
    assert many.importance == plain.importance


def test_weak_memories_move_it_less_and_the_best_one_leads() -> None:
    weak = feel(recalled=(surfaced(score=0.5, strength=0.4),))
    assert weak.recalled_share == pytest.approx(0.25 * 0.2)
    both = feel(recalled=(surfaced(score=0.9, feeling=HAPPY), surfaced(score=0.3, feeling=AFRAID)))
    assert both.recalled is not None
    assert both.recalled.values == pytest.approx(HAPPY.towards(AFRAID, 0.25).values)


def test_a_memory_counts_with_its_peak_and_its_end() -> None:
    ended_well = feel(recalled=(surfaced(feeling=AFRAID, end=HAPPY, before=Pad(pleasure=1)),))
    assert ended_well.recalled is not None
    assert ended_well.recalled.values == pytest.approx(AFRAID.towards(HAPPY, 0.5).values)


@pytest.mark.parametrize("judgement", [None, judged(helps=-0.7, matters=0.6, relief=0.3)])
def test_memory_off_changes_nothing_else(judgement: Judgement | None) -> None:
    nothing_surfaced = feel(judgement=judgement)
    assert feel(judgement=judgement, switches=NO_MEMORY) == nothing_surfaced
    assert feel(judgement=judgement, recalled=(surfaced(),), switches=NO_MEMORY) == nothing_surfaced
    assert nothing_surfaced.recalled is None
    assert nothing_surfaced.recalled_share == 0
    with_memory = feel(judgement=judgement, recalled=(surfaced(),))
    assert (with_memory.gut, with_memory.reasoned) == (nothing_surfaced.gut, nothing_surfaced.reasoned)


def test_a_memory_can_stir_a_quiet_moment_but_not_make_it_important() -> None:
    quiet = make_situation("Nothing changed.", body=make_body())
    appraisal = feel(quiet, judged(), (surfaced(),))
    assert appraisal.strength == pytest.approx(0.25 * AFRAID.size)
    assert appraisal.importance == 0


def test_the_emotion_is_the_name_of_the_feeling() -> None:
    appraisal = feel(judgement=judged(emotion="happy"))
    assert appraisal.emotion == closest_emotion(appraisal.feeling)


def test_the_shared_fake_judge_fits() -> None:
    judgement = FakeJudge(helps=-0.5, matters=0.5).judge_situation(JudgeInput(facts=("Soil moisture is 3%.",)))
    assert feel(judgement=judgement).reasoned == reasoned(judgement)


def test_worked_example_1_of_math_md() -> None:
    judgement = judged(unexpected=0.5, helps=-0.8, relief=0.25, matters=0.8)
    assert reasoned(judgement).values == pytest.approx((-0.4576, 0.2464, -0.308), abs=1e-6)
    appraisal = feel(judgement=judgement, recalled=(surfaced(score=0.6),))
    assert appraisal.feeling.values == pytest.approx((-0.6398, 0.3689, -0.3212), abs=1e-4)
    assert appraisal.strength == pytest.approx(0.8)


def test_a_softened_memory_moves_it_less_and_recalls_the_same() -> None:
    whole, soft = feel(recalled=(surfaced(),)), feel(recalled=(surfaced(pull=0.4),))
    assert soft.recalled == whole.recalled
    assert soft.recalled_share == pytest.approx(0.4 * whole.recalled_share)
