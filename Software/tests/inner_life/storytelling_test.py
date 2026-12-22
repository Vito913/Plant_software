"""A memory is told the way it felt, from what happened and nothing else."""

import pytest

from src.inner_life.config import Settings
from src.inner_life.ports import ServiceError
from src.inner_life.storytelling import clashes, tell
from src.inner_life.types import NEUTRAL, Pad, Story, Tone

from .fakes import AFRAID, HAPPY, FakeJudge, FakeModel

SETTINGS = Settings()
FACTS = ("Soil moisture is 3%.", "Nobody gave water for two days.")


class TonesJudge(FakeJudge):
    """Answers a list of tones, one per call; None means unreachable."""

    def __init__(self, *tones: float | None) -> None:
        super().__init__()
        self.tones = list(tones)

    def judge_tone(self, text: str) -> Tone:
        tone = self.tones.pop(0)
        self.broken = tone is None
        self.tone = tone or 0.0
        return super().judge_tone(text)


def told(model: FakeModel, judge: FakeJudge, *, peak: Pad = AFRAID, end: Pad = AFRAID) -> Story:
    return tell(FACTS, NEUTRAL, peak, end, model=model, judge=judge, settings=SETTINGS)


def test_the_prompt_holds_the_facts_and_the_whole_course_of_the_feeling() -> None:
    model = FakeModel("It was dry.")
    assert told(model, FakeJudge(tone=-0.6), end=HAPPY) == Story(text="It was dry.")
    system, prompt = model.prompts[0]
    assert all(fact in prompt for fact in FACTS)
    assert prompt.index("calm, nothing in particular") < prompt.index("strongly frightened") < prompt.index("strongly happy")
    assert "0." not in prompt
    for rule in ("first person", "past tense", "silver lining", "One to four sentences"):
        assert rule in system


def test_a_clash_is_rewritten_once_with_a_hint() -> None:
    model = FakeModel(lambda _, prompt: "It was bad." if "more pleasant than it was" in prompt else "It was lovely.")
    assert told(model, TonesJudge(0.7, -0.5)) == Story(text="It was bad.")
    assert len(model.prompts) == 2
    assert "It was lovely." in model.prompts[1][1]


def test_a_second_clash_is_kept_with_a_warning() -> None:
    model = FakeModel("It was lovely.")
    assert told(model, FakeJudge(tone=0.7)) == Story(text="It was lovely.", warning=True)
    assert len(model.prompts) == 2


def test_a_gloomy_story_of_a_good_day_clashes_too() -> None:
    model = FakeModel("It was bad.")
    assert told(model, FakeJudge(tone=-0.7), peak=HAPPY, end=HAPPY).warning
    assert "less pleasant than it was" in model.prompts[1][1]


@pytest.mark.parametrize(
    ("tone", "peak", "end", "expected"),
    [
        (0.4, -0.6, -0.4, True),
        (-0.4, 0.5, 0.4, True),
        (0.9, 0.05, 0.0, False),  # hardly any feeling: nothing to contradict
        (-0.9, 0.0, -0.05, False),
        (0.05, -0.6, -0.4, False),  # a flat tone is no contradiction
        (0.6, -0.6, 0.5, False),  # it ended well, so both tones fit
        (-0.6, -0.6, 0.5, False),
        (0.6, -0.6, 0.0, True),  # it only stopped hurting
    ],
)
def test_what_counts_as_a_clash(tone: float, peak: float, end: float, expected: bool) -> None:
    assert bool(clashes(tone, Pad(pleasure=peak), Pad(pleasure=end))) is expected


@pytest.mark.parametrize("tones", [(None,), (0.7, None)])
def test_without_a_judge_the_story_is_kept_with_a_warning(tones: tuple[float | None, ...]) -> None:
    assert told(FakeModel("It was dry."), TonesJudge(*tones)) == Story(text="It was dry.", warning=True)


def test_no_model_means_no_story() -> None:
    model = FakeModel()
    model.broken = True
    with pytest.raises(ServiceError):
        told(model, FakeJudge())
    with pytest.raises(ServiceError):
        told(FakeModel("  "), FakeJudge())
