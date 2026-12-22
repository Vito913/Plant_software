"""Memories in the plant's own words, told the way they felt."""

from collections.abc import Sequence
from typing import Final, Literal

from .config import Settings
from .ports import Judge, LanguageModel, ServiceError
from .response import feeling_in_words, read_prompt
from .types import Pad, Story

CLEAR: Final = 0.15  # pleasure closer to 0 than this, felt or heard, has no side that can be contradicted


def tell(
    facts: Sequence[str],
    before: Pad,
    peak: Pad,
    end: Pad,
    *,
    model: LanguageModel,
    judge: Judge,
    settings: Settings,  # noqa: ARG001
) -> Story:
    """Tell what happened from how it felt, and check that the tone fits.

    Args:
        facts: Neutral sentences, the only things that may be told
        before: Feeling before it happened
        peak: The strongest feeling
        end: Feeling at the end
        model: Writes the story
        judge: Hears how pleasant the story sounds
        settings: Not used yet; part of the shared signature

    Returns:
        Story: With a warning when the tone still clashes after one rewrite, or could not be checked

    Raises:
        ServiceError: If the model cannot answer, or answers with nothing
    """
    prompt = "\n".join([
        "What happened:",
        *(f"- {fact}" for fact in facts or ("nothing in particular",)),
        "",
        "How it felt:",
        f"- before: {feeling_in_words(before)}",
        f"- at its strongest: {feeling_in_words(peak)}",
        f"- at the end: {feeling_in_words(end)}",
    ])
    text = _written(model, prompt)
    try:
        clash = clashes(judge.judge_tone(text).pleasure, peak, end)
    except ServiceError:
        return Story(text=text, warning=True)
    if not clash:
        return Story(text=text)

    text = _written(model, f"{prompt}\n\n{read_prompt('story.md', f'sounded {clash}')}\n\n{text}")
    try:
        return Story(text=text, warning=clashes(judge.judge_tone(text).pleasure, peak, end) is not None)
    except ServiceError:
        return Story(text=text, warning=True)


def clashes(tone: float, peak: Pad, end: Pad) -> Literal["too pleasant", "too unpleasant"] | None:
    """Return how a tone contradicts the feeling, or None.

    A clash needs a tone clearly on one side while the feeling was clearly on the other side at its peak or end,
    and at neither of them on the side of the tone. A flat tone or a feeling near neutral never clashes.
    """
    felt = (peak.pleasure, end.pleasure)
    if tone >= CLEAR and min(felt) <= -CLEAR and max(felt) < CLEAR:
        return "too pleasant"
    if tone <= -CLEAR and max(felt) >= CLEAR and min(felt) > -CLEAR:
        return "too unpleasant"
    return None


def _written(model: LanguageModel, prompt: str) -> str:
    text = model.write(read_prompt("story.md", "tell"), prompt).text.strip()
    if not text:
        msg = "the model answered with an empty story"
        raise ServiceError(msg)
    return text
