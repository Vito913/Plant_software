"""What a judge gets to see: facts and needs in words, never a feeling."""

from collections.abc import Sequence
from typing import Final

from src.inner_life.ports import JudgeInput, ServiceError
from src.inner_life.types import Need, NeedState, RecalledMemory, Situation

# How well a need is met, from the lowest comfort that still deserves the words. RulesJudge reads these words back
DEGREES: Final[tuple[tuple[float, str], ...]] = (
    (0.8, "met"),
    (0.4, "partly met"),
    (0.1, "not met"),
    (0.0, "not met at all"),
)
NEED_WORDS: Final[dict[Need, str]] = {
    Need.WATER: "water",
    Need.WARMTH: "warmth",
    Need.AIR_MOISTURE: "air moisture",
    Need.LIGHT: "light",
    Need.REST: "darkness at night",
    Need.CALM: "not being moved",
}
HOURS_IN_WORDS: Final = 48  # longer spans are given in days


def judge_input(situation: Situation, recalled: Sequence[RecalledMemory], recent: Sequence[str] = ()) -> JudgeInput:
    """Collect what a judge may know. Unreliable needs and the feelings and stories of memories stay out.

    Args:
        situation: What the plant faces
        recalled: Memories that surfaced
        recent: Neutral sentences on the last days
    """
    return JudgeInput(
        facts=situation.fact_texts,
        needs=tuple(words for state in (situation.body.needs if situation.body else ()) if (words := _need_in_words(state))),
        message=situation.event.message,
        memories=tuple(" ".join(item.memory.facts) for item in recalled if item.memory.facts),
        recent=tuple(recent),
    )


def reply_of(given: JudgeInput) -> str:
    """Return the plant's reply.

    Raises:
        ServiceError: If there is none
    """
    return text_of(given.reply, "reply")


def text_of(text: str | None, what: str = "text") -> str:
    """Return a text that can be judged.

    Raises:
        ServiceError: If it is missing or blank
    """
    if text is None or not text.strip():
        msg = f"there is no {what} to judge"
        raise ServiceError(msg)
    return text


def _need_in_words(state: NeedState) -> str | None:
    """Describe a need, such as "water: not met for 5 hours, too little, worsening"; None when it is not known."""
    if not state.reliable or state.comfort is None:
        return None
    degree = next(words for lowest, words in DEGREES if state.comfort >= lowest)
    if degree == "met":
        return f"{NEED_WORDS[state.need]}: met, {state.trend}"
    side = "" if state.side == "right" else f", {state.side.replace('_', ' ')}"
    return f"{NEED_WORDS[state.need]}: {degree}{_duration(state.unmet_hours)}{side}, {state.trend}"


def _duration(hours: float) -> str:
    if hours <= 0:
        return ""
    if hours < 1:
        return " for less than an hour"
    count, unit = (round(hours / 24), "day") if hours >= HOURS_IN_WORDS else (round(hours), "hour")
    return f" for {count} {unit}{'' if count == 1 else 's'}"
