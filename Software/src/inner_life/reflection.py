"""The plant hears itself: its own words nudge its feeling, within limits."""

from .config import Settings
from .ports import Judge, JudgeInput
from .types import NeedState, Reflection, Reply, Situation


def reflect(situation: Situation, reply: Reply, *, judge: Judge, settings: Settings) -> Reflection:
    """Turn what a reply shows into a small shift of the feeling.

    Accepting calms and steadies, worry does the opposite, hope lifts, and blame heats up. The limit on pleasure is
    small on purpose: the plant can calm itself, but cannot talk itself out of being thirsty.

    Raises:
        ServiceError: If the judge cannot answer
    """
    if not reply.text or not reply.text.strip():
        return Reflection()
    shown = judge.judge_reply(_judge_input(situation, reply.text))
    pleasure = (shown.hope + shown.acceptance - shown.worry - shown.blame) / 2
    arousal = shown.worry + shown.blame / 2 - shown.acceptance
    dominance = (shown.acceptance + shown.hope + shown.blame) / 2 - shown.worry
    return Reflection(
        pleasure=_limited(pleasure, settings.reflection_limit_pleasure),
        arousal=_limited(arousal, settings.reflection_limit_other),
        dominance=_limited(dominance, settings.reflection_limit_other),
        judgement=shown,
    )


def _limited(shift: float, limit: float) -> float:
    return max(-1.0, min(1.0, shift)) * limit


def _judge_input(situation: Situation, reply: str) -> JudgeInput:
    needs = situation.body.needs if situation.body else ()
    return JudgeInput(
        facts=situation.fact_texts,
        needs=tuple(_need_in_words(need) for need in needs if need.reliable and need.comfort is not None),
        message=situation.event.message,
        reply=reply,
    )


def _need_in_words(need: NeedState) -> str:
    name = need.need.replace("_", " ")
    if not need.unmet_hours and (need.comfort or 0) >= 0.5:
        return f"{name}: met, {need.trend}"
    hours = round(need.unmet_hours)
    duration = f" for about {hours} hour{'s' if hours > 1 else ''}" if hours else ""
    side = "" if need.side == "right" else f", {need.side.replace('_', ' ')}"
    return f"{name}: not met{duration}{side}, {need.trend}"
