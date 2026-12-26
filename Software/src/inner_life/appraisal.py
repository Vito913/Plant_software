"""One feeling from body and reasoning, coloured by how similar moments felt. Formulas and reasons: MATH.md."""

from collections.abc import Sequence
from typing import Final

from .config import Settings, Switches
from .emotions import closest_emotion
from .types import NEUTRAL, Appraisal, BodyState, Judgement, Pad, RecalledMemory, Situation

# From the four scores to a feeling. No combination of scores leaves -1 to 1
WEIGHT_FLOOR: Final = 0.4  # share of the size left when a thing hardly matters; the rest grows with `matters`
PLEASURE_HARM: Final = 0.65  # full harm, about the displeasure of "frightened"
PLEASURE_HELP: Final = 0.8  # full help, about the pleasure of "excited"
AROUSAL_UNEXPECTED: Final = 0.7
AROUSAL_HARM: Final = -0.2  # expected harm that nobody will relieve is quiet: sadness
AROUSAL_RELIEF: Final = 0.45  # harm that something can be done about is restless: worry, anger
AROUSAL_HELP: Final = 0.15
DOMINANCE_HARM: Final = -0.7  # harm without relief
DOMINANCE_RELIEF: Final = 1.05  # what certain relief adds to it
DOMINANCE_HELP: Final = 0.3
# Harm that somebody is to blame for, and that it can answer, is anger: these bring it near the place of "angry"
AROUSAL_BLAME: Final = 0.5
DOMINANCE_BLAME: Final = 0.6
DOMINANCE_BLAMELESS: Final = -0.2  # harm that is nobody's fault gives at least this much powerlessness: worry, not anger
STRENGTH_UNEXPECTED: Final = 0.5  # surprise alone is at most half as strong as harm

END_SHARE: Final = 0.5  # a past moment counts half as it was at its peak, half as it ended


def _weight(judgement: Judgement) -> float:
    return WEIGHT_FLOOR + (1 - WEIGHT_FLOOR) * judgement.matters


def _exact_feeling(judgement: Judgement) -> Pad | None:
    """Return the feeling that the wording judge's classifier found, if this is such a judgement."""
    given = judgement.raw.get("pad")
    return None if given is None else Pad.model_validate(given)


def reasoned(judgement: Judgement) -> Pad:
    """Turn the four scores into a feeling with a fixed table.

    The same harm feels like worry when relief is in sight, and like fear or sadness when it is not. It is anger only at a person,
    the more so the more they are to blame.
    An exact feeling in `judgement.raw["pad"]` is used as it is.
    """
    if (exact := _exact_feeling(judgement)) is not None:
        return exact
    weight = _weight(judgement)
    harm = weight * max(0.0, -judgement.helps)
    good = weight * max(0.0, judgement.helps)
    blame = judgement.blame or 0.0
    dominance = DOMINANCE_HARM + DOMINANCE_RELIEF * judgement.relief + DOMINANCE_BLAME * blame
    if judgement.cause != "person" or judgement.blame == 0:
        dominance = min(DOMINANCE_BLAMELESS, dominance)
    return Pad.clipped(
        pleasure=PLEASURE_HELP * good - PLEASURE_HARM * harm,
        arousal=(
            AROUSAL_UNEXPECTED * weight * judgement.unexpected
            + (AROUSAL_HARM + AROUSAL_RELIEF * judgement.relief + AROUSAL_BLAME * blame) * harm
            + AROUSAL_HELP * good
        ),
        dominance=dominance * harm + DOMINANCE_HELP * good,
    )


def _reasoned_strength(judgement: Judgement) -> float:
    """Return how firmly the reasoned feeling counts, 0 for a neutral judgement."""
    if (exact := _exact_feeling(judgement)) is not None:
        return min(1.0, exact.size)
    return _weight(judgement) * max(abs(judgement.helps), STRENGTH_UNEXPECTED * judgement.unexpected)


def _feels(body: BodyState | None) -> bool:
    """Tell whether at least one need is known. Missing readings are no feeling, not a calm one."""
    return body is not None and any(state.reliable and state.comfort is not None for state in body.needs)


def _remembered(recalled: Sequence[RecalledMemory], settings: Settings) -> tuple[Pad, float] | None:
    """Return how the recalled moments felt together, and how far that moves the present feeling."""
    total = 0.0
    felt = NEUTRAL
    for item in recalled:
        weight = max(0.0, min(1.0, item.score)) * max(0.0, min(1.0, item.strength)) * item.memory.pull
        if weight:
            total += weight
            felt = felt.towards(item.memory.peak.towards(item.memory.end, END_SHARE), weight / total)
    return (felt, settings.recalled_limit * min(1.0, total)) if total else None


def appraise(
    situation: Situation,
    judgement: Judgement | None,
    recalled: Sequence[RecalledMemory],
    *,
    settings: Settings,
    switches: Switches,
) -> Appraisal | None:
    """Form the feeling of this moment.

    Args:
        situation: Facts and body; its gut feeling is ignored when body feeling is off
        judgement: The judge's answers, None when there are none
        recalled: Memories that surfaced; ignored when memory or recall is off
        settings: Limits
        switches: Which parts are on

    Returns:
        The feeling and its parts, or None when neither body nor reasoning says anything
    """
    body = situation.body if switches.body and _feels(situation.body) else None
    judged = judgement if switches.reasoning else None

    if body and judged:
        gut, thought = body.gut, reasoned(judged)
        gut_strength, thought_strength = body.gut_strength, _reasoned_strength(judged)
        total = gut_strength + thought_strength
        feeling = gut.towards(thought, thought_strength / total if total else 0.5)
        strength, importance = max(gut_strength, thought_strength), max(gut_strength, judged.matters)
    elif body:
        gut, thought = body.gut, None
        feeling, strength, importance = gut, body.gut_strength, body.gut_strength
    elif judged:
        gut, thought = None, reasoned(judged)
        feeling, strength, importance = thought, _reasoned_strength(judged), judged.matters
    else:
        return None

    past, share = None, 0.0
    if switches.memory and switches.recall and (remembered := _remembered(recalled, settings)):
        past, share = remembered
        feeling = feeling.towards(past, share)
        strength = max(strength, min(1.0, share * past.size))

    return Appraisal(
        feeling=feeling,
        strength=strength,
        importance=importance,
        emotion=closest_emotion(feeling),
        gut=gut,
        reasoned=thought,
        recalled=past,
        recalled_share=share,
    )
