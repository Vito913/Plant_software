"""Emotion names and the feeling each stands for, the same values as in the thesis.

They come from two sources. "Angry", and within 0.01 "frightened", are ratings of 1977 as Guo and Choi (2021, table 4) give them.
"Sad" and "disgusted" are not the ratings of those words, but the values for Distress and Disliking of the ALMA character engine
(Gebhard 2005, table 2), which its author partly filled in by likeness. Where the other values come from could not be checked.
"""

from typing import Final

from .types import Pad

EMOTIONS: Final[dict[str, Pad]] = {
    name: Pad(pleasure=pleasure, arousal=arousal, dominance=dominance)
    for name, (pleasure, arousal, dominance) in {
        "angry": (-0.51, 0.59, 0.25),
        "disgusted": (-0.40, 0.20, 0.10),
        "frightened": (-0.64, 0.60, -0.42),
        "happy": (0.46, 0.20, 0.15),
        "sad": (-0.4, -0.2, -0.5),
        "surprised": (0.30, 0.67, 0.25),
        "bored": (-0.65, -0.62, -0.33),
        "curious": (0.22, 0.62, -0.01),
        "dignified": (0.55, 0.22, 0.61),
        "elated": (0.50, 0.42, 0.23),
        "excited": (0.76, 0.67, 0.35),
        "inhibited": (-0.54, -0.04, -0.41),
        "loved": (0.87, 0.54, -0.18),
        "puzzled": (-0.41, 0.48, -0.33),
        "sleepy": (0.20, -0.70, -0.44),
        "unconcerned": (-0.13, -0.41, 0.08),
        "violent": (-0.50, 0.62, 0.38),
        "neutral": (0.0, 0.0, 0.0),
    }.items()
}
NEAR_NEUTRAL: Final = 0.1
# Below this size a feeling gets no name. The names stand for strong feelings, and near the middle all of them are close
# together, so a tiny change would turn "dignified" into "excited"
MILD: Final = 0.45
# How strong a feeling with a name is, on one scale for all of them. Measured against the size of its own name, "happy" would
# be strong as soon as it had a name at all
CLEAR: Final = 0.6
STRONG: Final = 0.85
# The two ends of pleasure, arousal and dominance in plain words
SIDES: Final = (("unpleasant", "pleasant"), ("drained", "stirred up"), ("powerless", "in control"))
CLEAR_SIDE: Final = 0.2
CLEARLY_PLEASANT: Final = 0.3


def closest_emotion(feeling: Pad) -> str:
    """Return the name that points the same way as a feeling, however weak; "neutral" only when very weak."""
    if max(map(abs, feeling.values)) < NEAR_NEUTRAL:
        return "neutral"

    def likeness(name: str) -> float:
        return sum(a * b for a, b in zip(feeling.values, EMOTIONS[name].values, strict=True)) / EMOTIONS[name].size

    return max((name for name in EMOTIONS if name != "neutral"), key=likeness)


def describe(feeling: Pad) -> str:
    """Put a feeling in words for a prompt, without numbers: "strongly frightened", or "slightly pleasant" when it is mild."""
    if feeling.size < MILD:
        return _mild(feeling)
    name = closest_emotion(feeling)
    degree = "slightly" if feeling.size < CLEAR else "clearly" if feeling.size < STRONG else "strongly"
    return f"{degree} {name}"


def _mild(feeling: Pad) -> str:
    """Describe a weak feeling by its sides, which change as little as it does itself."""
    (bad, good), *others = SIDES
    words = []
    if abs(feeling.pleasure) >= NEAR_NEUTRAL:
        side = good if feeling.pleasure > 0 else bad
        words.append(side if abs(feeling.pleasure) >= CLEARLY_PLEASANT else f"slightly {side}")
    for value, names in zip(feeling.values[1:], others, strict=True):
        if abs(value) >= CLEAR_SIDE:
            words.append(f"a little {names[value > 0]}")
    return ", ".join(words) or "calm, nothing in particular"
