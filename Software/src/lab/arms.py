"""The twelve arms of the lab: which part of the inner life is off or replaced in each."""

from typing import Any, Final

from src.inner_life.config import JudgeName, Switches

FULL: Final = "full"
WORDING: Final = "wording_judge"
NO_CHARACTER: Final = "no_character"
NO_OPINIONS: Final = "no_opinions"
_NO_MEMORY: Final = {"memory": False, "recall": False}
CHANGES: Final[dict[str, dict[str, Any]]] = {
    FULL: {},
    "no_feelings": {
        "body": False,
        "reasoning": False,
        "mood": False,
        "reflection": False,
        "character": False,
        "opinions": False,
        **_NO_MEMORY,
    },
    "no_memory": _NO_MEMORY,
    "no_body_feeling": {"body": False},
    "no_reasoning": {"reasoning": False, "opinions": False},
    "no_carry_over": {"mood": False},
    "no_reflection": {"reflection": False},
    "mood_blind_recall": {"mood_bias": False},
    "shuffled_recall": {"shuffled_recall": True, "mood_bias": False},
    WORDING: {"judge": "wording"},
    NO_CHARACTER: {"character": False},
    NO_OPINIONS: {"opinions": False},
}


def switches_of(arm: str, judge: JudgeName, *, holds_character: bool = False) -> Switches:
    """Return the switches of an arm.

    Args:
        arm: Its name
        judge: The one that all arms but the wording arm use
        holds_character: The scenario keeps character as born in every arm

    Raises:
        ValueError: If there is no such arm
    """
    if arm not in CHANGES:
        msg = f"unknown arm {arm!r}; known are {', '.join(CHANGES)}"
        raise ValueError(msg)
    held = {"character": False} if holds_character else {}
    return Switches(**{"judge": judge, **CHANGES[arm], **held})
