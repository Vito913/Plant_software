"""The approach of the thesis: a text classifier reads the feeling from the wording of the reply."""

from collections.abc import Callable
import math
from typing import Any, Final, Literal

from src.inner_life.emotions import EMOTIONS
from src.inner_life.ports import JudgeInput, ServiceError
from src.inner_life.types import Judgement, Pad, ReplyJudgement, Tone

from .given import reply_of, text_of

type Classifier = Callable[[str], list[list[dict[str, Any]]]]

# Labels of the classifier and the emotion each stands for; the values in EMOTIONS are those of the thesis
EKMAN: Final = {
    "anger": "angry",
    "disgust": "disgusted",
    "fear": "frightened",
    "joy": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "surprise": "surprised",
}
STRONGEST: Final = max(EMOTIONS[name].size for name in EKMAN.values())
SUM_TOLERANCE: Final = 0.02


class WordingJudge:
    """Scores the reply with an Ekman classifier and turns that feeling into answers.

    The classifier knows no situation, only a feeling, so the answers are worked back from it. The table of the
    appraisal reads pleasure from `helps`, dominance from `relief`, arousal mostly from `unexpected` and strength from
    `matters`. Therefore:

    - helps = pleasure
    - relief = (dominance + 1) / 2, so that 0.5 stands for neither in control nor helpless
    - unexpected = arousal, and 0 when the arousal is negative, which the answer cannot express
    - matters = size of the feeling, where the strongest emotion of the classifier counts as 1

    That only comes near. The exact feeling is in `raw["pad"]`, for an appraisal that wants to use it directly.
    """

    reads: Literal["situation", "reply"] = "reply"

    def __init__(self, classifier: Classifier) -> None:
        self._classifier = classifier
        model = getattr(getattr(classifier, "model", None), "name_or_path", None)
        self.name = f"wording:{model}" if isinstance(model, str) and model else "wording"

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Judge the situation by the feeling in the reply alone. The cause cannot be known."""
        scores, pad = self._score(reply_of(given))
        return Judgement(
            unexpected=max(0.0, pad.arousal),
            helps=pad.pleasure,
            relief=(pad.dominance + 1) / 2,
            matters=min(1.0, pad.size / STRONGEST),
            cause="unknown",
            emotion=EKMAN[max(scores, key=scores.__getitem__)],
            judge=self.name,
            raw=_raw(scores, pad),
        )

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Read worry from fear, hope from joy and blame from anger, roughly. Acceptance has no label and stays 0."""
        scores, pad = self._score(reply_of(given))
        return ReplyJudgement(
            worry=scores.get("fear", 0.0),
            hope=scores.get("joy", 0.0),
            blame=scores.get("anger", 0.0),
            judge=self.name,
            raw=_raw(scores, pad),
        )

    def judge_tone(self, text: str) -> Tone:
        """Return the pleasure of the classifier's feeling, which stays between -0.64 and 0.46."""
        scores, pad = self._score(text_of(text))
        return Tone(pleasure=pad.pleasure, judge=self.name, raw=_raw(scores, pad))

    def _score(self, text: str) -> tuple[dict[str, float], Pad]:
        """Return the score per label and the average feeling, weighted by the scores as in the thesis."""
        try:
            (found,) = self._classifier(text)
            scores = {str(item["label"]).lower(): float(item["score"]) for item in found}
            is_whole = len(scores) == len(found)
        except (ArithmeticError, LookupError, OSError, RuntimeError, TypeError, ValueError) as e:
            msg = f"the classifier could not score the text ({type(e).__name__}: {e})"
            raise ServiceError(msg) from e
        if unknown := scores.keys() - EKMAN.keys():
            msg = f"the classifier used unknown labels: {', '.join(sorted(unknown))}"
            raise ServiceError(msg)
        values = scores.values()
        if not is_whole or not all(0 <= value <= 1 for value in values) or not math.isclose(sum(values), 1, abs_tol=SUM_TOLERANCE):
            msg = "the classifier's scores are not a whole set of probabilities"
            raise ServiceError(msg)
        parts = [[score * value for value in EMOTIONS[EKMAN[label]].values] for label, score in scores.items()]
        return scores, Pad.clipped(*(sum(axis) for axis in zip(*parts, strict=True)))


def _raw(scores: dict[str, float], pad: Pad) -> dict[str, dict[str, float]]:
    return {"pad": pad.model_dump(), "scores": scores}
