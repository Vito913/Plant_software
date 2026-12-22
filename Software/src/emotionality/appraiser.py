"""The rational side of emotion: judging an event with Scherer's stimulus evaluation checks."""

from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Final, Protocol

import requests

from src.helpers import ekman_to_pad
from src.used_types import PadValues
from src.utils.logging_config import get_component_logger

from .needs import clamp

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI
    from transformers.pipelines import Pipeline  # type: ignore

# Request and answer format: https://docs.typesafe.ai/primitives/score and https://api.typesafe.ai/openapi.json
JEV_URL: Final = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL: Final = "jev-1.16.0"
JEV_TIMEOUT: Final = (3.05, 10.0)  # seconds to connect, seconds to answer
JEV_KEY_ENV: Final = "TYPESAFE_API_KEY"
JEV_KEY_FILE: Path = Path(".secrets/jev_key")

# Share of the classifier's feeling in ClassicAppraiser; the rest comes from the checks. 1.0 is the thesis setup
CLASSIFIER_SHARE: Final = 0.5

# Levels run from low to high. The model sees only the words, never the level numbers.
JEV_QUESTIONS: Final[dict[str, dict[str, Any]]] = {
    "novelty": {
        "type": "score",
        "instructions": "How unexpected is the event for the plant, given the recent context and how familiar such occasions are?",
        "criteria": [
            "Routine: the same as usual, nothing has changed",
            "Somewhat different from what came before",
            "Sudden, surprising or never experienced before",
        ],
    },
    "pleasantness": {
        "type": "score",
        "instructions": "How pleasant is the event in itself for the plant, whatever its consequences?",
        "criteria": [
            "Very unpleasant, such as cruelty, insults or pain",
            "Somewhat unpleasant",
            "Neither pleasant nor unpleasant",
            "Somewhat pleasant",
            "Very pleasant, such as warmth, affection or beauty",
        ],
    },
    "goal_conduciveness": {
        "type": "score",
        "instructions": "Does the event help or harm what the plant wants: to stay alive, to grow, and to be cared for?",
        "criteria": [
            "Seriously threatens its survival, growth or care",
            "Gets somewhat in the way",
            "Makes no difference",
            "Helps somewhat",
            "Gives it something it strongly needs",
        ],
    },
    "coping_potential": {
        "type": "score",
        "instructions": "How well can the plant deal with the event? It cannot move, but it can adapt, wait and ask people for help.",
        "criteria": [
            "It is helpless and nobody is there to help",
            "It can partly cope, or help is uncertain",
            "It can easily cope, or there is nothing to cope with",
        ],
    },
    "norm_compatibility": {
        "type": "score",
        "instructions": "Does the behaviour in the event fit how a living being and its caretaker ought to treat each other?",
        "criteria": [
            "Clearly wrong: cruel, unfair or neglectful",
            "Somewhat inconsiderate",
            "Neutral, or nobody's behaviour is involved",
            "Considerate",
            "Clearly good: kind, fair and caring",
        ],
    },
    "importance": {
        "type": "score",
        "instructions": "How much does the event matter to the plant?",
        "criteria": [
            "It does not matter",
            "It matters a little",
            "It matters clearly",
            "It is one of the most important things that could happen",
        ],
    },
}
# These run from bad through neutral to good, so their middle level is 0
TWO_SIDED: Final = {"pleasantness", "goal_conduciveness", "norm_compatibility"}


@dataclass(frozen=True)
class AppraisalContext:
    """What the appraiser may weigh besides the event, all in words.

    Attributes:
        recent_occurrence: What happened before
        body: The condition of the plant, from BodilyFeeling.reason
        familiarity: How many similar occasions are remembered
    """

    recent_occurrence: str | None = None
    body: str | None = None
    familiarity: str | None = None

    def as_state(self, text: str) -> dict[str, str]:
        """Return the event and the known context under descriptive names."""
        state = {
            "event": text,
            "condition_of_the_plant": self.body,
            "recent_context": self.recent_occurrence,
            "familiarity": self.familiarity,
        }
        return {name: value for name, value in state.items() if value}


@dataclass(frozen=True)
class Appraisal:
    """Result of the checks and the feeling they lead to.

    Attributes:
        novelty: 0 routine to 1 surprising
        pleasantness: -1 unpleasant to 1 pleasant
        goal_conduciveness: -1 harms its goals to 1 helps them
        coping_potential: 0 helpless to 1 in control
        norm_compatibility: -1 wrong to 1 good
        importance: 0 to 1
        intensity: Strength of the resulting feeling, 0 to 1
        pad: Direction of the resulting feeling
        source: Which appraiser answered, "jev:<model>" or "classic"
    """

    novelty: float
    pleasantness: float
    goal_conduciveness: float
    coping_potential: float
    norm_compatibility: float
    importance: float
    intensity: float
    pad: PadValues
    source: str


class Appraiser(Protocol):
    """Judges what an event means to the plant."""

    def appraise(self, text: str, context: AppraisalContext) -> Appraisal:
        """Judge the event in the given context."""
        ...


def checks_to_pad(
    *,
    novelty: float,
    pleasantness: float,
    goal_conduciveness: float,
    coping_potential: float,
    norm_compatibility: float,
    importance: float,
) -> PadValues:
    """Translate the checks into a feeling; see MATH.md, section 3."""
    return PadValues(
        pleasure=clamp(0.4 * pleasantness + 0.45 * goal_conduciveness + 0.15 * norm_compatibility),
        arousal=clamp(0.45 * novelty + 0.4 * importance + 0.25 * max(0.0, -goal_conduciveness) - 0.2),
        dominance=clamp(0.8 * (2 * coping_potential - 1) * (0.2 + 0.8 * importance)),
    )


def checks_to_intensity(
    *,
    novelty: float,
    pleasantness: float,
    goal_conduciveness: float,
    norm_compatibility: float,
    importance: float,
) -> float:
    """Return how strongly the checks are felt: the most extreme one, weakened when it matters little."""
    extreme = max(0.5 * novelty, abs(pleasantness), abs(goal_conduciveness), abs(norm_compatibility))
    return clamp(extreme * (0.4 + 0.6 * importance), 0.0)


def load_jev_key() -> str | None:
    """Return the Jev key from the environment, else from the secrets folder."""
    key = os.environ.get(JEV_KEY_ENV, "").strip()
    if not key and JEV_KEY_FILE.is_file():
        key = JEV_KEY_FILE.read_text(encoding="utf-8").strip()
    return key or None


class JevAppraiser:
    """Judges events with TypeSafe AI's hosted decision model, one request per event."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def appraise(self, text: str, context: AppraisalContext) -> Appraisal:
        """Judge the event with one request holding a question per check.

        Raises:
            requests.RequestException: If the request fails
            ValueError: If the answer does not have the documented format
        """
        response = requests.post(
            JEV_URL,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": JEV_MODEL, "state": context.as_state(text), "questions": JEV_QUESTIONS},
            timeout=JEV_TIMEOUT,
        )
        response.raise_for_status()
        body = response.json()
        try:
            checks = {name: self._read_check(name, body["answers"][name]) for name in JEV_QUESTIONS}
            answered_by = str(body.get("model", JEV_MODEL))
        except (KeyError, TypeError, AttributeError) as e:
            msg = "Jev answered in an unexpected format"
            raise ValueError(msg) from e
        return Appraisal(
            **checks,
            intensity=checks_to_intensity(**{name: value for name, value in checks.items() if name != "coping_potential"}),
            pad=checks_to_pad(**checks),
            source=f"jev:{answered_by}",
        )

    @staticmethod
    def _read_check(name: str, answer: dict[str, Any]) -> float:
        """Scale a score, which runs from 0 to the top level number, to the range of its check."""
        fraction = float(answer["score"]) / (len(JEV_QUESTIONS[name]["criteria"]) - 1)
        if not 0 <= fraction <= 1.001:
            msg = f"Jev gave an impossible score for {name}"
            raise ValueError(msg)
        return clamp(2 * fraction - 1 if name in TWO_SIDED else fraction)


class ClassicAppraiser:
    """The thesis baseline: an Ekman classifier for the feeling and a language model for the checks."""

    def __init__(self, llm: "ChatOpenAI | None", classifier: "Pipeline | None", *, classifier_share: float = CLASSIFIER_SHARE) -> None:
        self.llm = llm
        self.classifier = classifier
        self.classifier_share = classifier_share
        self.logger = get_component_logger(component="emotional_model", name="classic_appraiser", level=logging.INFO)

    def appraise(self, text: str, context: AppraisalContext) -> Appraisal:
        """Judge the event.

        Raises:
            ValueError: If the classifier returns nothing, or no classifier or language model was given
            TypeError: If the classifier returns an unexpected format
        """
        if self.classifier is None or self.llm is None:
            msg = "ClassicAppraiser needs both a classifier and a language model"
            raise ValueError(msg)
        pad = self._classify(text)
        response = self.llm.invoke(self._build_prompt(text, context, pad))
        answer = self._parse(str(response.content))

        checks = {
            "novelty": clamp(answer.get("novelty", 0.0), 0.0),
            "pleasantness": clamp(answer.get("pleasantness", 0.0)),
            "goal_conduciveness": clamp(answer.get("goal_conduciveness", 0.0)),
            "coping_potential": clamp(answer.get("coping_potential", 0.5), 0.0),
            "norm_compatibility": clamp(answer.get("norm_compatibility", 0.0)),
            "importance": clamp(answer["importance"], 0.0),
        }
        if "goal_conduciveness" in answer:
            judged = checks_to_pad(**checks)
            share = self.classifier_share
            pad = PadValues(
                pleasure=share * pad["pleasure"] + (1 - share) * judged["pleasure"],
                arousal=share * pad["arousal"] + (1 - share) * judged["arousal"],
                dominance=share * pad["dominance"] + (1 - share) * judged["dominance"],
            )
        return Appraisal(**checks, intensity=clamp(answer["intensity"], 0.0), pad=pad, source="classic")

    def _classify(self, text: str) -> PadValues:
        result: Any = self.classifier(text) if self.classifier else None
        if not result:
            msg = "Classifier returned no results"
            raise ValueError(msg)
        if not isinstance(result, list):
            msg = "Unexpected classifier result format"
            raise TypeError(msg)
        return ekman_to_pad(result[0])

    @staticmethod
    def _build_prompt(text: str, context: AppraisalContext, pad: PadValues) -> str:
        state = "\n".join(f"- {name.replace('_', ' ')}: {value}" for name, value in context.as_state(text).items())
        return f"""You judge what an event means to a plant that wants to stay alive, to grow and to be cared for.
It cannot move, but it can adapt, wait and ask people for help.

{state}

A classifier read these values from the wording alone, each from -1 to 1:
pleasure {pad["pleasure"]:.2f}, arousal {pad["arousal"]:.2f}, dominance {pad["dominance"]:.2f}

Judge the event itself, not only its wording. Return only this JSON object, with a number for every key but the last:
{{
    "novelty": 0 routine to 1 surprising,
    "pleasantness": -1 unpleasant to 1 pleasant in itself,
    "goal_conduciveness": -1 harms what the plant wants to 1 helps it,
    "coping_potential": 0 helpless to 1 can easily deal with it,
    "norm_compatibility": -1 wrong treatment to 1 good treatment, 0 when nobody's behaviour is involved,
    "intensity": 0 to 1, how strong the resulting emotion is,
    "importance": 0 to 1, how much the event matters to the plant,
    "emotional_description": "at most 3 words"
}}"""

    def _parse(self, content: str) -> dict[str, float]:
        """Read the numbers from the answer, or return weak values when it cannot be used."""
        try:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            answer = json.loads(match.group(0)) if match else {}
            numbers = {name: float(value) for name, value in answer.items() if name != "emotional_description"}
            if not {"intensity", "importance"} <= numbers.keys() or not all(math.isfinite(value) for value in numbers.values()):
                msg = "The answer lacks a usable intensity or importance"
                raise ValueError(msg)
        except (ValueError, TypeError):
            self.logger.warning("Could not read the language model's appraisal, using weak values")
            return {"intensity": 0.2, "importance": 0.2}
        return numbers


class FallbackAppraiser:
    """Asks the first appraiser, and the second when the first fails."""

    def __init__(self, primary: Appraiser, fallback: Appraiser) -> None:
        self.primary = primary
        self.fallback = fallback
        self.logger = get_component_logger(component="emotional_model", name="appraiser", level=logging.INFO)

    def appraise(self, text: str, context: AppraisalContext) -> Appraisal:
        """Judge the event with whichever appraiser answers."""
        try:
            return self.primary.appraise(text, context)
        except (requests.RequestException, ValueError) as e:
            self.logger.warning("%s failed (%s), using %s", type(self.primary).__name__, e, type(self.fallback).__name__)
            return self.fallback.appraise(text, context)


def build_appraiser(llm: "ChatOpenAI | None", classifier: "Pipeline | None") -> Appraiser:
    """Return Jev backed by the classic appraiser when there is a key, else the classic one alone."""
    classic = ClassicAppraiser(llm=llm, classifier=classifier)
    key = load_jev_key()
    return FallbackAppraiser(JevAppraiser(key), classic) if key else classic
