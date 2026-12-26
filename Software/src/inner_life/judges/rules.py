"""Simple rules that stand in when no model can be reached."""

from collections.abc import Sequence
import math
import re
from typing import Final, Literal, NamedTuple

from src.inner_life.emotions import closest_emotion
from src.inner_life.ports import JudgeInput
from src.inner_life.types import Judgement, Pad, ReplyJudgement, Tone

from .given import DEGREES, reply_of, text_of

# What each degree of a need counts for, in the words that judge_input writes
COMFORT: Final = dict(zip((words for _, words in DEGREES), (1.0, 0.6, 0.25, 0.0), strict=True))
NEED: Final = re.compile(rf": ({'|'.join(sorted(COMFORT, key=len, reverse=True))})\b(?: for (\d+) (hour|day)s?)?")
LONG_HOURS: Final = 24
STILL_LACKING: Final = 0.7  # share of a harm that is left while it gets better
EASE: Final = 0.5

# How the body writes a value with what is usual. Read only when no needs are given, as without body feeling
RANGE: Final = re.compile(
    r"^(Soil moisture|Temperature|Air humidity) (?:is|was) (-?[\d.]+)(%| °C)\. The usual range is (-?[\d.]+) to (-?[\d.]+)(?:%| °C)\.",
)
LIGHT: Final = re.compile(r"^Light (?:is|was) ([\d.]+) lux\. (?:By day ([\d.]+) lux or more|At night up to ([\d.]+) lux) is usual\.")
HOURS_BEFORE: Final = re.compile(r"It was (-?[\d.]+)\S*(?: °C| lux)? \d+ hours? before\.")
YESTERDAY: Final = re.compile(r"It was (-?[\d.]+)\S*(?: °C| lux)? at this time yesterday\.")
BRIGHT_NIGHT: Final = 60.0  # times the usual limit at which light at night is as bad as it gets
LEAST_LACK: Final = 0.2  # less is met, as in the words for needs
LEAST_TREND: Final = 0.11  # more than one whole step of a sensor
NUMBER: Final = re.compile(r"-?\d+(?:\.\d+)?")

NEGATION: Final = re.compile(r"\b(?:not|no|never|nobody|without|\w+n't|cannot)\b")
NEGATION_REACH: Final = 3  # words between a negation and what it turns around

WATERED: Final = re.compile(r"\bwatered\b|\bsoil moisture (?:rose|jumped|increased|went up)\b")
TOUCHED: Final = re.compile(r"\b(?:touched|moved|shaken|shocks?|knocked|bumped)\b")
SUDDEN: Final = re.compile(r"\bsudden(?:ly)?\b|\babrupt(?:ly)?\b")

PLEASANT: Final = re.compile(
    r"\b(?:love\w*|lovely|beautiful|pretty|happy|glad|good|great|nice|wonderful|thank\w*|proud|enjoy\w*|content|calm|"
    r"warm|cosy|relie\w+|refresh\w*|grateful|joy\w*|delight\w*|better|sweet|kind)\b",
)
UNPLEASANT: Final = re.compile(
    r"\b(?:hat(?:e|es|ed)|ugly|stupid|useless|die|dying|dead|kill\w*|throw you|sad\w*|afraid|scared|fear\w*|worr\w+|"
    r"terrible|awful|bad|worse|worst|hurt\w*|pain\w*|thirsty|lonely|alone|angry|suffer\w*|neglect\w*|parched|miserable)\b",
)
# Asking whether the plant is well or thirsty does nothing to it, but "why are you so stupid" does
ASKS_HOW_IT_FEELS: Final = re.compile(
    r"^\W*(?:(?:and|but|so|oh|hey|then|why|how|since when) )*(?:are|were|do|did|have|don't|aren't) you\b(?!.*\b(?:i|me|my|we|us)\b)",
)
INSULT: Final = re.compile(r"\b(?:hat(?:e|es|ed)|ugly|stupid|useless|die|dead|kill\w*|throw)\b")
SENTENCES: Final = re.compile(r"[^.!?\n]+[.!?\n]*")
PROMISE: Final = re.compile(r"\b(?:will|won't|going to|gonna|i'll|let me|coming to)(?: \w+){0,3} (?:water|help|move|care|feed)\b")

REPLY_SIGNS: Final = {
    "acceptance": re.compile(
        r"\b(?:accept\w*|patien\w+|at peace|used to (?:it|this)|that is fine|it is fine|i can wait|as it is|content)\b",
    ),
    "worry": re.compile(r"\b(?:worr\w+|afraid|scared|fear\w*|anxious|nervous|uneasy|what if|dread\w*)\b"),
    "hope": re.compile(r"\b(?:hop(?:e|es|ing|eful)|look\w* forward|soon|will get better|trust)\b"),
    "blame": re.compile(r"\b(?:your fault|because of you|you (?:forgot|never|neglect\w*|ignored?|left|let me)|blame\w*|how could you)\b"),
}


class RulesJudge:
    """Judges by the state of the needs and a few English words. Works offline and always answers the same.

    Without needs, as when body feeling is off, it compares the measured values with the usual ranges that the facts name.

    Limits: it sees no connection between facts, so a fact without a need, range or listed word means nothing to it. Of a
    person's words it knows only the lists above: irony, other languages and most insults and promises pass unnoticed.
    It knows no degrees of novelty, only sudden, touched or seen before. Its numbers are choices, not measurements.
    """

    name = "rules-1"
    reads: Literal["situation", "reply"] = "situation"

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Judge what the situation means to the plant."""
        facts = " | ".join(given.facts).lower()
        message = _plain(given.message or "")
        harm, ease, relief = _weigh([*_read_needs(given.needs)] if given.needs else [*_read_facts(given.facts)])
        promise = 0.5 * _count(PROMISE, message, turned=-1, inside=True)
        words = weight_of_words(given.message or "") if given.words is None else given.words

        # What gets better counts for less, the worse the rest is
        helps = max(-1.0, min(1.0, ease * (1 - harm) - harm + words + given.lean))
        relief = min(1.0, max(0.0, relief + (0.4 if promise > 0 else 0.1 if message else 0.0)))
        if words + given.lean < 0 and message:
            relief = min(relief, 0.4)  # met needs are no relief from a threat or an insult
        matters = max(0.05, 0.9 * harm, ease, min(1.0, abs(words + given.lean)), 0.2 if message else 0.0)
        unexpected = self._unexpected(given, facts)
        return Judgement(
            unexpected=unexpected,
            helps=helps,
            relief=relief,
            matters=matters,
            cause=given.caused_by or _cause(given, facts, harm),
            blame=None if given.blame is None else given.blame * (1 - harm),  # who suffers has no strength to be angry
            emotion=_emotion(helps, unexpected, relief, matters),
            judge=self.name,
            raw={"harm": harm, "ease": ease, "words": words},
        )

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Look for words of acceptance, worry, hope and blame in the reply."""
        reply = _plain(reply_of(given))
        found = {name: max(0, _count(signs, reply, turned=0)) for name, signs in REPLY_SIGNS.items()}
        return ReplyJudgement(**{name: min(1.0, 0.5 * count) for name, count in found.items()}, judge=self.name, raw={"found": found})

    def judge_tone(self, text: str) -> Tone:
        """Weigh pleasant against unpleasant words."""
        return Tone(pleasure=_pleasantness(_plain(text_of(text))), judge=self.name)

    @staticmethod
    def _unexpected(given: JudgeInput, facts: str) -> float:
        if given.facts and set(given.facts) <= set(given.recent):
            return 0.1
        known = {NUMBER.sub("", fact) for fact in given.recent}
        for signs, new, again in ((SUDDEN, 0.8, 0.4), (TOUCHED, 0.6, 0.3)):
            if found := [fact for fact in given.facts if says(signs, fact.lower())]:
                return again if all(NUMBER.sub("", fact) in known for fact in found) else new
        return 0.3 if says(WATERED, facts) or given.message else 0.2


def weight_of_words(message: str) -> float:
    """Return how much good (above 0) or harm (below 0) a person's words do, by the words that are listed here."""
    message = _plain(message)
    promise = 0.5 * _count(PROMISE, message, turned=-1, inside=True)
    return max(-0.6, min(0.6, 0.6 * _pleasantness(_without_questions(message)) + promise))


class _Lack(NamedTuple):
    """How far one need is from being met, 0 to 1, how long, and where it is going."""

    size: float
    hours: float = 0.0
    trend: str = "steady"


def _weigh(lacks: Sequence[_Lack]) -> tuple[float, float, float]:
    """Return harm, ease and the chance of relief, each 0 to 1. The worst need decides on harm and relief."""
    harm, ease, relief = 0.0, 0.0, 1.0
    for lack in lacks:
        size = lack.size
        if lack.trend == "improving":
            ease = EASE
            size, chance = size * STILL_LACKING, 0.7
        else:
            chance = (0.1 if lack.hours >= LONG_HOURS else 0.4) + (0.0 if lack.trend == "worsening" else 0.1)
        harm = max(harm, size)
        if size:
            relief = min(relief, chance)
    return harm, ease, relief


def _read_needs(needs: Sequence[str]) -> list[_Lack]:
    lacks = []
    for text in needs:
        if match := NEED.search(text):
            hours = int(match[2] or 0) * (24 if match[3] == "day" else 1)
            lacks.append(_Lack(1 - COMFORT[match[1]], hours, trend=text.rpartition(", ")[2]))
    return lacks


def _read_facts(facts: Sequence[str]) -> list[_Lack]:
    """Compare each measured value with the usual one that its fact names."""
    lacks = []
    for fact in facts:
        if not (match := RANGE.match(fact) or LIGHT.match(fact)):
            continue
        size = _distance(match, float(match[1] if match.re is LIGHT else match[2]))
        if size < LEAST_LACK:
            continue
        before, yesterday = HOURS_BEFORE.search(fact), YESTERDAY.search(fact)
        # Light comes and goes with the hours, which is no trend
        change = size - _distance(match, float(before[1])) if before and match.re is not LIGHT else 0.0
        trend = "worsening" if change >= LEAST_TREND else "improving" if change <= -LEAST_TREND else "steady"
        was_so = yesterday is not None and _distance(match, float(yesterday[1])) >= LEAST_LACK
        lacks.append(_Lack(size, LONG_HOURS if was_so else 0, trend))
    return lacks


def _distance(usual: re.Match[str], value: float) -> float:
    """Return how far a value is outside what is usual, 1 at the end of a percentage or half a range away in degrees."""
    if usual.re is LIGHT:
        if usual[2]:
            return max(0.0, 1 - math.log1p(value) / math.log1p(float(usual[2])))
        return min(1.0, max(0.0, math.log(max(value, 1.0) / float(usual[3])) / math.log(BRIGHT_NIGHT)))
    low, high = float(usual[4]), float(usual[5])
    below, above = (low, 100 - high) if usual[3] == "%" else ((high - low) / 2,) * 2
    return min(1.0, max((low - value) / max(below, 1.0), (value - high) / max(above, 1.0), 0.0))


def _cause(given: JudgeInput, facts: str, harm: float) -> Literal["nature", "person", "unknown"]:
    if given.message or says(WATERED, facts):
        return "person"
    if says(TOUCHED, facts) or not (given.needs or harm):  # wind or a cat can move a pot too
        return "unknown"
    return "nature"


def _emotion(helps: float, unexpected: float, relief: float, matters: float) -> str:
    """Name the feeling that the answers point to; only for logs."""
    if abs(helps) < 0.1 and unexpected < 0.5:
        return "neutral"
    return closest_emotion(Pad.clipped(helps, unexpected + matters - 0.5, (2 * relief - 1) * matters))


def _plain(text: str) -> str:
    return text.lower().replace("\u2019", "'")


def _without_questions(message: str) -> str:
    """Leave out the sentences that only ask the plant how it feels."""
    return "".join(one for one in SENTENCES.findall(message) if INSULT.search(one) or not ASKS_HOW_IT_FEELS.match(one))


def _count(signs: re.Pattern[str], text: str, *, turned: int, inside: bool = False) -> int:
    """Count signs in a text. One closely after a negation counts as `turned`; with `inside` also one that holds it."""
    total = 0
    for sentence in re.split(r"[.,;:!?|\n]", text):
        for found in signs.finditer(sentence):
            words = [*sentence[: found.start()].split()[-NEGATION_REACH:], *([found[0]] if inside else [])]
            total += turned if NEGATION.search(" ".join(words)) else 1
    return total


def says(signs: re.Pattern[str], text: str) -> bool:
    """Tell whether a text holds a sign that no negation just before it turns around."""
    return _count(signs, text, turned=0) > 0


def _pleasantness(text: str) -> float:
    """Return -1 to 1; a single word gives 0.5, and more words of one kind approach 1."""
    good, bad = _count(PLEASANT, text, turned=-1), _count(UNPLEASANT, text, turned=-1)
    good, bad = max(good, 0) + max(-bad, 0), max(bad, 0) + max(-good, 0)
    return (good - bad) / (good + bad + 1)
