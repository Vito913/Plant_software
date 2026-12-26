"""Why a feeling is what it is, in neutral sentences built from the numbers that made it. No model is asked.

Only what moved the feeling is named. When nothing here explains it, the last sentence says so, because the plant must
be able to answer "why?" without making something up.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
import json
import re
from typing import Final, Literal, NamedTuple

from .config import Settings
from .types import Appraisal, BodyState, Event, EventKind, Judgement, Moment, MoodState, Need, NeedState, Pad, RecalledMemory, Situation

MET: Final = 0.9  # comfort from which a need is as it should be
A_LITTLE: Final = 0.6  # comfort from which it is only a little off
NOTICEABLE: Final = 0.08  # pleasure or displeasure that something adds, from which it is worth naming
WORDS_NOTICEABLE: Final = 0.15
STIRRED: Final = 0.2  # arousal that is told, so it needs a reason too
LINGERS_HOURS: Final = 12.0  # an emotion halves in three hours, so what is older hardly counts
QUOTE_KEPT: Final = 200  # characters
RECENT_CHANGE: Final = timedelta(minutes=45)  # the body feels a change for half an hour, and a talk can start a little later
UNCLEAR: Final = "What else makes it so is not clear."
UNCLEAR_STIR: Final = "Why it is stirred up is not clear."
NOTHING: Final = "Nothing in particular stands out."

# What is off with a need: too little, too much
_OFF: Final[dict[Need, tuple[str, str]]] = {
    Need.WATER: ("The soil is {}too dry", "The soil is {}too wet"),
    Need.WARMTH: ("It is {}too cold", "It is {}too warm"),
    Need.AIR_MOISTURE: ("The air is {}too dry", "The air is {}too humid"),
    Need.LIGHT: ("There is {}too little light", "There is {}too much light"),
    Need.REST: ("It is {}too light for the night", "It is {}too light for the night"),
    Need.CALM: ("The pot was touched or moved", "The pot was touched or moved"),
}
_RIGHT: Final[dict[Need, str]] = {
    Need.WATER: "water",
    Need.WARMTH: "warmth",
    Need.AIR_MOISTURE: "the air",
    Need.LIGHT: "light",
    Need.REST: "the dark of the night",
    Need.CALM: "standing still",
}
_NO_REASON: Final = frozenset({EventKind.CHAT, EventKind.QUIET, EventKind.NIGHT_BEGAN, EventKind.NIGHT_ENDED, EventKind.REFLECTION})
_STIRRING: Final = frozenset({EventKind.WATERED, EventKind.SUDDEN_CHANGE, EventKind.TOUCHED})
_GOOD: Final = frozenset({EventKind.NEED_MET, EventKind.WATERED})


class _Reason(NamedTuple):
    text: str
    pull: float  # above 0 it makes the feeling more pleasant, below 0 less
    stirs: bool = False  # it can explain why the feeling is stirred up


def reasons(
    situation: Situation,
    feeling: Pad,
    appraisal: Appraisal | None,
    *,
    judgement: Judgement | None,
    before: MoodState,
    recalled: Sequence[RecalledMemory],
    earlier: Sequence[Moment],
    settings: Settings,
    resting: tuple[str, float] | None = None,
    between_them: Sequence[tuple[str, float]] = (),
    dull: tuple[str, float] | None = None,
    stirred: Pad | None = None,
    stirred_by_them: bool = True,
    concern: float = 0.0,
    concern_theirs: float = 0.0,
) -> tuple[str, ...]:
    """Say where the present feeling comes from, what explains it best first.

    Args:
        situation: What the plant faces
        feeling: The present feeling
        appraisal: The feeling that this moment called for, and its parts
        judgement: What the judge answered, if it did
        before: Emotion and mood from before this moment
        recalled: Memories that surfaced
        earlier: Moments of the last hours, oldest first
        settings: Temperament and half-lives
        resting: How the resting mood has shifted since the plant was born, in words and in pleasure
        between_them: What still hurts about whoever speaks, and what the plant regrets, in words and in pleasure
        dull: That little changed lately, in words and in pleasure
        stirred: What talk has stirred up
        stirred_by_them: That was mostly whoever speaks now; else it is told without a hint at anybody
        concern: What the worst trouble of anybody adds to pleasure
        concern_theirs: What that of whoever speaks now adds; of another one nothing is told but that there is something
    """
    is_worried = concern_theirs <= -NOTICEABLE  # then their words weigh on it for that, and not because they sting
    found = [
        *_of_words(judgement, appraisal, situation.event),
        *(_Reason(text, pull, stirs=True) for text, pull in between_them if abs(pull) >= NOTICEABLE),
        *_of_event(situation),
        *_of_body(situation.body, appraisal),
        *_of_earlier(earlier, before, situation, settings),
        *_of_memories(appraisal, recalled, situation.time),
        *_of_mood(before, settings),
        *_of_concern(concern, concern_theirs),
        *([] if stirred_by_them and is_worried and stirred and stirred.pleasure < 0
          else _of_talk(stirred, is_theirs=stirred_by_them, told_trouble=concern_theirs < 0)),
        *([_Reason(*dull)] if dull else []),
        *([_Reason(*resting)] if resting and abs(resting[1]) >= NOTICEABLE else []),
    ]
    side = feeling.pleasure
    is_unclear = feeling.arousal >= STIRRED and not any(reason.stirs for reason in found)
    if is_unclear:
        found.append(_of_change(earlier, situation) or _Reason(UNCLEAR_STIR, 0.0))
    if abs(side) < NOTICEABLE:
        return tuple(reason.text for reason in found) or (NOTHING,)
    fitting = [reason.text for reason in found if reason.pull * side > 0]
    others = [reason.text for reason in found if reason.pull * side <= 0]
    return (*fitting, *others, *(() if fitting else (UNCLEAR,)))


def pull_of_words(judgement: Judgement | None, appraisal: Appraisal | None) -> float:
    """Return how much good (above 0) or harm (below 0) a person's words did, 0 when that is not known.

    The rules judge gives the share of the words. Another judge only tells whether a person is the cause of it all.
    """
    if judgement is None:
        return 0.0
    words = judgement.raw.get("words")
    if isinstance(words, int | float):
        return float(words)
    return appraisal.reasoned.pleasure if judgement.cause == "person" and appraisal and appraisal.reasoned else 0.0


def ago(time: datetime, now: datetime) -> str:
    """Say how long ago something was, such as "about 3 days ago"."""
    minutes = (now - time) / timedelta(minutes=1)
    if minutes < 2:
        return "just now"
    if minutes < 60:
        return f"about {round(minutes)} minutes ago"
    return f"about {span(minutes)} ago"


def span(minutes: float) -> str:
    """Put a length of time in words, such as "20 minutes" or "3 days"."""
    hour, day = 60, 60 * 24
    for least, size, name in (
        (365 * day, 365 * day, "year"),
        (30 * day, 30 * day, "month"),
        (14 * day, 7 * day, "week"),
        (day, day, "day"),
        (hour, hour, "hour"),
        (1, 1, "minute"),
    ):
        if minutes >= least:
            count = round(minutes / size)
            return f"{count} {name}{'s' if count > 1 else ''}"
    return "less than a minute"


def straight(text: str) -> str:
    """Return a text with plain apostrophes, because the word rules are written with those."""
    return re.sub(r"[\u2018\u2019\u02bc]", "'", text)


def quoted(text: str, limit: int | None = None) -> str:
    """Put someone's words on one line in quotes that they cannot close, so that they stay recognisable as words."""
    text = " ".join(text.split())
    if limit is not None and len(text) > limit:
        text = f"{text[:limit].rstrip()}…"
    return json.dumps(text, ensure_ascii=False)


# ---------- each possible reason ----------


def _of_words(judgement: Judgement | None, appraisal: Appraisal | None, event: Event) -> list[_Reason]:
    pull = pull_of_words(judgement, appraisal) if event.message is not None else 0.0
    if abs(pull) < WORDS_NOTICEABLE:
        return []
    return [_Reason(f"What the person just said {'lifts' if pull > 0 else 'weighs on'} the feeling.", pull, stirs=True)]


def _of_event(situation: Situation) -> list[_Reason]:
    event = situation.event
    if event.kind in _NO_REASON or not event.facts:
        return []
    if event.kind == EventKind.NEED_UNMET and any(_is_off(state) for state in _known(situation.body) if state.need in event.needs):
        return []  # the need itself says it
    return [_Reason(f"Just now: {event.facts[0].text}", _side_of(event.kind), stirs=True)]


def _of_body(body: BodyState | None, appraisal: Appraisal | None) -> list[_Reason]:
    if body is None or not body.needs or appraisal is None:
        return []
    known = _known(body)
    if not known:
        return [_Reason("How the body is cannot be told, because nothing was measured lately.", 0.0)]
    known.sort(key=lambda one: one.comfort or 0.0)
    found = [_Reason(_need_in_words(state), -1.0, stirs=True) for state in known if _is_off(state)]
    right = [_RIGHT[state.need] for state in body.needs if state in known and not _is_off(state)]
    if right and appraisal.gut and (appraisal.gut.pleasure > 0 or len(right) == len(known)):
        listed = f"{', '.join(right[:-1])} and {right[-1]}" if len(right) > 1 else right[0]
        found.append(_Reason(f"The body is well in this: {listed}.", 1.0))
    return found


def _of_earlier(earlier: Sequence[Moment], before: MoodState, situation: Situation, settings: Settings) -> list[_Reason]:
    """Name the earlier moments that still count most, when an emotion from before is left over."""
    off = {state.need for state in _known(situation.body) if _is_off(state)}
    found: dict[str, _Reason] = {}
    left = before.emotion
    if left.arousal >= STIRRED / 2 and (moment := _still_felt("arousal", left.arousal, earlier, off, situation.time, settings)):
        found[moment.id] = _Reason(_lingers(moment, situation), 0.0, stirs=True)
    if abs(left.pleasure) >= NOTICEABLE and (moment := _still_felt("pleasure", left.pleasure, earlier, off, situation.time, settings)):
        found[moment.id] = _Reason(_lingers(moment, situation), left.pleasure, stirs=moment.id in found)
    return list(found.values())


def _still_felt(
    axis: Literal["pleasure", "arousal"],
    left: float,
    earlier: Sequence[Moment],
    off: set[Need],
    now: datetime,
    settings: Settings,
) -> Moment | None:
    """Return the earlier moment that moved one side of the feeling most, counted as faded by now, in the way it still is."""
    best, best_share = None, NOTICEABLE
    for moment in earlier:
        event = moment.situation.event
        if event.message is not None:
            words = pull_of_words(moment.judgement, moment.appraisal)
            if abs(words) < WORDS_NOTICEABLE or (axis == "pleasure" and words * left < 0):
                continue  # that something was said in a bad hour does not make it the cause
        elif event.kind in _NO_REASON or not event.facts or off.intersection(event.needs):
            continue
        change = _total(moment.mood_after, axis) - _total(moment.mood_before, axis)
        share = change * 0.5 ** (max(0.0, (now - moment.time) / timedelta(hours=1)) / settings.emotion_half_life_hours)
        if share * left > 0 and abs(share) >= best_share:
            best, best_share = moment, abs(share)
    return best


def _lingers(moment: Moment, now: Situation) -> str:
    event, speaker = moment.situation.event, now.event.who
    if event.message is None:
        what = event.facts[0].text
    else:
        is_other = event.who is not None and speaker is not None and event.who.casefold() != speaker.casefold()
        what = f"{'somebody else' if is_other else 'a person'} said {quoted(event.message, QUOTE_KEPT)}."
        what += " It has nothing to do with them." if is_other else ""
    return f"Something from before still lingers, {ago(moment.time, now.time)}: {what}"


def _of_change(earlier: Sequence[Moment], now: Situation) -> _Reason | None:
    """Name the last thing that changed around the plant, which the body still feels when a person speaks right after it."""
    recent = [one for one in earlier if one.situation.event.kind in _STIRRING and now.time - one.time <= RECENT_CHANGE]
    return _Reason(_lingers(recent[-1], now), 0.0, stirs=True) if recent else None


def _of_memories(appraisal: Appraisal | None, recalled: Sequence[RecalledMemory], now: datetime) -> list[_Reason]:
    if appraisal is None or appraisal.recalled is None or not recalled or appraisal.recalled_share >= 1:
        return []
    share, past = appraisal.recalled_share, appraisal.recalled.pleasure
    alone = (appraisal.feeling.pleasure - share * past) / (1 - share)
    added = share * (past - alone)
    if abs(added) < NOTICEABLE / 2:
        return []
    most = max(recalled, key=lambda one: one.score * one.strength).memory
    came, effect = f"A memory that came back, {ago(most.time, now)},", f"makes it a little {'lighter' if added > 0 else 'heavier'}"
    if past * added < 0:  # a bad memory is no comfort, it only was not as bad as now; a good one likewise
        return [_Reason(f"{came} was less {'unpleasant' if past < 0 else 'pleasant'} than now, which {effect}.", added)]
    return [_Reason(f"{came} {effect}.", added)]


def _of_mood(before: MoodState, settings: Settings) -> list[_Reason]:
    pull = before.mood.pleasure - settings.temperament.pleasure
    if abs(pull) < NOTICEABLE:
        return []
    return [_Reason(f"A {'good' if pull > 0 else 'low'} mood has built up and passes only slowly.", pull)]


def _of_talk(stirred: Pad | None, *, is_theirs: bool, told_trouble: bool) -> list[_Reason]:
    """Name the company of people as a reason, without saying whose words it was.

    Somebody who told of trouble is not told that what weighs has nothing to do with them, because part of it does.
    """
    if stirred is None or abs(stirred.pleasure) < NOTICEABLE:
        return []
    is_lively = stirred.arousal >= STIRRED
    if not is_theirs:
        what = "is still pleasant to it" if stirred.pleasure > 0 else "has not quite passed yet"
        whose = "" if told_trouble and stirred.pleasure < 0 else ", which has nothing to do with them,"
        return [_Reason(f"Something from earlier{whose} {what}.", stirred.pleasure, stirs=is_lively)]
    if stirred.pleasure > 0:
        return [_Reason("Talking with them is fun." if is_lively else "Talking with them does it good.", stirred.pleasure, stirs=is_lively)]
    return [_Reason("Something they said stings or weighs on it.", stirred.pleasure, stirs=is_lively)]


def _of_concern(worst: float, theirs: float) -> list[_Reason]:
    """Name what whoever speaks goes through. When that of somebody else is worse, only that there is something, never whose it is."""
    if theirs == 0:
        text = "Something from earlier, which has nothing to do with them, weighs on it."
        return [_Reason(text, worst)] if worst <= -NOTICEABLE else []
    found = []
    if theirs <= -NOTICEABLE:
        found.append(_Reason("What they are going through matters to it. It is nothing that they did to it.", theirs))
    if worst <= -NOTICEABLE and (not found or theirs - worst >= NOTICEABLE):
        found.append(_Reason(f"Something {'else ' if found else ''}from earlier weighs on it{' too' if found else ''}.", worst - theirs))
    return found


def _side_of(kind: EventKind) -> float:
    return 1.0 if kind in _GOOD else -1.0 if kind == EventKind.NEED_UNMET else 0.0


def _known(body: BodyState | None) -> list[NeedState]:
    return [state for state in body.needs if state.reliable and state.comfort is not None] if body else []


def _is_off(state: NeedState) -> bool:
    return state.comfort is not None and state.comfort < MET


def _need_in_words(state: NeedState) -> str:
    text = _OFF[state.need][state.side == "too_much"].format("a little " if (state.comfort or 0.0) >= A_LITTLE else "")
    lasted = f", for about {span(60 * state.unmet_hours)} now" if state.unmet_hours >= 1 else ""
    if state.need == Need.CALM:
        return f"{text}{lasted}."  # taps only fade, so "getting worse" would make a single touch go on
    trend = {"improving": ", and getting better", "worsening": ", and getting worse", "steady": ""}[state.trend]
    return f"{text}{lasted}{trend}."


def _total(mood: MoodState, axis: Literal["pleasure", "arousal"]) -> float:
    return float(getattr(mood.mood, axis) + getattr(mood.emotion, axis))
