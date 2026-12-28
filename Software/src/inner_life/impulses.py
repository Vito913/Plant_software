"""What words stir up, and what that makes the plant want to do. Formulas and sources: MATH.md, 9j.

A feeling shows in what somebody does, not in its name. So in a talk the language model is not told "slightly happy", but what
the plant wants to do with the words it just heard: tease back, dig deeper, let it go. The feeling and its causes stay in the
private state, for when somebody asks how it is. All of this is worked out by code, so no extra model is asked.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
import re
from types import MappingProxyType
from typing import Final, NamedTuple

from .config import Settings
from .opinions import SORE, cares_about, key_of, soreness, trust_in
from .response import read_prompt
from .types import Heard, LifeState, Opinion, Pad, Talked

# How good or bad words are for it
KINDNESS: Final = 0.5  # only when no judge felt it: see `counted`
FUN: Final = 0.45
INTEREST: Final = 0.3
TEASE_LIKED: Final = 0.35  # from somebody it likes fully
TEASE_DISLIKED: Final = -0.45  # from somebody it does not like at all
FAULT: Final = -0.35  # to hear that its own words were wrong
CLEARLY_GOOD: Final = 0.3
PLEASURE: Final = 0.4  # how far that moves pleasure
# What stirs or quiets it
AROUSAL: Final = {"surprise": 0.2, "fun": 0.12, "interest": 0.08, "tease": 0.1, "offence": 0.25}
DULL_QUIETS: Final = -0.06
SAD_QUIETS: Final = -0.15
# What makes it feel strong or small
REGARD: Final = 0.12
SMALL: Final = -0.25  # after its own fault, or an insult

# The judge gives kind and harsh words a feeling that lasts for hours. The share that it has felt, a talk does not stir up once more
FELT_BY_JUDGE: Final = frozenset({"effect", "offence"})
NOTHING_COUNTED: Final[Mapping[str, float]] = MappingProxyType({})

LOW: Final = -0.12  # pleasure from which it writes shorter and without exclamation marks
HIGH: Final = 0.2
SHORT: Final = "Keep it very short this time: a few words, up to about 6."
PLAIN: Final = "Keep it to one short line, about 6 to 12 words."
LONG: Final = "You have more to say this time: one or two short sentences, up to about 22 words."
NO_CHEER: Final = "No exclamation marks, and do not make it sound nicer than you want to."
WORTH_FUN: Final = 0.4
OPENER: Final = re.compile(r"((?:ha)+h?|oh|hm+|honestly|eerlijk gezegd|ok|okay|oof|well|nou|tja)\b[,.!?…]+\s+", re.IGNORECASE)
OPENERS_KEPT: Final = 4  # last lines of its own
# How likely it asks something back, times what it is otherwise
ASKS_MORE: Final = 1.2
ASKS_LESS: Final = 0.3
CURIOUS: Final = frozenset({"dig in", "stay close", "turn to them"})
CARING: Final = frozenset({"stay close", "make up for it"})
AT_GOODBYE: Final = CARING | {"take it in"}  # nothing that goes on with a talk which they end
CARES_ON: Final = 0.4  # how much it still wants to stay close after neutral words
CARES_HALF_MINUTES: Final = 15.0
CONCERN_PULLS: Final = 0.55  # how much it still wants that hours later, for the worst trouble
CONCERN_PULLS_HALF_HOURS: Final = 6.0  # that fades by itself besides the concern: being there takes hours, being sad for them longer
TAKES_SERIOUSLY: Final = 0.5  # how much less it takes a mere "ok" lightly then, or lets it go
# Interest, fun or teasing up to which words are nearly empty, and how much more there is in them when they turned to something else
NEARLY_EMPTY: Final = 0.2
SOMETHING_ELSE: Final = 0.1
QUESTION_HOLDS: Final = 0.1  # a question asks for something, however small it is
# How much somebody's trouble depends on whether it likes them: little, because need asks for no merit
CARE_FOR_ANYBODY: Final = 0.8
NOT_CURT: Final = 0.1  # concern for somebody from which it is not very short with them, whatever they talk about now
IN_NEED: Final = 0.9  # trouble that needing help stands for at least
# What it can do once too often in a row. Caring and standing its ground are not among them
WEARS_OFF: Final = frozenset({"dig in", "say your view", "play along", "tease back", "take it lightly", "turn to them"})
ROW_LASTS: Final = timedelta(minutes=30)
MOST_TIRED: Final = 3  # times in a row, from which it does not wear off any more
OPEN_ENDED: Final = re.compile(r"\W*(?:(?:it|that|dat|het) )?(?:(?:all |really )?depends\b|hangt er ?van af\b|ligt eraan\b)", re.IGNORECASE)
TAKE_A_SIDE: Final = "You said lately that it depends. Do not say so again: tell which way you lean, and what decides it for you."
SAD: Final = -0.2  # their mood from which it keeps its own views out


class Impulse(NamedTuple):
    """Something that it wants to do, and how much, from 0 up."""

    name: str
    pull: float


def liking(person: Opinion | None, now: datetime, settings: Settings) -> float:
    """Return how much it likes somebody, 0 to 1; a stranger gets one half."""
    if person is None:
        return 0.5
    trust = trust_in(person, now, settings).expected - settings.openness
    liked = 0.5 + trust + 0.5 * cares_about(person, now, settings) - soreness(person, now, settings)
    return max(0.0, min(1.0, liked))


# ---------- what words stir up ----------


def outcome(heard: Heard, liked: float) -> float:
    """Return how good words are for it, -1 to 1: kindness, fun and something to think about, or the opposite."""
    tease = heard.tease * (liked * TEASE_LIKED + (1 - liked) * TEASE_DISLIKED)
    good = KINDNESS * heard.effect + FUN * heard.fun + INTEREST * heard.interest + tease + FAULT * heard.own_fault
    return max(-1.0, min(1.0, good))


def _without(heard: Heard, counted: Mapping[str, float]) -> Heard:
    return heard.model_copy(update={name: (1 - share) * getattr(heard, name) for name, share in counted.items()}) if counted else heard


def push_of(
    heard: Heard, person: Opinion | None, now: datetime, settings: Settings, *, counted: Mapping[str, float] = NOTHING_COUNTED,
) -> Pad:
    """Return how words move the feeling. `counted` names the scores that a judge has felt already, with the share of each that is left out.

    What is as good as always hardly does, and what is better than expected does most. That somebody is less fun than usual is no
    harm in itself. Part of how the other feels passes over too, the more the plant likes them.
    """
    is_dull = not (heard.fun or heard.interest or heard.tease or heard.surprise or heard.effect or heard.their_mood)
    heard, liked = _without(heard, counted), liking(person, now, settings)
    good, usual = outcome(heard, liked), person.usual if person else 0.0
    if usual < 0 <= good:  # kind words from somebody harsh do more, empty ones still nothing
        usual *= min(1.0, good / CLEARLY_GOOD)
    felt = good - settings.usual_weight * usual
    felt = max(0.0, felt) if good >= 0 else min(good * (1 - settings.usual_weight), felt)
    stirs = sum(weight * getattr(heard, name) for name, weight in AROUSAL.items())
    return Pad.clipped(
        pleasure=PLEASURE * felt + settings.contagion * liked * heard.their_mood,
        arousal=stirs + (DULL_QUIETS if is_dull else 0.0) - SAD_QUIETS * min(0.0, heard.their_mood),
        dominance=REGARD * heard.regard + SMALL * max(heard.own_fault, heard.offence),
    )


def used_to(
    person: Opinion, heard: Heard, liked: float, settings: Settings, *, counted: Mapping[str, float] = NOTHING_COUNTED,
) -> Opinion:
    """Let it get used to how somebody talks with it, in what a talk stirs up."""
    good = outcome(_without(heard, counted), liked)
    return person.model_copy(update={"usual": person.usual + settings.usual_share * (good - person.usual)})


def worry_about(heard: Heard, liked: float) -> float:
    """Return how much their own trouble weighs on it, 0 to 1, or below 0 what share of that goes because they are well again.

    It grows with the square, so that a small grumble stays small. What they blame the plant for, or say to hurt it, is no
    such trouble: those have a feeling of their own. When nobody can tell whether they are upset, there is none either.
    """
    if heard.may_need_help:
        return 0.0
    trouble = max(heard.trouble, IN_NEED * heard.needs_help)
    if not trouble:
        return -max(0.0, heard.their_mood) ** 2
    return trouble**2 * (1 - max(heard.offence, heard.own_fault)) * (CARE_FOR_ANYBODY + (1 - CARE_FOR_ANYBODY) * liked)


# ---------- what it wants to do ----------


def turned_away(heard: Heard, *, is_asked: bool) -> float:
    """Return how far words of somebody in trouble went on to something else, 0 to 1. Nearly empty words did not."""
    holds = max(heard.interest, heard.fun, heard.tease) + QUESTION_HOLDS * is_asked
    is_about_it = min(1.0, 2 * max(heard.trouble, -heard.their_mood, 0.0))
    return (1 - is_about_it) * max(0.0, min(1.0, (holds - NEARLY_EMPTY) / SOMETHING_ELSE))


def impulses(
    heard: Heard, feeling: Pad, person: Opinion | None, state: LifeState, now: datetime, settings: Settings, *, rested: float = 1.0,
    is_asked: bool = False, tells_own: bool = False,
) -> tuple[Impulse, ...]:
    """Work out what it wants to do with words, strongest first: one impulse, or two when they are about as strong.

    Somebody in trouble comes before its own mood, and so does what it did wrong. When nobody can tell whether they are upset or
    joking there is none, because `talking` has directions of its own for that. `is_asked` is for a question: who asks wants its
    view first, and digging into the question instead sounds like dodging it. `tells_own` is for words about their own life or
    doings, which are not there to be judged.
    """
    if heard.needs_help:
        return (Impulse("stay close", 1.0),)
    if heard.may_need_help:
        return ()
    if heard.asks_how_it_is and not heard.own_fault:
        return (Impulse("say how it is", 1.0),)
    liked, good, low = liking(person, now, settings), max(0.0, feeling.pleasure), max(0.0, -feeling.pleasure)
    stirred, drained = max(0.0, feeling.arousal), max(0.0, -feeling.arousal)
    sore, tired = soreness(person, now, settings), 1 - rested
    is_nice = max(0.0, heard.effect)
    pulls = {
        "stay close": 1.4 * max(max(0.0, -heard.their_mood) * (0.5 + 0.5 * liked), worry_about(heard, liked)),
        "make up for it": 1.5 * heard.own_fault,
        "tease back": heard.tease * (0.35 + 0.6 * liked + 0.3 * good + 0.2 * stirred - 0.6 * low),
        "play along": heard.fun * (0.55 + 0.4 * good + 0.2 * stirred - 0.6 * low),
        "dig in": heard.interest * (0.5 + 0.4 * stirred + 0.1 * liked - 0.4 * low),
        "say your view": 0.08 + 0.45 * heard.interest * (0.6 + 0.4 * good) + 0.15 * max(0.0, feeling.dominance) - 0.3 * low
        + (settings.impulse_asked if is_asked else -settings.impulse_unasked),
        # Not everything needs a verdict: a small question gets a small answer
        "take it lightly": 0.34 - 0.4 * heard.interest - 0.2 * heard.tease + 0.06 * is_asked - 0.5 * heard.offence,
        "turn to them": (0.22 + 0.4 * heard.interest) * tells_own * (0.5 + 0.5 * liked) * (1 - heard.offence),
        "push back": 1.1 * heard.offence + 0.6 * max(0.0, -heard.regard) + 0.6 * heard.tease * (1 - liked) + 0.3 * low * stirred,
        "be glad with them": 0.75 * max(0.0, heard.their_mood) * (0.3 + 0.7 * liked),
        "take it in": 0.9 * is_nice * (0.4 + 0.6 * liked) if heard.effect >= 0.3 else 0.0,  # a greeting is no compliment
        # A joke or a plain question from somebody who said something small is not met with it
        "keep your distance": 0.9 * sore * (sore >= SORE) * (1 - 0.5 * heard.fun) + 0.5 * heard.offence * low,
        "let it go": 0.2 + 0.5 * low + 0.35 * drained + 0.5 * tired - 0.25 * max(heard.interest, heard.fun, is_nice),
    }
    goes_on = heard.their_mood <= 0 and not heard.offence and heard.fun < WORTH_FUN
    # It is there for them as long as they are at it or say next to nothing, and goes along when they turn to something else
    stays = goes_on * (1 - turned_away(heard, is_asked=is_asked))
    theirs = stays * _still_pulls(state, now)
    pulls["stay close"] = max(pulls["stay close"], CONCERN_PULLS * theirs)
    pulls["take it lightly"] -= TAKES_SERIOUSLY * theirs
    pulls["let it go"] -= TAKES_SERIOUSLY * theirs
    before = state.talked
    row = _row(before, now) if before.impulse in WEARS_OFF else 0
    if before.impulse in pulls and before.impulse_at and before.impulse_to == key_of(state.talks_with):
        lasted = max(0.0, (now - before.impulse_at) / timedelta(minutes=1))
        if before.impulse == "stay close" and goes_on:  # "yeah" after bad news does not end that
            pulls["stay close"] = max(pulls["stay close"], stays * CARES_ON * 0.5 ** (lasted / CARES_HALF_MINUTES))
        # Others only go on when these words give them something too
        elif pulls[before.impulse] > 0:
            pulls[before.impulse] += settings.impulse_lasts * 0.5 ** (lasted / settings.impulse_half_life_minutes) * (row < 2)
    if row >= 2:
        pulls[before.impulse] *= 1 - settings.impulse_tires * (min(row, MOST_TIRED) - 1)
    found = sorted((Impulse(name, pull) for name, pull in pulls.items() if pull >= settings.impulse_floor), key=lambda one: -one.pull)
    if not found:
        return ()
    near = [one for one in found[1:2] if found[0].pull - one.pull <= settings.impulse_near and not _clash(found[0].name, one.name)]
    return (found[0], *near)


def _still_pulls(state: LifeState, now: datetime) -> float:
    """Return how much what whoever speaks told of their trouble still makes it want to be there for them, 0 to 1."""
    told = state.mood.concerns.get(key_of(state.talks_with), ())
    hours = (max(0.0, (now - one.time) / timedelta(hours=1)) for one in told)
    return max((one.size * 0.5 ** (gone / CONCERN_PULLS_HALF_HOURS) for one, gone in zip(told, hours, strict=True)), default=0.0)


def _row(before: Talked, now: datetime) -> int:
    """Return how many times in a row it wanted the same in the talk that goes on now."""
    return before.impulse_row if before.impulse_at and now - before.impulse_at <= ROW_LASTS else 0


def _clash(first: str, second: str) -> bool:
    """Tell whether two impulses cannot go into one line: warm and cool, or saying more and saying less."""
    cool = {"push back", "keep your distance", "let it go"}
    return (first in cool) != (second in cool)


def with_impulse(state: LifeState, found: tuple[Impulse, ...], now: datetime, heard: Heard | None = None) -> LifeState:
    """Keep what it wanted, because that goes on into the next words.

    Staying close goes on from the last words that gave a reason for it. Otherwise it would keep itself going.
    """
    name, since = found[0].name if found else None, now
    is_to_them = state.talked.impulse_to == key_of(state.talks_with)
    if heard and name == state.talked.impulse == "stay close" and is_to_them and not _is_sad_news(heard):
        since = state.talked.impulse_at or now
    row = (_row(state.talked, now) if name == state.talked.impulse else 0) + 1
    changes = {
        "impulse": name, "impulse_at": since if name else None, "impulse_to": key_of(state.talks_with) if name else "",
        "impulse_row": row if name else 0,
    }
    return state.model_copy(update={"talked": state.talked.model_copy(update=changes)})


def _is_sad_news(heard: Heard) -> bool:
    return heard.needs_help or heard.trouble > 0 or heard.their_mood < 0


def asks_times(found: tuple[Impulse, ...], *, has_just_asked: bool) -> float:
    """Return how much more or less it feels like asking something back than otherwise."""
    return ASKS_MORE if found and found[0].name in CURIOUS and not has_just_asked else ASKS_LESS


# ---------- how it shows ----------


def directions(
    found: tuple[Impulse, ...], feeling: Pad, chance: float, *, with_length: bool = True, earlier: Sequence[str] = (),
    concern: float = 0.0, must_answer: bool = False,
) -> tuple[str, ...]:
    """Put impulses in words for the model, and how much it has to say, without naming a feeling.

    `chance`, from 0 to 1, lets lengths differ from line to line, as they do between people. `with_length` is off when
    something else sets how long the answer is. `earlier` holds its own lines of this talk, so that it does not leave everything open.
    `concern` is how much the trouble of whoever speaks weighs on it. `must_answer` is for a question that wants an answer of its own:
    that comes before what the words make it want, and only after care for somebody who feels bad.
    """
    if not found:
        return (read_prompt("impulses.md", "answer first"),) if must_answer else ()
    wanted = [read_prompt("impulses.md", one.name) for one in found]
    if must_answer and found[0].name in CARING:
        wanted.append(read_prompt("impulses.md", "answer too"))
    elif must_answer:
        wanted.insert(0, read_prompt("impulses.md", "answer first"))
    has_more = found[0].name in {"dig in", "say your view", "make up for it"}
    is_brief = found[0].name in {"let it go", "keep your distance", "take it lightly"}
    short = max(0.05, min(0.85, 0.25 - 0.6 * feeling.pleasure - 0.3 * feeling.arousal + (0.4 if is_brief else 0.0)))
    long = max(0.0, min(1 - short, 0.06 + 0.25 * max(0.0, feeling.pleasure + feeling.arousal) + (0.1 if has_more else 0.0)))
    length = SHORT if chance < short else LONG if chance > 1 - long else PLAIN
    if length == SHORT and (concern >= NOT_CURT or found[0].name in CARING | {"say how it is", "play it down", "keep it from them"}):
        length = PLAIN  # its own mood is no reason to be short with somebody who feels bad
    if length == SHORT and must_answer and found[0].name != "take it lightly":
        length = PLAIN  # an answer needs room for its reason
    is_open = found[0].name in {"dig in", "say your view"} and any(OPEN_ENDED.match(line) for line in earlier[-OPENERS_KEPT:])
    return (
        *wanted, *([TAKE_A_SIDE] if is_open else []), *([length] if with_length else []), *([NO_CHEER] if feeling.pleasure <= LOW else []),
    )


def calmed(text: str, feeling: Pad) -> str:
    """Leave out exclamation marks that do not fit how it feels: all in a low mood, more than one otherwise."""
    if feeling.pleasure <= LOW:
        return re.sub(r"!+", ".", re.sub(r"!+(?=\?)|(?<=\?)!+", "", text))
    first, *rest = re.split(r"!+(?!\?)(?<!\?!)", text)
    if feeling.pleasure >= HIGH or len(rest) < 2:
        return text
    return f"{first}!{'.'.join(rest[:-1])}{'.' if rest[:-1] else ''}{rest[-1]}"


def fresh_start(text: str, earlier: Sequence[str]) -> str:
    """Take off a "ha," or "honestly," with which it began one of its last lines too."""
    if not (found := OPENER.match(text)) or found.end() == len(text):
        return text
    word = _opener(found[1])
    used = {_opener(one[1]) for line in earlier[-OPENERS_KEPT:] if (one := OPENER.match(line))}
    if word not in used:
        return text
    rest = text[found.end() :]
    return rest[0].upper() + rest[1:] if text[0].isupper() else rest


def _opener(word: str) -> str:
    return "ha" if word.lower().startswith("ha") else word.lower()
