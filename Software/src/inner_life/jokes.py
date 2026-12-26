"""Running jokes: what made somebody laugh, and playful lines of theirs that keep coming back. Limits and chances: MATH.md, 9o.

A joke is kept for one person: what they said and what the plant said. Now and then one of them is offered to the model, which may
play on it. That happens only in light talk, when the words are about it or say nothing but hello, and then it rests. A joke at which
nobody laughs rests longer, and is dropped after the second time.
"""

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
import re
from typing import Final, NamedTuple

from .config import Settings
from .knowing import FAULT, JUST_SAID, OWN, about_words, called, gives_away, is_named, shares, subjects, words_of_names
from .opinions import find, is_hurt_by, key_of
from .own_mind import SAD, TOO_GENERAL, TROUBLE_LASTS
from .reasons import ago, quoted, straight
from .talk import GREETING, QUESTION, for_ears_of
from .types import Event, Heard, Joke, LifeState, Moment, Opinion

KEPT: Final = 6  # for each person
MAYBE_KEPT: Final = 3  # playful lines that came up once and may become one
OF_ALL: Final = 200
ANSWERED_WITHIN: Final = timedelta(minutes=10)  # so long words can be a reaction to its line
CAME_BACK_AFTER: Final = timedelta(hours=1)  # sooner it is still the same talk
RESTS: Final = timedelta(hours=20)  # every joke with somebody, after one was offered or the last one was made
RESTS_AFTER_MISS: Final = timedelta(days=4)  # that joke
MISSES: Final = 2  # in a row, after which it is dropped
LASTS: Final = timedelta(days=60)  # without coming up
MAYBE_LASTS: Final = timedelta(days=21)
PLAYFUL: Final = 0.4  # fun or teasing in words
LAUGHED: Final = 0.6  # fun that is a reaction, also without a "haha"
IN_LIGHT_TALK: Final = 0.3
RUDE, UNKIND = 0.2, -0.3
WORDS_KEPT: Final = 6  # that say what it is about
LINE: Final = 160  # characters
LIGHT_IMPULSES: Final = frozenset({"play along", "tease back", "take it lightly"})

SOUND: Final = re.compile(r"\b(?:a?(?:h+a+){2,}h*|(?:h+e+){2,}h*|(?:h+i+){2,}|lo+l|lma+o+|lmfao|rofl)\b|[😂🤣😆😹]+", re.IGNORECASE)
IN_WORDS: Final = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|oh|well|damn|nou|oke|yeah|ja) )*(?:(?:(?:you|u|jij|je) )?(?:got|had|hebt) (?:me|mij)(?: there| daar)?|"
    r"(?:that'?s|that was|thats) (?:a )?(?:good(?: one)?|funny|hilarious)|good one|(?:i'?m|im) (?:dying|crying|dead)|"
    r"(?:die|dat) (?:is|was) (?:een )?(?:goeie|goede|goed|grappig)|goeie|ik (?:ga stuk|lig dubbel))\W*$",
    re.IGNORECASE,
)
NO_LAUGH: Final = re.compile(
    r"\b(?:joking|kidding|jk|relax|grapje|geintje|(?:not|isn'?t|wasn'?t|niet) (?:that |zo )?(?:funny|grappig))\b", re.IGNORECASE,
)
EXCLAIMS: Final = frozenset({"omg", "omfg", "bro", "bruh", "damn", "wow", "man", "nee", "god"})
HELLO: Final = frozenset(
    {"hey", "hoi", "hiya", "heya", "sup", "yoo", "hallo", "folks", "morning", "afternoon", "evening", "avond", "middag", "ochtend"},
)
WEAK: Final = TOO_GENERAL | {"fun", "half", "imo", "joke", "jokes", "grap", "admit"}  # in talk about anything, so no joke is about them
HELLO_MOST: Final = 6  # words
# "That joke" is the last one, unless they say which: "the joke about the sushi" is found by its subject or not at all
THE_JOKE: Final = re.compile(
    r"\b(?:that|this|the|my|our|last|dat|die|deze|de|het|mijn|onze|ons) (?:\w+ )?(?:joke|grap|grapje|mop|geintje)\b"
    r"(?! (?:about|over|of|van|from|with|met)\b)",
    re.IGNORECASE,
)
THE_JOKES: Final = re.compile(
    r"\b(?:the|those|these|my|our|all|de|die|deze|mijn|onze|alle) (?:\w+ )?(?:jokes|grappen|grapjes|moppen|geintjes)\b"
    r"(?! (?:about|over|of|van|from|with|met)\b)",
    re.IGNORECASE,
)
JUST_THAT: Final = re.compile(  # and nothing after it: "forget that I like tea" is about the tea
    r"\b(?:forget|vergeet)(?: about)? (?:that|this|it|dat|dit|het|what (?:i|you|we) (?:just )?said|wat (?:ik|je|jij) (?:net )?zei)"
    r"(?: (?:please|pls|now|ok|okay|alsjeblieft|maar|nu))*\W*(?:$|[.,!?;])",
    re.IGNORECASE,
)


class Offered(NamedTuple):
    """A joke that the model may play on, in words for the prompt."""

    joke: Joke
    text: str


# ---------- when it is light ----------


def is_light(heard: Heard, state: LifeState, now: datetime, settings: Settings, *, is_open: bool = False) -> bool:
    """Tell whether words are fit for jokes: nothing sad, unkind, secret or private in them, nor just before.

    `is_open` is for words that others read too: then nobody of them may have been in trouble just before.
    """
    key = key_of(state.talks_with)
    is_grave = (
        heard.needs_help or heard.may_need_help or heard.leaves or heard.is_secret or heard.is_private or heard.asks_to_forget
        or heard.problem is not None or heard.apology > 0 or heard.own_fault >= FAULT
        or heard.offence >= RUDE or heard.effect <= UNKIND or heard.their_mood <= SAD
    )
    is_after_trouble = any(now - time <= TROUBLE_LASTS for who, time in state.talked.trouble.items() if is_open or who == key)
    return not (is_grave or is_after_trouble or is_hurt_by(find(state.opinions, state.talks_with), now, settings))


def laughs(message: str) -> bool:
    """Tell whether somebody laughs at what was said just before, and not at their own words: "haha" comes first then."""
    text = straight(message)
    if NO_LAUGH.search(text):
        return False
    found = SOUND.search(text)
    return IN_WORDS.search(text) is not None or (found is not None and not subjects(text[: found.start()]) - EXCLAIMS)


def _about(text: str, names: frozenset[str] = frozenset()) -> tuple[str, ...]:
    """Return the words that say what a joke is about, in the order in which they come."""
    plain = straight(SOUND.sub(" ", text)).casefold().replace("'", "")
    words = frozenset(word for word in subjects(plain, names) - WEAK if not word.isdigit())
    return tuple(sorted(words - OWN or words, key=lambda word: (plain.find(word), word))[:WORDS_KEPT])


def _names(state: LifeState, name: str | None) -> frozenset[str]:
    return words_of_names(state.opinions) | (about_words(name) if name else frozenset())


# ---------- what may be told to whom ----------


def _is_fit(theirs: str, mine: str, who: str, people: Iterable[Opinion], names: frozenset[str], *, to_others: bool = False) -> bool:
    """Tell whether a joke tells nothing that is a secret or of the life of somebody else, and makes fun of nobody else by name."""
    text = f"{theirs} . {mine}"
    for one in people:
        if one.kind != "person" or key_of(one.name) == key_of(None):
            continue
        if key_of(one.name) == key_of(who) and not to_others:
            if any(fact.is_secret and shares(about_words(fact.text) - names, text) for fact in one.known):
                return False
        elif gives_away(text, one, names, is_to_them=key_of(one.name) == key_of(who)) or (
            key_of(one.name) != key_of(who) and is_named(text, called(one.name))
        ):
            return False
    return True


def _may_hear(joke: Joke, who: str | None, state: LifeState, names: frozenset[str], *, is_open: bool) -> bool:
    """Tell whether somebody may hear a joke. One from between two stays there, and others hear it only where they were with it."""
    if is_open and not joke.is_open:
        return False
    is_theirs = key_of(joke.who) == key_of(who)
    if not is_theirs and not (is_open and key_of(who) in joke.there and not joke.is_personal):
        return False
    return _is_fit(joke.theirs, joke.mine, joke.who, state.opinions, names, to_others=not is_theirs)


# ---------- offering one ----------


def _settled(jokes: Iterable[Joke], now: datetime) -> list[Joke]:
    """Return the jokes that are still alive. One that got no reaction in time was no success."""
    kept = []
    for one in jokes:
        if one.awaits and one.told and now - one.told > ANSWERED_WITHIN:
            one = _missed(one)  # noqa: PLW2901 - the same joke, after its silence
        lasts = LASTS if _is_joke(one) else MAYBE_LASTS
        if one.misses < MISSES and now - max(one.last, one.told or one.last) <= lasts:
            kept.append(one)
    return kept


def _missed(joke: Joke) -> Joke:
    return joke.model_copy(update={"awaits": False, "misses": joke.misses + 1})


def _is_joke(one: Joke) -> bool:
    return one.laughs > 0 or one.came_back > 1


def _strength(one: Joke) -> int:
    return one.laughs + one.came_back - one.misses


def _is_rested(one: Joke, now: datetime) -> bool:
    since = max(one.last, one.told or one.last)
    return now - since >= (RESTS_AFTER_MISS if one.misses else RESTS)


def is_hello(message: str, names: frozenset[str] = frozenset()) -> bool:
    """Tell whether words are no more than a greeting, so that they have no subject from which a joke would lead away."""
    rest = GREETING.sub("", straight(message))
    is_short = len(message.split()) <= HELLO_MOST and "?" not in message
    return is_short and not QUESTION.match(rest) and not subjects(rest, names) - HELLO


def offered(
    state: LifeState, event: Event, heard: Heard, now: datetime, settings: Settings, *, chance: Callable[[], float], impulse: str | None,
    is_first: bool, is_open: bool, name: str | None = None,
) -> Offered | None:
    """Return a joke that fits now, if chance has it, None otherwise.

    Args:
        state: Holds the jokes, and the talk so far
        event: What they say
        heard: What that means
        now: The present
        settings: Holds the limit from which it is hurt by somebody
        chance: Tells whether there is one now, as a number below 1 times `joke_chance`; asked only when something fits
        impulse: What it wants most to do with the words
        is_first: These are the first words of a talk
        is_open: Others read the answer too
        name: What the plant is called
    """
    who, message = state.talks_with, event.message or ""
    if not state.jokes or key_of(who) == key_of(None) or not is_light(heard, state, now, settings, is_open=is_open) or event.seen:
        return None
    names = _names(state, name)
    told = [one for one in _settled(state.jokes, now) if _may_hear(one, who, state, names, is_open=is_open) and _is_joke(one)]
    if any(one.told and now - one.told < RESTS for one in told):
        return None
    is_playful = max(heard.fun, heard.tease) >= IN_LIGHT_TALK or impulse in LIGHT_IMPULSES
    rested = [one for one in told if _is_rested(one, now)]
    fitting = [one for one in rested if is_playful and shares(one.about, message)]
    if not fitting and is_first and is_hello(message, names):
        # What touches on their own life they have to bring up themselves where others read along
        fitting = [one for one in rested if key_of(one.who) == key_of(who) and not (is_open and one.is_personal)]
    if not fitting or chance() >= settings.joke_chance:
        return None
    joke = max(fitting, key=lambda one: (_strength(one), -(one.told or one.time).timestamp()))
    return Offered(joke, _in_words(joke, now, is_theirs=key_of(joke.who) == key_of(who)))


def _in_words(joke: Joke, now: datetime, *, is_theirs: bool) -> str:
    whose = "you two laugh" if is_theirs else f"you and {joke.who} laugh, and whoever speaks now was there"
    said = f"{'they' if is_theirs else joke.who} said {quoted(joke.theirs, LINE)}"
    answer = f" and you said {quoted(joke.mine, LINE)}" if joke.mine else ""
    return (
        f"Something about which {whose}, {ago(joke.time, now)}: {said}{answer}. "
        "You may play on it if it fits, in a new way, and never explain it."
    )


# ---------- keeping them ----------


def after_words(state: LifeState, message: str, heard: Heard, now: datetime) -> LifeState:
    """Drop jokes of whoever speaks that they call a secret, just after it or later on. What they want forgotten: `forgetting`."""
    if not state.jokes or not heard.is_secret:
        return state
    gone = {*_just_had(state.jokes, state.talks_with, now), *meant(state.jokes, state.talks_with, message, now)}
    return state.model_copy(update={"jokes": tuple(one for one in state.jokes if one not in gone)}) if gone else state


def _just_had(jokes: Iterable[Joke], who: str | None, now: datetime) -> list[Joke]:
    return [
        one for one in jokes
        if key_of(one.who) == key_of(who) and any(timedelta(0) <= now - time <= JUST_SAID for time in (one.time, one.last))
    ]


def meant(jokes: Iterable[Joke], who: str | None, message: str, now: datetime) -> tuple[Joke, ...]:
    """Return the jokes of somebody that they mean when they want one forgotten or kept secret.

    Those are the ones about which their words are, else the last one for "that joke", and what they just had for "forget that".
    """
    own, text = [one for one in jokes if key_of(one.who) == key_of(who)], straight(message)
    if about := [one for one in own if shares(one.about, message)]:
        return tuple(about)
    if THE_JOKES.search(text):
        return tuple(own)
    if own and THE_JOKE.search(text):
        return (max(own, key=lambda one: one.last),)
    return tuple(_just_had(own, who, now)) if JUST_THAT.search(text) else ()


def after_answer(
    state: LifeState, event: Event, heard: Heard, answer: str | None, now: datetime, settings: Settings, *,
    told: Offered | None, moment_at: Callable[[datetime], Moment | None], is_open: bool, name: str | None = None,
) -> LifeState:
    """Take in how somebody took its last line, and whether their own words are a joke that comes back.

    Args:
        state: Holds the talk up to these words, without them
        event: What they say
        heard: What that means
        answer: What the plant says to it
        now: The present
        settings: Holds the limit from which it is hurt by somebody
        told: The joke that the model could play on in that answer
        moment_at: Finds the moment of an earlier line
        is_open: Others read along
        name: What the plant is called
    """
    names, who, message = _names(state, name), state.talks_with, event.message or ""
    if key_of(who) == key_of(None) or who is None:
        return state
    jokes, light = _settled(state.jokes, now), is_light(heard, state, now, settings, is_open=is_open)
    words, talk = _about(message, names), for_ears_of(who, state.talk)
    line = talk[-1] if talk and talk[-1].speaker == "plant" and now - talk[-1].time <= ANSWERED_WITHIN else None
    is_reaction = not words or (line is not None and shares(words, line.text))
    has_laughed = light and line is not None and (laughs(message) or (heard.fun >= LAUGHED and is_reaction))
    is_playful = light and max(heard.fun, heard.tease) >= PLAYFUL
    jokes, was_told = _after_reaction(
        jokes, line.time if line else None, who, now, has_laughed=has_laughed, is_playful=is_playful, is_light=light,
    )
    if light and not event.seen and not was_told:
        new = None
        if has_laughed and line and key_of(line.who) == key_of(who) and not line.is_overheard:
            new = _laughed_at(line.text, line.time, moment_at(line.time), who, names)
        elif is_playful and words and answer:
            is_own = heard.is_personal or bool(heard.facts)
            new = Joke(who=who, theirs=message, mine=answer, about=words, time=now, last=now, came_back=1, is_personal=is_own)
        if new and _is_fit(new.theirs, new.mine, who, state.opinions, names):
            # It stays where the words were said, wherever they laugh. Who was with it can only be told of lines there
            is_from_there = is_open if new.time == now else line is not None and line.is_open
            there = {key_of(one.who) for one in state.talk if one.speaker == "person" and one.who and one.is_open} - {key_of(who)}
            new = new.model_copy(update={
                "last": now, "is_open": is_from_there, "there": tuple(sorted(there)) if is_from_there else (),
            })
            jokes = _with(jokes, new, words)
    if told and answer:
        jokes = [_offered_now(one, answer, now) if (one.who, one.time) == (told.joke.who, told.joke.time) else one for one in jokes]
    kept = tuple(jokes)
    return state if kept == state.jokes else state.model_copy(update={"jokes": kept})


def _laughed_at(mine: str, time: datetime, before: Moment | None, who: str, names: frozenset[str]) -> Joke | None:
    """Return the exchange at which somebody laughs as a joke, None when that itself was sad, unkind or a secret."""
    if before is None or before.heard is None or not before.situation.event.message or before.situation.event.seen:
        return None
    heard, theirs = before.heard, before.situation.event.message
    is_grave = (
        heard.needs_help or heard.may_need_help or heard.is_secret or heard.is_private or heard.asks_to_forget or heard.leaves
        or heard.offence >= RUDE or heard.own_fault >= FAULT or heard.effect <= UNKIND or heard.their_mood <= SAD
    )
    about = _about(theirs, names) or _about(mine, names)
    if is_grave or not heard.is_for_plant or not about or key_of(before.situation.event.who) != key_of(who):
        return None
    return Joke(who=who, theirs=theirs, mine=mine, about=about, time=time, last=time, laughs=1,
                is_personal=heard.is_personal or bool(heard.facts))


def _after_reaction(
    jokes: Sequence[Joke], line: datetime | None, who: str, now: datetime, *, has_laughed: bool, is_playful: bool, is_light: bool,
) -> tuple[list[Joke], bool]:
    """Take in how a joke was taken that it just brought back; return whether these words were about one."""
    kept, was_told = [], False
    for one in jokes:
        if not (one.awaits and one.told == line):
            kept.append(one)
        elif has_laughed or (is_playful and key_of(one.who) == key_of(who)):
            was_told = True
            kept.append(one.model_copy(update={"awaits": False, "misses": 0, "laughs": one.laughs + 1, "last": now}))
        elif key_of(one.who) != key_of(who):
            kept.append(one)  # it was for somebody else, who may still laugh
        else:
            was_told = True
            missed = _missed(one)
            if is_light and missed.misses < MISSES:
                kept.append(missed)
    return kept, was_told


def _with(jokes: Sequence[Joke], new: Joke, words: Sequence[str]) -> list[Joke]:
    """Add a joke, or let the one about the same come back stronger; the weakest and oldest make room."""
    own = [one for one in jokes if key_of(one.who) == key_of(new.who)]
    # Laughing at the same exchange, or a line about the same
    known = max((one for one in own if one.time == new.time or shares(one.about, " ".join(new.about))), key=_strength, default=None)
    if known:
        came_back = known.came_back + (new.came_back if new.last - known.last >= CAME_BACK_AFTER else 0)
        narrowed = tuple(word for word in known.about if shares((word,), " ".join(words or new.about)))
        after = known.model_copy(update={
            "laughs": known.laughs + new.laughs, "came_back": came_back, "last": new.last, "about": narrowed or known.about,
            "is_personal": known.is_personal or new.is_personal,
        })
        return [after if one is known else one for one in jokes]
    left = [one for one in jokes if key_of(one.who) != key_of(new.who)]
    for is_joke, most in ((True, KEPT), (False, MAYBE_KEPT)):
        those = [one for one in (*own, new) if _is_joke(one) is is_joke]
        left += sorted(those, key=lambda one: (_strength(one), one.last))[max(0, len(those) - most) :]
    return sorted(left, key=lambda one: one.last)[-OF_ALL:]


def _offered_now(joke: Joke, answer: str, now: datetime) -> Joke:
    """Keep that the model was given a joke, and whether it played on it. Either way it rests now."""
    is_used = shares(joke.about, answer)
    return joke.model_copy(update={"told": now, "awaits": is_used, "used": joke.used + is_used})


# ---------- forgetting ----------


def without(jokes: Sequence[Joke], is_gone: Callable[[str, Sequence[datetime], str], bool]) -> tuple[Joke, ...]:
    """Return the jokes without what somebody wants forgotten. `is_gone` tells that of a name, the times of the words, and the words."""
    return tuple(
        one for one in jokes if not is_gone(one.who, (one.time, one.last), " . ".join((one.theirs, one.mine, *one.about)))
    )
