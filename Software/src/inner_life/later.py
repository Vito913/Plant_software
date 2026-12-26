"""Coming back later to what a talk left open: one short line, some time after it went quiet. Limits and chances: MATH.md, 9n.

While somebody talks, the last thing that stays open with them is kept. When they have been quiet for a while, chance decides whether
the plant means to come back to it, and when. At that time it wakes up in its own time and is told what it may come back to. It still
chooses itself, and every limit on writing unasked holds. When they speak again, or something else is in the way, it is let go of.
"""

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
import re
from typing import Final, Literal

from .config import Settings
from .impulses import Impulse
from .knowing import is_due, shares, subjects, words_of_names
from .opinions import FRESH, find, is_hurt_by, key_of
from .own_mind import SAD, TROUBLE_LASTS
from .reasons import ago, quoted, straight
from .response import may_reach_out
from .talking import NOD_REASON, Dice, waiting
from .types import Event, Heard, Later, LeftOpen, LifeState, Opinion, Reply

QUIET_FOR: Final = timedelta(minutes=20)  # after their last words, before it decides
STAYS: Final = timedelta(hours=1)  # so long after its time it can still come back to it
NOT_BESIDE: Final = timedelta(minutes=10)  # after anybody's words it does not come in between with something else
ONCE_IN: Final = timedelta(days=1)  # for each person
TROUBLE_RESTS: Final = timedelta(hours=3)
GOES_ON: Final = timedelta(minutes=15)  # so long a "thanks" leaves open what they told just before
SMALL: Final = 5  # words
# "Thanks", "haha ok" and "👍" leave what they told before as it was; any other short line can close it
NODS: Final = frozenset(
    """
    thanks thank thx ty you so very much ok okay k oké oke yes yeah yep yup ya ja jep haha hahaha hehe lol cool nice sweet great true right
    aw aww dank dankje bedankt je jij u wel leuk fijn mooi top prima mm mhm hm
    """.split(),  # noqa: SIM905
)
AGAINST: Final = frozenset("👎🛑✋🤐🤫")
# "All done now" settles what they told, and is nothing to come back to itself
SETTLED: Final = re.compile(r"\b(?:done|solved|sorted|settled|fixed|over with|opgelost|geregeld|klaar)\b", re.IGNORECASE)
TELLS_FROM: Final = 0.4  # interest of what they tell about their own life
GRIPS_FROM: Final = 0.6  # interest of what it wanted to go into
QUOTED: Final = 200  # characters
GRIPS: Final = frozenset({"dig in", "turn to them"})
OF_THEM: Final = frozenset({"turn to them", "be glad with them"})
WOKE: Final = "Something was left open in a talk earlier today."
SAID_IT: Final = "you came back to them already, and one line is enough"
MAY_COME_BACK: Final = (
    "Left open in a talk. You may come back to it now, once, with one short line about just that, said to them by name in `to`. "
    "Or let it go:"
)
WHY: Final[dict[str, str]] = {
    "told": "They told you of something going on with them.",
    "sign": "You gave them only a sign.",
    "gripped": "It held you, and you did not answer.",
}
# Whoever says so, or closes the subject, is left alone for a day
ASKS_FOR_REST: Final = re.compile(
    r"\b(?:leave (?:me|us) (?:alone|be)|(?:be|keep|stay) quiet|shut up|stop (?:writing|messaging|asking|talking|bothering|it)|"
    r"don'?t (?:write|message|bother)|not now|(?:need|want|get|going to|some) (?:some |a |to )?(?:rest|sleep|nap|bed|peace)|"
    r"laat (?:me|mij|ons) (?:met rust|alleen)|met rust|wees stil|hou (?:je mond|op)|stop met|niet nu|"
    r"(?:ga|wil|moet) (?:nu |even |zo )?(?:slapen|rusten|naar bed)|"
    r"drop (?:it|that|this|the (?:subject|topic))|never ?mind|"
    r"(?<!n't )(?<!not )(?<!never )forget (?:it|this|that|about (?:it|this|that)|what i|i (?:said|asked|told|mentioned))|"
    r"(?:not|stop|never|\w+n'?t(?: (?:want|wanna|need)(?: to)?)?) (?:talk(?:ing)?|speak|discuss) (?:about|it|this|that)|change the subject|"
    r"laat (?:het )?maar(?! (?:weten|horen|zien))|vergeet (?:het|dat|maar)|hou (?:er)?over op|hou daar(?:over)? (?:over )?(?:mee )?op|"
    r"ander onderwerp|(?:er|hier|daar)(?:over)?\b[^.?!]{0,20}\bniet\b[^.?!]{0,12}\b(?:praten|hebben)|niet meer over (?:praten|hebben))\b",
    re.IGNORECASE,
)


def _of(state: LifeState, left_open: Sequence[LeftOpen], rests: dict[str, datetime] | None = None) -> LifeState:
    kept = Later(left_open=tuple(left_open), rests=state.later.rests if rests is None else rests)
    return state if kept == state.later else state.model_copy(update={"later": kept})


def _resting(state: LifeState, name: str | None, now: datetime) -> dict[str, datetime]:
    """Return who is not come back to for a day, with one more name."""
    return {key: time for key, time in state.later.rests.items() if now - time < ONCE_IN} | {key_of(name): now}


def _is_grave(heard: Heard) -> bool:
    """Tell whether words are no occasion to come back to by itself: trouble, hurt, a secret, a goodbye, or a wish to forget."""
    return (
        heard.needs_help or heard.may_need_help or heard.is_secret or heard.is_private or heard.leaves or heard.asks_to_forget
        or heard.their_mood <= SAD or heard.offence > 0 or heard.own_fault > 0 or heard.apology > 0 or heard.problem is not None
    )


# ---------- while somebody talks ----------


def _is_nod(message: str, name: str | None) -> bool:
    """Tell whether words are only thanks, a laugh, a yes or a sign, perhaps with the name of the plant."""
    words = re.findall(r"[^\W_]+", message.casefold())
    known = NODS.union(re.findall(r"[^\W_]+", (name or "").casefold()))
    is_nod = all(word in known or re.fullmatch(r"(?:a?ha|he|hi){2,}h?", word) for word in words)
    return is_nod and len(words) <= SMALL and "?" not in message and not AGAINST.intersection(message)


def after_words(state: LifeState, message: str, heard: Heard, now: datetime, *, name: str | None = None) -> LifeState:
    """Let go of what was open with whoever just spoke. Only a "thanks" or a nod keeps open what they told just before.

    `name` is what people call the plant.
    """
    if not state.later.left_open and not ASKS_FOR_REST.search(straight(message)):
        return state
    key = key_of(state.talks_with)
    is_grave, wants_rest = _is_grave(heard), ASKS_FOR_REST.search(straight(message)) is not None
    is_small = _is_nod(message, name) and not is_grave and not wants_rest

    def stays(one: LeftOpen) -> bool:
        if key_of(one.who) != key and key != key_of(None):  # somebody without a name can be anybody
            return True
        return is_small and heard.is_for_plant and one.at is None and one.why == "told" and now - one.last <= GOES_ON

    left = [
        one.model_copy(update={"last": now}) if key_of(one.who) == key else one for one in state.later.left_open if stays(one)
    ]
    return _of(state, left, _resting(state, state.talks_with, now) if wants_rest else None)


def after_answer(
    state: LifeState, event: Event, heard: Heard, wants: Sequence[Impulse], reply: Reply | None, now: datetime, settings: Settings, *,
    is_open: bool,
) -> LifeState:
    """Keep what these words leave open, if they do. `is_open` tells that others could read them too."""
    why = _why_open(event, heard, wants, reply)
    name = state.talks_with
    person = find(state.opinions, name)
    if why is None or person is None or key_of(name) == key_of(None) or ASKS_FOR_REST.search(straight(event.message or "")):
        return state
    if heard.is_personal and not heard.facts and not is_open:
        return state  # nothing would stop the plant from passing it on
    if not _is_free(state, person, event.message or "", now, settings):
        return state
    new = LeftOpen(who=person.name, what=" ".join((event.message or "").split())[:QUOTED], why=why, time=now, last=now, is_open=is_open)
    return _of(state, [*(one for one in state.later.left_open if key_of(one.who) != key_of(name)), new])


def _why_open(event: Event, heard: Heard, wants: Sequence[Impulse], reply: Reply | None) -> Literal["told", "sign", "gripped"] | None:
    message, names = event.message or "", [one.name for one in wants]
    if _is_grave(heard) or not heard.is_for_plant or reply is None or event.seen or not subjects(message):
        return None
    if SETTLED.search(message) and len(message.split()) <= SMALL:
        return None
    if any(one.due_hours is not None for one in heard.facts):
        return None  # it asks about that when it is due, see `knowing`
    if heard.interest >= TELLS_FROM and (heard.facts or OF_THEM.intersection(names)) and (reply.text or reply.reason == NOD_REASON):
        return "told"
    if reply.reason == NOD_REASON:
        return "sign"
    is_unanswered = reply.text is None and reply.kind is None  # not because it was hurt or wanted quiet
    return "gripped" if is_unanswered and heard.interest >= GRIPS_FROM and GRIPS.intersection(names[:1]) else None


def _is_free(state: LifeState, person: Opinion, message: str, now: datetime, settings: Settings) -> bool:
    """Tell whether nothing graver stands between them, and nothing else brings it back to them already."""
    trouble = [*person.helped, *(time for who, time in state.talked.trouble.items() if who == key_of(person.name))]
    words = subjects(message, words_of_names(state.opinions))
    return not (
        any(now - time < TROUBLE_RESTS for time in trouble)
        or any(now - time <= FRESH for time in person.helped)  # it looks after them by itself, see `talking.may_write`
        or key_of(person.name) in state.left
        or is_hurt_by(person, now, settings)
        or any(is_due(one, now) for one in person.known)
        or any((one.is_secret or one.due) and shares(words, one.text) for one in person.known)
        or any(key_of(line.who) == key_of(person.name) for line in waiting(state, now))
    )


# ---------- when it has gone quiet ----------


def planned(state: LifeState, now: datetime, *, dice: Dice, settings: Settings, is_night: Callable[[datetime], bool]) -> LifeState:
    """Decide about whatever has been quiet for long enough whether it comes back to it, and drop what is too old.

    Everything is decided once. There is one plan at a time, and at most one for each person in a day. Nothing is planned
    before it had any time of its own, because without that it could never come back.
    """
    later = state.later
    if not later.left_open:
        return state
    kept, has_plan = [], any(one.at for one in later.left_open)
    for one in later.left_open:
        if one.last > now or (one.at and now > one.at + STAYS):
            continue
        if one.at or now - one.last < QUIET_FOR:
            kept.append(one)
            continue
        occasion, rested = f"{key_of(one.who)} {one.time.isoformat()}", later.rests.get(key_of(one.who))
        may = state.last_turn is not None and not has_plan and (rested is None or now - rested >= ONCE_IN)
        if not may or dice(f"come back {occasion}") >= settings.come_back_chance:
            continue
        least, most = timedelta(minutes=settings.come_back_after_minutes), timedelta(hours=settings.come_back_within_hours)
        at = one.last + least + max(timedelta(), most - least) * dice(f"come back when {occasion}")
        if now <= at + STAYS and not is_night(at):
            kept.append(one.model_copy(update={"at": at}))
            has_plan = True
    return _of(state, kept)


def due(
    state: LifeState, now: datetime, *, settings: Settings, is_night: bool, in_channel: bool, may_write: Callable[[str], bool],
) -> LeftOpen | None:
    """Return what it may come back to now, None when there is nothing or something is in the way.

    `in_channel` is for unasked words that others can read: then only what was said there comes back.
    `may_write` tells of a name whether it feels like writing to them.
    """
    one = next((one for one in state.later.left_open if one.at and one.at <= now <= one.at + STAYS), None)
    person = find(state.opinions, one.who) if one else None
    if one is None or person is None or (in_channel and not one.is_open):
        return None
    lately = any(line.speaker == "person" and now - line.time < NOT_BESIDE for line in state.talk)
    in_trouble = any(now - time <= TROUBLE_LASTS for time in state.talked.trouble.values())
    if is_night or lately or in_trouble or state.unanswered or not _is_free(state, person, one.what, now, settings):
        return None  # what it said since they spoke is not answered, so it adds nothing to that
    if not may_reach_out(state, now, is_night=is_night, settings=settings, to_somebody_else=True)[0]:
        return None
    return one if may_write(one.who) else None


def woken(state: LifeState, now: datetime) -> LifeState:
    """Wake it for what it may come back to."""
    if state.wakes_at is not None and state.wakes_at <= now:
        return state
    return state.model_copy(update={"wakes_at": now, "wakes_because": WOKE})


def after_turn(state: LifeState, told: LeftOpen | None, now: datetime) -> LifeState:
    """Let go of what it was told of in its own time, whatever it did with that, or of what was due and could not be told.

    Otherwise that would wake it again and again.
    """
    left = [one for one in state.later.left_open if one.at is None or one.at > now]
    return _of(state, left, _resting(state, told.who, now) if told else None)


def in_words(one: LeftOpen, now: datetime) -> str:
    """Tell what was left open, for its own time."""
    return f"{ago(one.time, now)}, {one.who}: {quoted(one.what, QUOTED)} {WHY[one.why]}"


# ---------- forgetting ----------


def without(later: Later, is_gone: Callable[[str, Sequence[datetime], str], bool]) -> Later:
    """Return it without what somebody wants forgotten. `is_gone` tells that of a name, the times of the words, and the words."""
    left = tuple(one for one in later.left_open if not is_gone(one.who, (one.time,), one.what))
    return later if left == later.left_open else later.model_copy(update={"left_open": left})
