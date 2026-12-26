"""How much the plant feels like talking: whether it writes first, asks something back, and carries on with a talk.

Three chances, worked out by code from its mood, what it thinks of whoever it is about, how much it wants company, and how
rested it is for talk. Talking tires it and quiet time restores it. When it has had enough it says so once, and is then
really quiet for a while: it hears and remembers, but answers only what cannot wait. Nothing here goes up because somebody
leaves or stays away without an answer, so it never becomes warmer to pull anybody back. Formulas: MATH.md, 9f.
"""

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
import math
from random import Random
import re
from typing import Final, Literal, NamedTuple

from .body import event_keys
from .config import Settings
from .knowing import FAULT, NOT_YET, is_due, is_named
from .listening import RulesListener
from .opinions import FRESH, SOMEONE, key_of, soreness, trust_in
from .reasons import quoted, straight
from .response import FORBIDDEN_UNASKED
from .talk import QUESTION, for_ears_of, in_order, tells_something
from .types import Event, EventKind, Exchange, Heard, LifeState, Opinion, Reply, Situation, Span, Talked
from .wants import company_wanted

type Dice = Callable[[str], float]  # gives a number from 0 to 1 for an occasion, and the same one each time for the same occasion

RESTED_STEEP: Final = 3  # the first exchanges hardly tire, later ones do
STILL_OPEN: Final = timedelta(hours=24)  # after that an unanswered line is let go
OPEN_KEPT: Final = 3
FEWEST_WORDS: Final = 6
WORDS_AT_THE_END: Final = 18  # of an answer that lets a talk end
WORDS_OF_NOTICE: Final = 24
NAME_RESTS: Final = 4  # answers after which it may call somebody by their name again
ECHO: Final = 4  # words
WORDS_OF_A_TALE: Final = 45  # of a joke, riddle or story that somebody asked for, when it would else be shorter
WORDS_OF_REMARK: Final = 14  # with which it joins in
WORTH_WORDS: Final = 0.3  # how much there is to say to words, or how much they tease, from which a sign is no answer
ASKS_WHAT: Final = re.compile(
    r"\b(?:what|why|how|huh|who|when|where|wat|hoezo|waarom|hoe|wie|wanneer|(?<!is )(?<!echt )waar)\W*$|"
    r"^\W*(?:whats?|wat)\b", re.IGNORECASE,
)
JOIN_PULL: Final = 0.8
ASKED_KEPT: Final = 4  # last lines of its own in which it can have asked whether somebody is all right
NOD_REASON: Final = "a sign said enough"  # no kind of its own, so that an older version can still read this life
NODS_AT_MOST: Final = 5  # words of theirs
OVERHEARD_REASON: Final[str] = "the words were not meant for it"
QUIET_REASON: Final = "it has talked a lot and wants quiet for a while"
NOTICE_REASON: Final = "it has talked a lot, so it says that it wants quiet for a while"
WANTS_QUIET: Final = "you talked a lot and want some quiet yourself for now"
NOT_NOW: Final = "you do not feel like writing first at present. That is fine, and it can wait"
WAITS_FOR_THEM: Final = "you wrote to them already since they were in trouble. Wait until they speak, and leave them in peace"
RESTED_AGAIN: Final = "You wanted some quiet and are rested now. Something that was said to you is not answered yet."

# ---------- what the model is told ----------
ASK_NOTHING: Final = (
    "Ask nothing back this time, also not about what you wonder or what was due. Only when you cannot understand them, ask what they mean."
)
MAY_ASK: Final = "You may ask one thing back this time, if you truly want to know it."
LET_IT_END: Final = "You need not keep this talk going: answer, and open nothing new. It may end here, and that harms nobody."
TIRED: Final = "You have talked a lot and it tires you a little. Be brief, and do not complain about it."
AT_MOST: Final = "Use at most {} words."
SAY_IT_ONCE: Final = (
    "You have talked a lot and want to be left alone for a while. Say so now, once, kindly and in your own words, after a short answer if "
    "one is needed. It is not their fault and nothing is wrong. Do not complain, and ask nothing."
)
IN_QUIET: Final = (
    "You said that you want quiet for a while, and still do. Answer this kindly and in a few words, and do not go on with the talk."
)
PERHAPS_UPSET: Final = (
    "They may be upset, or only joking: you cannot tell. Take it lightly and stay yourself, without comforting. You may ask once, in a "
    "few plain words, whether they are all right."
)
ASKED_ALREADY: Final = (
    "They may be upset, or only joking. You have asked already whether they are all right, so do not ask that again, and do not comfort "
    "them or fuss. Just answer what they say, lightly."
)
JOIN_IN: Final = (
    "These words were not said to you: people are talking with each other, and you overhear it. You feel like joining in. React to these "
    "last words with one short line that adds something to them. When several people talk you may name whom you answer. Ask nothing, and "
    "do not turn the talk to yourself. If you have nothing that adds something, give only this word: (silence)"
)
JOIN_LATER: Final = (
    "This was not asked of you alone, and people had the first chance to answer. If you have a real answer or a view of your own on it, "
    "give it now in one short line. You may name who asked. Ask nothing. If you have none, if it is answered or no longer matters, give "
    "only this word: (silence)"
)
# Words after which the plant is the obvious one to answer a question to everybody
ABOUT_PLANTS: Final = re.compile(
    r"\b(?:(?:house|pot|kamer)?plant(?:s|je|jes|en|es|as?)?|pflanzen?|cactus\w*|cacti|succulents?|vetplant\w*|senecio|"
    r"potting soil|potgrond|leaf|bladeren|blaadjes|flowers?|bloem(?:en)?|photosynthesis|fotosynthese)\b",
    re.IGNORECASE,
)
STILL_UNANSWERED: Final = "You wanted quiet when they said this, and have not answered it. If it still matters, answer it too:"
NOTICES: Final = {"English": "I'd like some quiet for a while now.", "Dutch": "Ik wil nu een tijdje rust."}
SAYS_QUIET: Final = re.compile(
    r"\b(?:quiet|silence|alone|rest|in peace|pause|(?:a|little) break|stil|stilte|rust|alleen|pauze"
    r"|calme|tranquille|repos|ruhe|allein|silencio|tranquil[oa]|silenzio)\b",
    re.IGNORECASE,
)

# ---------- how words are read and cut ----------
ABOUT_ITSELF: Final = re.compile(
    r"\b(?:how are you|how do you (?:feel|do)|how(?:'s| is) it going|how (?:are )?we feeling|"
    r"are you (?:still )?(?:ok|okay|alright|all right|well|fine|sad|angry|mad|hurt|upset|ill|sick|thirsty|there)|"
    r"(?:is|are) (?:everything|we|things) (?:ok|okay|alright|all right|fine|good)|what(?:'s| is) wrong|did i (?:hurt|upset|offend)|"
    r"hoe (?:gaat het|voel je)|gaat het|alles (?:goed|ok|oke|okay)|"
    r"ben je (?:ok|oke|okay|boos|verdrietig|ziek|er nog)|wat is er(?: mis)?\b)",
    re.IGNORECASE,
)
# How the plant asks whether somebody is all right
ASKS_IF_WELL: Final = re.compile(
    r"\b(?:you|u|ya|everything|things|je|jij|alles)\s+(?:(?:still|really|doing|feeling|nog|wel|echt)\s+)?"
    r"(?:ok|okay|oke|oké|alright|all right|fine|good|well|goed)\b[^.!?]*\?|"
    r"\b(?:what happened|what(?:'s| is) (?:wrong|the matter|up)|wat is er|gaat het)\b[^.!?]*\?",
    re.IGNORECASE,
)
# How somebody asks for a joke, a riddle or a story, which is no good without its end
_TALE: Final = r"(?:jokes?|riddles?|stor(?:y|ies)|mop(?:je|pen)?|grap(?:je|pen)?|raadsels?(?:tje)?|verhaal(?:tje)?|verhalen)"
ASKS_FOR_A_TALE: Final = re.compile(
    r"\b(?:tell|give|write|(?:do|can|could) (?:you|u) (?:know|have|make)|(?:you|u) got|(?:know|got|have) any|hear|another|one more|"
    r"vertel(?:len)?|ken je|weet je|heb je|nog een)\b"
    rf"(?: [\w',]+){{0,4}}? {_TALE}\b|^\W*(?:(?:a|any|een) )?{_TALE}(?: (?:time|please|pls|alsjeblieft|graag))?\W*$",
    re.IGNORECASE,
)
SENTENCES: Final = re.compile(r"(?<=[.!?…])\s+")
ASKS: Final = re.compile(r"\?[\W_]*$")
CLAUSE: Final = re.compile(r"\s*[,;:\u2013\u2014]\s*|\s+-\s+")
ALSO_ASKS: Final = re.compile(
    r"^\W*(?:(?:and|but|so|en|maar|dus) )?(?:you|yours|yourself|jij|jou|jullie|u|right|okay|ok|he|hè|toch)\b", re.IGNORECASE,
)
LEAVE_ME_ALONE: Final = re.compile(r"\bleav(?:e|ing) me (?:alone|be|in peace)\b", re.IGNORECASE)  # said for a while it holds nobody back
PARTS_OF_DAY: Final = ((5, "night"), (12, "morning"), (18, "afternoon"), (24, "evening"))


class Chances(NamedTuple):
    """What it feels like doing, each from 0 to 1, and how rested it is for talk."""

    first: float  # to write first, unasked
    ask: float  # to ask something back in an answer
    carry_on: float  # to keep a talk going
    rested: float


class Manner(NamedTuple):
    """How it answers one message.

    Attributes:
        does: "quiet" is no answer, "nods" is only a sign, "says_quiet" the one notice that it wants to be left alone. Of words
            that were not for it, "overhears" is staying out and "joins_in" one remark
        may_ask: It may ask something back
        words: Most words of the answer; None is no limit
        told: What the model is told about it
        is_free: The answer matters too much to limit it in any way
    """

    does: Literal["answers", "nods", "says_quiet", "quiet", "overhears", "joins_in"] = "answers"
    may_ask: bool = True
    words: int | None = None
    told: tuple[str, ...] = ()
    is_free: bool = False


def dice_of(seed: object) -> Dice:
    """Return dice that fall the same way for the same occasion, also after a restart, so that nothing is tried until it is a yes."""
    return lambda occasion: Random(f"{seed} {occasion}").random()  # noqa: S311 - chance, not a secret


# ---------- tired of talking ----------


def load_now(talked: Talked, now: datetime, settings: Settings) -> float:
    """Return how many exchanges still weigh on it. Half of them is gone after every `talk_rest_half_life_hours`."""
    if talked.as_of is None:
        return 0.0
    hours = max(0.0, (now - talked.as_of) / timedelta(hours=1))
    return talked.load * 0.5 ** (hours / settings.talk_rest_half_life_hours)


def rested_at(load: float, settings: Settings) -> float:
    """Return how rested it is for talk, 1 fully to 0 not at all."""
    return 1 / (1 + (load / settings.talk_tires_after) ** RESTED_STEEP)


def tired_by(state: LifeState, now: datetime, exchanges: float, settings: Settings) -> LifeState:
    """Let talking tire it."""
    load = min(settings.talk_load_most, load_now(state.talked, now, settings) + exchanges)
    return _with(state, load=load, as_of=now)


def is_quiet(state: LifeState, now: datetime) -> bool:
    """Tell whether it said that it wants quiet, and still does."""
    quiet = state.talked.quiet
    return quiet is not None and quiet.start <= now < quiet.end


def _after_notice(state: LifeState, now: datetime, settings: Settings) -> LifeState:
    """Begin the quiet that it just asked for. It ends when it is rested enough again, whatever is said to it until then."""
    enough = settings.talk_tires_after * (1 / settings.rested_again - 1) ** (1 / RESTED_STEEP)
    halvings = max(0.0, math.log2(max(1.0, load_now(state.talked, now, settings) / enough)))
    hours = max(settings.quiet_least_hours, halvings * settings.talk_rest_half_life_hours)
    return _with(state, quiet=Span(start=now, end=now + timedelta(hours=hours)))


def _with(state: LifeState, **changes: object) -> LifeState:
    return state.model_copy(update={"talked": state.talked.model_copy(update=changes)})


# ---------- the three chances ----------


def chances(state: LifeState, person: Opinion | None, pleasure: float, now: datetime, settings: Settings) -> Chances:
    """Work out what it feels like doing.

    Args:
        state: How much it talked and when it had company
        person: What it thinks of whoever this is about; None for nobody in particular
        pleasure: How pleasant it feels now, -1 to 1
        now: The present time
        settings: The chances of a calm plant with a stranger, and what moves them
    """
    trust = trust_in(person, now, settings).expected - settings.openness if person else 0.0
    push = (
        settings.talk_mood_weight * pleasure
        + settings.talk_trust_weight * trust
        - settings.talk_hurt_weight * soreness(person, now, settings)
        + settings.talk_company_weight * company_wanted(state, now, settings)
    )
    rested = rested_at(load_now(state.talked, now, settings), settings)
    wonders = settings.talk_due_weight if person and any(is_due(one, now) for one in person.known) else 0.0
    return Chances(
        first=0.0 if is_quiet(state, now) else rested * _pushed(settings.write_first_chance, push),
        ask=rested * _pushed(settings.ask_back_chance, push + wonders),
        carry_on=rested * _pushed(settings.carry_on_chance, push),
        rested=rested,
    )


def _pushed(chance: float, push: float) -> float:
    """Move a chance without ever leaving 0 to 1: the push is added to the logarithm of its odds."""
    return 1 / (1 + (1 - chance) / chance * math.exp(-push))


# ---------- answering ----------


def cannot_wait(heard: Heard, person: Opinion | None, message: str, now: datetime, settings: Settings) -> str | None:
    """Tell why words get an answer however tired it is; None when they can wait. `person` is the opinion from before them."""
    reasons = {
        "help": heard.needs_help,
        "forget": heard.asks_to_forget,
        "own fault": heard.own_fault >= FAULT,
        "goodbye": heard.leaves,
        "sorry": heard.apology > 0,
        "how it is": heard.asks_how_it_is or ABOUT_ITSELF.search(straight(message)),
        "first words": person is None or now - person.last >= timedelta(hours=settings.long_silence_hours),
    }
    return next((why for why, holds in reasons.items() if holds), None)


def asked_if_well(state: LifeState, who: str | None) -> bool:
    """Tell whether its own last lines to somebody asked already whether they are all right."""
    own = [line.text for line in in_order(state) if line.speaker == "plant" and key_of(line.who) in {key_of(who), key_of(None)}]
    return any(ASKS_IF_WELL.search(straight(text)) for text in own[-ASKED_KEPT:])


def manner_of(
    event: Event,
    heard: Heard | None,
    person: Opinion | None,
    state: LifeState,
    pleasure: float,
    *,
    dice: Dice,
    settings: Settings,
    must_say_sorry: bool = False,
    asks_times: float = 1.0,
) -> Manner | None:
    """Decide how a person's words are answered. None when nobody could tell what they mean: then they are answered as ever.

    Args:
        event: Their words
        heard: What these mean
        person: The opinion of them from before these words
        state: The state after hearing them, which still knows how much it talked before
        pleasure: How pleasant it feels now
        dice: Decide what is left to chance
        settings: Chances, weights and limits
        must_say_sorry: It has something to be sorry for that it has not said yet
        asks_times: How much more or less than otherwise it wants to ask something back, because of what the words stirred up
    """
    if heard is None or heard.problem or heard.listener == RulesListener.name:
        return None  # the word rules miss much, also when somebody needs help
    now, message = event.time, event.message or ""
    why = cannot_wait(heard, person, message, now, settings)
    if why in {"help", "forget", "own fault"} or must_say_sorry:
        return Manner(is_free=True)
    if why == "goodbye":
        return Manner(may_ask=False)  # a goodbye has rules of its own
    has_asked = heard.may_need_help and asked_if_well(state, state.talks_with)
    may_check = heard.may_need_help and not has_asked
    on_them = (PERHAPS_UPSET,) if may_check else (ASKED_ALREADY,) if has_asked else ()
    why = why or ("perhaps help" if heard.may_need_help else None)
    speaker = next((one for one in state.opinions if key_of(one.name) == key_of(state.talks_with)), person)
    wish = chances(state, speaker, pleasure, now, settings)
    words = None if wish.rested >= settings.short_below else max(FEWEST_WORDS, round(settings.words_when_tired * wish.rested))
    if is_quiet(state, now):
        if why is None:
            return Manner("quiet", may_ask=False)
        words = words or settings.words_when_tired
        return Manner(may_ask=may_check, words=words, told=(IN_QUIET, AT_MOST.format(words), *on_them))
    can_wait = why in {None, "how it is"} and not heard.may_need_help
    if wish.carry_on < settings.quiet_below and wish.rested < settings.enough_below and can_wait:
        return Manner("says_quiet", may_ask=False, words=WORDS_OF_NOTICE, told=(SAY_IT_ONCE, AT_MOST.format(WORDS_OF_NOTICE)))
    occasion, is_tale = event.time.isoformat(), bool(ASKS_FOR_A_TALE.search(straight(message)))
    carries_on = may_check or dice(f"carry on {occasion}") < wish.carry_on
    may_ask = may_check or is_tale or (not has_asked and carries_on and dice(f"ask {occasion}") < wish.ask * asks_times)
    told = [] if carries_on or is_tale else [LET_IT_END]
    told += [TIRED] if words and not is_tale else []
    if not carries_on:
        words = min(words or WORDS_AT_THE_END, WORDS_AT_THE_END)
    if is_tale and words:
        words = WORDS_OF_A_TALE
    told += [AT_MOST.format(words)] if words else []
    left = [line for line in waiting(state, now) if key_of(line.who) == key_of(event.who) and line in for_ears_of(event.who, (line,))]
    told += [f"{STILL_UNANSWERED} {' '.join(quoted(line.text, 300) for line in left)}"] if left else []
    told += on_them or ([] if is_tale else [MAY_ASK if may_ask else ASK_NOTHING])  # a riddle asks by itself
    return Manner(may_ask=may_ask, words=words, told=tuple(told))


def join_chance(
    heard: Heard, person: Opinion | None, state: LifeState, pleasure: float, now: datetime, settings: Settings, *, is_later: bool = False,
) -> float:
    """Work out how likely it joins in with words that were not for it. `is_later` is for a question that nobody answered.

    Never while it wants quiet, just after it joined in, or when somebody leaves, is perhaps upset or tells of their own life.
    When people went on without its last remark, the chance is half until somebody speaks to it.
    """
    is_theirs = heard.may_need_help or heard.is_personal or heard.is_secret or heard.leaves
    if heard.joining == "stay out" or is_theirs or is_quiet(state, now):
        return 0.0
    chance = settings.join_in_good_chance if is_later or heard.joining == "good moment" else settings.join_in_chance
    if heard.joining == "could" and not is_later:
        chance *= 1 + JOIN_PULL * max(heard.fun, heard.interest)  # a joke or a good subject draws it in
    if joined := state.talked.joined:
        if now - joined < timedelta(minutes=settings.join_rests_minutes):
            return 0.0
        chance /= 2
    return chance * chances(state, person, pleasure, now, settings).carry_on


def manner_beside(
    heard: Heard, person: Opinion | None, state: LifeState, pleasure: float, now: datetime, *, dice: Dice, settings: Settings,
    message: str = "", asked: datetime | None = None,
) -> Manner:
    """Decide what it does with words that were not for it: mostly nothing, now and then one remark.

    A question to everybody is left to people first, unless `message` is about plants. `asked` is when a question was asked that nobody
    answered since.
    """
    is_later = asked is not None
    is_for_people = heard.asks_everybody and not is_later and not ABOUT_PLANTS.search(message)
    chance = 0.0 if is_for_people else join_chance(heard, person, state, pleasure, now, settings, is_later=is_later)
    if dice(f"join later {asked.isoformat()}" if asked else f"join in {now.isoformat()}") < chance:
        told = (JOIN_LATER if is_later else JOIN_IN, AT_MOST.format(WORDS_OF_REMARK))
        return Manner("joins_in", may_ask=False, words=WORDS_OF_REMARK, told=told)
    return Manner("overhears", may_ask=False)


def after_joining(state: LifeState, now: datetime, settings: Settings) -> LifeState:
    """Keep that it joined in with others."""
    return _with(tired_by(state, now, 1.0, settings), joined=now)


def may_nod(event: Event, heard: Heard | None, person: Opinion | None, state: LifeState, settings: Settings) -> bool:
    """Tell whether a sign is enough of an answer: a few words that ask, tell and want nothing."""
    message = event.message or ""
    if heard is None or event.seen or "?" in message or len(message.split()) > NODS_AT_MOST or tells_something(message):
        return False
    if ASKS_FOR_A_TALE.search(straight(message)) or QUESTION.match(message) or ASKS_WHAT.search(message):
        return False  # many ask without a question mark
    if max(heard.interest, heard.tease) >= WORTH_WORDS:
        return False
    if heard.may_need_help and not asked_if_well(state, state.talks_with):
        return False
    on_room = heard.room_told or heard.room_right or heard.room_wrong
    is_more = heard.facts or heard.trouble or heard.offence or heard.is_secret or heard.waters_within_hours or on_room
    return not is_more and not waiting(state, event.time) and cannot_wait(heard, person, message, event.time, settings) is None


def shaped(reply: Reply, manner: Manner | None, language: str | None, *, who: str | None = None, talk: Sequence[Exchange] = ()) -> Reply:
    """Hold an answer to how it was to be given, because a model does not always keep to what it is told.

    `who` is the name of whoever it answers, and `talk` what was said before.
    """
    if manner is None or manner.is_free or not reply.text:
        return reply
    text = reply.text if manner.may_ask else without_question(reply.text)
    if manner.does == "joins_in" and "?" in text:
        return Reply(text=None, reason=OVERHEARD_REASON, model=reply.model)  # nobody asked it anything, so it asks nothing
    if who and any(is_named(line.text, {who}) for line in [one for one in talk if one.speaker == "plant"][-NAME_RESTS:]):
        text = without_name(text, who)
    if manner.words is not None:
        text = _without_guilt(text)
        text = shortened(text, manner.words) if text else NOTICES.get(language or "English", NOTICES["English"])
    if manner.does == "says_quiet":
        if not SAYS_QUIET.search(text):  # or it would fall silent without having said why
            text = f"{text} {NOTICES.get(language or 'English', NOTICES['English'])}"
        return reply.model_copy(update={"text": text, "reason": NOTICE_REASON, "kind": "says_wants_quiet"})
    return reply.model_copy(update={"text": text})


def after_answer(
    state: LifeState, manner: Manner | None, reply: Reply | None, event: Event, heard: Heard | None, settings: Settings,
) -> LifeState:
    """Keep what a person's words and the answer did to how much it feels like talking."""
    now, message = event.time, event.message or ""
    state = _with(state, joined=None) if state.talked.joined else state  # they spoke to it, so its remark was not ignored
    if manner and manner.does == "quiet":
        is_open = "?" in message or tells_something(message) or (heard is not None and bool(heard.facts)) or event.seen is not None
        if not is_open or heard is None or heard.is_secret or heard.offence:
            return state
        line = Exchange(time=now, speaker="person", text=message, who=state.talks_with, is_personal=heard.is_personal)
        return _with(state, to_answer=(*waiting(state, now), line)[-OPEN_KEPT:])
    if reply is None or not reply.text:
        return state
    was_quiet = is_quiet(state, now)
    state = tired_by(state, now, 1.0, settings)
    if manner and manner.does == "says_quiet":
        return _after_notice(state, now, settings)
    is_open = was_quiet or (heard is not None and heard.leaves)  # a goodbye is no answer to what they asked before
    return state if is_open else answered(state, state.talks_with, now)


# ---------- answering later ----------


def waiting(state: LifeState, now: datetime) -> tuple[Exchange, ...]:
    """Return what was said to it while it wanted quiet, and is not answered yet."""
    return tuple(line for line in state.talked.to_answer if now - line.time <= STILL_OPEN)


def answered(state: LifeState, who: str | None, now: datetime) -> LifeState:
    """Let go of what somebody said, once they have an answer."""
    left = tuple(line for line in waiting(state, now) if key_of(line.who) != key_of(who))
    return state if left == state.talked.to_answer else _with(state, to_answer=left)


def let_go(state: LifeState) -> LifeState:
    """Let go of everything that is not answered. It had its chance, and does not come back to it."""
    return _with(state, to_answer=()) if state.talked.to_answer else state


def answers_at(
    state: LifeState, now: datetime, settings: Settings, night_ends: Callable[[datetime], datetime],
) -> datetime | None:
    """Return when it can answer what is still open: rested, by day, and an hour after a goodbye. None when nothing is open."""
    if not waiting(state, now):
        return None
    left = [time + timedelta(minutes=settings.left_alone_minutes) for time in state.left.values()]
    quiet = [state.talked.quiet.end] if is_quiet(state, now) and state.talked.quiet else []
    return night_ends(max([now, *quiet, *left]))


# ---------- writing first ----------


def may_write(
    state: LifeState, person: Opinion | None, pleasure: float, now: datetime, *, dice: Dice, settings: Settings,
) -> tuple[bool, str]:
    """Decide whether it writes unasked, and why not. This comes on top of every other limit and never lifts one.

    One decision holds for some hours, until somebody speaks or it has written, so waking up more often changes nothing.
    Somebody who was in trouble is written to whatever it feels like, but once: then it waits until they speak.
    `person` is whom it is for; None is nobody in particular.
    """
    troubled = [one for one in ([person] if person else state.opinions) if any(now - time <= FRESH for time in one.helped)]
    if any(not has_checked_on(state, one) for one in troubled):
        return True, ""  # that is not a matter of what it feels like
    if troubled and (person or state.unanswered):
        return False, WAITS_FOR_THEM
    if is_quiet(state, now):
        return False, WANTS_QUIET
    if any(person is None or key_of(line.who) == key_of(person.name) for line in waiting(state, now)):
        return True, ""
    heard = max((one.last for one in state.opinions if one.kind == "person"), default=None)
    window = int(now.timestamp() // timedelta(hours=settings.write_first_every_hours).total_seconds())
    wish = chances(state, person, pleasure, now, settings).first
    return (True, "") if dice(f"write first {heard} {state.unanswered} {window}") < wish else (False, NOT_NOW)


def has_checked_on(state: LifeState, person: Opinion) -> bool:
    """Tell whether it wrote to somebody unasked since they last spoke or were in trouble. An answer is as old as their words."""
    key, since = key_of(person.name), max([person.last, *person.helped])
    written = [state.talked.checked_on[key]] if key in state.talked.checked_on else []
    # Lines show it within one turn of its own; they are gone after the talk, so it is kept apart too
    own = [line for line in (*state.talk, *state.exchanges) if line.speaker == "plant"]
    written += [line.time for line in own if key_of(line.who) == key or (line.who is None and line in state.exchanges)]
    return any(time > since for time in written)


def after_checking_on(state: LifeState, to: str | None, now: datetime) -> LifeState:
    """Keep that it wrote unasked to those who were in trouble: to one, or to everybody when it was to nobody in particular."""
    kept = {key: time for key, time in state.talked.checked_on.items() if now - time <= FRESH}
    kept |= {
        key_of(one.name): now for one in state.opinions
        if (to is None or key_of(one.name) == key_of(to)) and any(now - time <= FRESH for time in one.helped)
    }
    return state if kept == state.talked.checked_on else _with(state, checked_on=kept)


def is_urgent(situation: Situation, settings: Settings) -> bool:
    """Tell whether its body needs something so badly that it says so, whether it feels like talking or not."""
    if situation.body is None:
        return False
    told = event_keys(situation.event)  # its kind names only the first of what it tells
    return any(
        f"{EventKind.NEED_UNMET}:{one.need}" in told and one.reliable and one.comfort is not None and one.comfort < settings.urgent_comfort
        for one in situation.body.needs
    )


# ---------- cutting ----------


def _sentences(text: str) -> list[str]:
    """Split a text; what holds no letters, such as a smiley, stays with the sentence before it."""
    found: list[str] = []
    for part in SENTENCES.split(text.strip()):
        if found and not re.search(r"\w", part):
            found[-1] += f" {part}"
        else:
            found.append(part)
    return found


def without_question(text: str) -> str:
    """Take questions off the end of an answer. One that is the whole answer stays."""
    parts = _sentences(text)
    while len(parts) > 1 and ASKS.search(parts[-1]):
        parts.pop()
    if ASKS.search(parts[-1]):
        parts[-1] = _without_question_at_end(parts[-1])
    return " ".join(parts)


def _without_question_at_end(sentence: str) -> str:
    """Turn "I am well, how are you?" into "I am well."."""
    for cut in reversed(list(CLAUSE.finditer(sentence))):
        before, after = sentence[: cut.start()].strip(), sentence[cut.end() :]
        if QUESTION.match(after) or ALSO_ASKS.match(after):
            is_told = len(before.split()) > 1 and not QUESTION.match(before) and "?" not in before
            return f"{before}." if is_told else sentence
    return sentence


def without_name(text: str, name: str) -> str:
    """Take away a name with which somebody is only addressed, as in "Yes, Sam." It stays where the sentence needs it."""
    called = re.escape(name)
    text = re.sub(rf"(?:(?<=^)|(?<=[.!?…] )){called}, (\w)", lambda found: found[1].upper(), text, flags=re.IGNORECASE)
    return re.sub(rf", {called}(?=[.!?…,]|$)", "", text, flags=re.IGNORECASE)


def shortened(text: str, words: int) -> str:
    """Keep the whole sentences that fit in so many words. A first one that is too long ends at a comma, or else is cut.

    A first one that only repeats their words as a question, such as "Funny?", makes room for the rest.
    """
    kept: list[str] = []
    parts = _sentences(text)
    if len(parts) > 1 and len(text.split()) > words and ASKS.search(parts[0]) and len(parts[0].split()) <= ECHO:
        text = " ".join(parts[1:])
    for part in _sentences(text):
        if len(" ".join([*kept, part]).split()) > words:
            break
        kept.append(part)
    if kept:
        return " ".join(kept)
    first = _sentences(text)[0]
    ends = [first[: cut.start()].strip() for cut in CLAUSE.finditer(first)]
    fits = [one for one in ends if FEWEST_WORDS / 2 <= len(one.split()) <= words]
    if fits:
        return f"{fits[-1]}."
    return first if len(first.split()) <= 1.5 * words else f"{' '.join(first.split()[:words]).rstrip(',;:')}…"


def _without_guilt(text: str) -> str:
    """Leave out sentences that would hold somebody back or make them feel guilty."""
    return " ".join(part for part in _sentences(text) if not FORBIDDEN_UNASKED.search(LEAVE_ME_ALONE.sub("", straight(part))))


# ---------- in words ----------


def in_words(wish: Chances, state: LifeState, person: Opinion | None, pleasure: float, now: datetime, settings: Settings) -> str:
    """Say in plain words how much it feels like talking, and why. `now` is in the plant's timezone."""
    quiet = state.talked.quiet
    if quiet and is_quiet(state, now):
        return f"It has talked a lot and wants some quiet, until {_part_of_day(quiet.end.astimezone(now.tzinfo), now)}."
    if wish.rested < settings.short_below:
        return "It has talked quite a lot, so its answers get shorter."
    sore = soreness(person, now, settings)
    if wish.carry_on >= wish.rested * (settings.carry_on_chance - 0.15):  # the rest is no matter of being tired
        wants = company_wanted(state, now, settings) >= 0.5
        return "It feels like talking, and would like some company." if wants else "It feels like talking."
    if person and sore * settings.talk_hurt_weight > -pleasure * settings.talk_mood_weight:
        because = "what this person did still hurts" if person.name == SOMEONE else f"what {person.name} did still hurts"
    else:
        because = "it does not feel well" if pleasure < 0 else "it is not sure about whom it talks with"
    return f"It does not feel much like talking, because {because}."


def _part_of_day(time: datetime, now: datetime) -> str:
    part = next(name for until, name in PARTS_OF_DAY if time.hour < until)
    if time.date() == now.date():
        is_now = part == next(name for until, name in PARTS_OF_DAY if now.hour < until)
        return "later tonight" if part == "night" else f"later this {part}" if is_now else f"about this {part}"
    return "late tonight" if part == "night" else f"about tomorrow {part}"


def must_say_sorry(told: Sequence[str]) -> bool:
    """Tell whether what it thinks of somebody includes something that it still has to be sorry for."""
    return any(NOT_YET in line for line in told)
