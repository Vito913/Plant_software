"""A talk with a person: which lines belong to it, when it is over, and what of it is worth remembering."""

from collections.abc import Collection, Iterable, Sequence
from datetime import datetime, timedelta
import re
from typing import Final

from .config import Settings
from .opinions import SOMEONE, key_of
from .reasons import pull_of_words, quoted, span
from .types import EventKind, Exchange, LifeState, Memory, Moment

LINES_REMEMBERED: Final = 5  # most things a person said that a memory of a talk keeps
WORDS_KEPT: Final = 300  # characters of a person's message that a memory keeps
ANSWER_KEPT: Final = 150
ANSWERED: Final = "The plant answered: "
SAID: Final = " said: "
NAMELESS: Final = "A person"
PHOTO: Final = "A photo was held up."
LEAST_IMPORTANCE: Final = 0.3
HURT: Final = -0.3  # words that did this much harm or good are remembered, whatever they said
CHEERED: Final = 0.4  # more than one friendly word, or every greeting would be kept
TELLS_WORDS: Final = 4  # a sentence of so many words can tell something about the speaker: "My name is Ada"
TELLS_ANYTHING: Final = 8  # and one of so many words about anything
SENTENCE: Final = re.compile(r"[^.!?\n]+[.!?]*")
OWN: Final = re.compile(r"\b(?:i|i'\w+|my|mine|we|we'\w+|our|ik|mijn|wij|ons|onze)\b", re.IGNORECASE)
GREETING: Final = re.compile(
    r"^\W*(?:(?:good|morning|evening|afternoon|night|hello|hi|hey|heya|there|goede\w*|hoi|hallo|dag|oh|ok|okay|well|yes|no|ja|nee)\b\W*)+",
    re.IGNORECASE,
)
NO_NEWS: Final = re.compile(r"^\W*(?:i (?:don'?t|do not|didn'?t) (?:understand|know|get|see)|ik (?:snap|begrijp|weet))\b", re.IGNORECASE)
QUESTION: Final = re.compile(
    r"^\W*(?:and |but |so |en |maar |dus )?(?:how|what|why|who|where|when|which|do|does|did|are|is|am|was|were|can|could|will|would|"
    r"should|have|has|hoe|wat|waarom|wie|waar|wanneer|welke|ben|bent|heb|heeft|had|kan|kun|wil|zal|zou|weet|voel)\b",
    re.IGNORECASE,
)


def is_over(state: LifeState, now: datetime, settings: Settings) -> bool:
    """Tell whether nobody has said anything for so long that the next words start another talk."""
    return bool(state.talk) and now - state.talk[-1].time > timedelta(minutes=settings.talk_pause_minutes)


def goes_on(state: LifeState, now: datetime, settings: Settings) -> bool:
    """Tell whether a person is still talking with it. What it says unasked, or people say to others, makes no talk last longer."""
    last = next((line.time for line in reversed(state.talk) if line.speaker == "person" and not line.is_overheard), None)
    return last is not None and now - last <= timedelta(minutes=settings.talk_pause_minutes)


def without_talk(state: LifeState) -> LifeState:
    """Return the state after a talk."""
    return state.model_copy(update={"talk": (), "talk_began": None, "talks_with": None})


def tells_something(message: str) -> bool:
    """Tell whether a person says something that can be known later. Questions, greetings and short replies do not.

    It counts words and knows English and Dutch question words. In other languages only the question mark helps.
    """
    for sentence in SENTENCE.findall(message):
        said = GREETING.sub("", sentence).strip()
        if said.endswith("?") or QUESTION.match(said) or NO_NEWS.match(said):
            continue
        if len(said.split()) >= (TELLS_WORDS if OWN.search(said) else TELLS_ANYTHING):
            return True
    return False


def is_moving(pull: float) -> bool:
    """Tell whether words did so much harm or good that they are a cause of their own, and more than a kind greeting."""
    return pull <= HURT or pull >= CHEERED


def _pull(moment: Moment) -> float:
    return pull_of_words(moment.judgement, moment.appraisal)


def _opened_episode(moments: Sequence[Moment], began: datetime) -> bool:
    return any(
        one.event_kind == EventKind.CHAT and one.need is None and one.started >= began
        for moment in moments
        for one in moment.mood_after.episodes
    )


def worth_keeping(moments: Sequence[Moment], began: datetime) -> tuple[Moment, ...]:
    """Return the messages of a talk that matter, oldest first: those that told something, or did clear good or harm."""

    def is_kept(moment: Moment) -> bool:
        event = moment.situation.event
        return is_moving(_pull(moment)) or event.seen is not None or tells_something(event.message or "")

    kept = [moment for moment in moments if is_kept(moment)]
    if not kept and moments and _opened_episode(moments, began):
        kept = [max(moments, key=lambda one: abs(_pull(one)))]
    weightiest = sorted(kept, key=lambda one: (abs(_pull(one)), len(one.situation.event.message or "")), reverse=True)
    return tuple(sorted(weightiest[:LINES_REMEMBERED], key=lambda one: one.time))


def importance(kept: Sequence[Moment]) -> float:
    """Return how much a talk mattered. An unmet need that made the hour grave does not make its small talk so."""
    return min(1.0, max(LEAST_IMPORTANCE, *(abs(_pull(moment)) for moment in kept)))


def said(message: str, who: str | None = None) -> str:
    """Return a person's words as one fact, in quotes that they cannot close, so that they never pass for a fact."""
    return f"{who or NAMELESS}{SAID}{quoted(message, WORDS_KEPT)}"


def in_facts(
    kept: Sequence[Moment], began: datetime, ended: datetime, *, is_open: bool, personal: Collection[str] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Tell a talk in neutral sentences, with the answers that the plant gave; return these, and of whose life each can tell.

    `is_open` is a memory that can come up before anybody: it leaves out answers that can tell something of a person's life.
    `personal` holds the ids of the moments in which somebody told of their own.
    """
    who = next((moment.situation.event.who for moment in reversed(kept) if moment.situation.event.who), None)
    told = [(f"{who or NAMELESS} and the plant talked for {span((ended - began) / timedelta(minutes=1))}.", "")]
    for moment in kept:
        event, reply = moment.situation.event, moment.reply
        speaker = event.who or SOMEONE
        owner = speaker if moment.id in personal else ""
        told.append((said(event.message or "", event.who), owner))
        told += [(fact.text, owner) for fact in event.facts]  # what a photo showed
        if reply and reply.text and not (is_open and reply.is_personal):
            told.append((f"{ANSWERED}{quoted(reply.text, ANSWER_KEPT)}", speaker if reply.is_personal else owner))
    return tuple(text for text, _ in told), () if is_open else tuple(owner for _, owner in told)


def in_records(facts: Iterable[str]) -> list[list[int]]:
    """Return the places of the facts that belong together: a message with its photo and answer, or a single fact."""
    records: list[list[int]] = []
    is_message = False
    for place, fact in enumerate(facts):
        if is_message and fact.startswith((ANSWERED, PHOTO)):
            records[-1].append(place)
        else:
            records.append([place])
            is_message = SAID in fact
    return records


def owner_of(record: str) -> str | None:
    """Return the key of whoever said the words with which a record begins, None when it holds no words."""
    who, is_said, _ = record.partition(SAID)
    return key_of(None if who == NAMELESS else who) if is_said else None


def memory_for(who: str | None, memory: Memory) -> Memory | None:
    """Return a memory as it may come up before somebody, None when it may not.

    What people told of themselves comes back only to them. A memory that several share comes to each without the part of
    the others, and without the story, because that was told from all of it. The kept memory stays as it is.
    """
    if memory.privacy == "open":
        return memory
    key, sharers = key_of(who), {key_of(name) for name in memory.confided_by}
    if who is None or key == key_of(None) or key not in sharers:
        return None
    if len(memory.owners) == len(memory.facts):
        kept = [place for place, owner in enumerate(memory.owners) if not owner or key_of(owner) == key]
    else:  # from an earlier version, which did not keep whose each line is
        kept = []
        for record in in_records(memory.facts):
            speaker = owner_of(memory.facts[record[0]])
            if speaker in {None, key}:
                kept += record
            elif speaker not in sharers:
                kept += [place for place in record if not memory.facts[place].startswith(ANSWERED)]
    if len(kept) == len(memory.facts):
        return memory
    return memory.model_copy(update={
        "facts": tuple(memory.facts[place] for place in kept),
        "owners": tuple(memory.owners[place] for place in kept) if memory.owners else (),
        "story": "",
        "confided_by": (who,),
    })


def for_ears_of(who: str | None, lines: Sequence[Exchange]) -> tuple[Exchange, ...]:
    """Leave out what is between the plant and somebody else. Nobody without a name gets it: they cannot be told apart."""
    is_named = key_of(who) != key_of(None)
    return tuple(line for line in lines if not (line.is_private or line.is_personal) or (is_named and key_of(line.who) == key_of(who)))


def in_view_of(who: str | None, lines: Sequence[Exchange], *, is_open: bool) -> tuple[Exchange, ...]:
    """Return the lines of the present talk that `who` can know of. `is_open` says that they speak where others can read along.

    There, everybody has read what somebody told the plant of their own life, so an answer to "so sorry, Sam" may know of it.
    A secret, words between two and what people told each other stay out, as in `for_ears_of`, which is for all that is older.
    """
    own = for_ears_of(who, lines)
    if not is_open:
        return own
    return tuple(line for line in lines if line in own or (line.is_open and not line.is_private and not line.is_overheard))


def in_group(lines: Iterable[Exchange], *speakers: str) -> bool:
    """Tell whether several people take part in a talk, or one who speaks to others too. `speakers` speak now."""
    said = [line for line in lines if line.speaker == "person"]
    names = {key_of(name) for name in (*(line.who for line in said), *speakers)}
    return len(names) > 1 or any(line.is_overheard or line.to for line in said)


def to_whom(line: Exchange, plant: str) -> str:
    """Tell to whom a line of a group was said, to follow the name of its speaker: ", to Anna". `plant` is what the plant is called."""
    if line.speaker == "person":
        return f", to {line.to or ('the others' if line.is_overheard else plant)}"
    if line.speaker == "plant" and line.is_overheard:
        return ", joining in"
    return f", to {line.who}" if line.speaker == "plant" and line.who else ""


def in_order(state: LifeState) -> tuple[Exchange, ...]:
    """Return the talk with what was noticed and said unasked in the meantime, oldest first."""
    if not state.talk:
        return ()
    began = state.talk_began or state.talk[0].time
    return tuple(sorted((*state.talk, *(line for line in state.exchanges if line.time >= began)), key=lambda line: line.time))
