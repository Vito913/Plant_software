"""Memories that come back by themselves when a situation is like an earlier one, and a deliberate search.

A score is situation likeness times present strength, plus a bonus when the memory felt like the plant feels now.

- Likeness adds up needs, kind of event and text. What does not tell situations apart counts for nothing:
  needs that are met, and events of every ordinary day. So a comfortable quiet day brings nothing back.
- Strength counts up to 1. What a memory has above that is a reserve against fading. Otherwise memories
  that are often recalled would surface in unlike situations too, and be strengthened again.
- A trouble that still goes on is not the past: a need that has been unmet ever since a memory was made does not bring
  it back. Otherwise the plant would be reminded of this morning's thirst by this afternoon's.
- An episode, a moment and a night can tell of the same trouble. Only one of them surfaces, so that it counts once.
- A person who asks how a day or week has been gets the weightiest memories of that time. No other chat does this.
- A reaction such as "why?" or "lol" is about the talk that goes on, so it brings back nothing. Compared together with the last lines, it
  brought up whatever those had touched on, and the plant went back to a subject that everybody had left.
- An earlier talk comes back only for its own subject: by a word that both share, or by a clear likeness. Once it came back, only a shared
  word brings it back in the next hours.
- Memories of somebody who speaks now get a small bonus too. While what they did still hurts, the painful ones get more.
- The floor holds for the score without the bonuses. Mood and people decide which memories surface, never how many.
"""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from random import Random
import re
from typing import Final, NamedTuple

import numpy as np

from .config import Settings, Switches
from .fading import PAINFUL, strength_now
from .knowing import shares, subjects
from .ports import Embedder, ServiceError
from .types import EventKind, Exchange, Memory, Need, Pad, RecalledMemory, Situation

NEED_SHARE: Final = 0.45
KIND_SHARE: Final = 0.30
TEXT_SHARE: Final = 0.25
WELL: Final = 0.2  # discomfort up to this is no unmet need
CLEARLY_UNMET: Final = 0.5  # a shared discomfort from this on counts fully
SAME_WORDS: Final = 0.9  # a chat message and a story this similar are about the same thing
SEARCH_FLOOR: Final = 0.2  # with all-MiniLM-L6-v2, unrelated texts mostly stay below this
MOOD_REACH: Final = 1.0  # feelings further apart than this are not alike at all
LARGEST_BONUS_LIMIT: Final = 0.9  # a bonus cannot be the whole score
ASKED_LIKENESS: Final = 0.5  # least likeness of a memory from the time that a person asks about
SAME_START: Final = timedelta(minutes=5)  # hours are fractions, so the start of a trouble is known this well
ROUTINE: Final = frozenset({EventKind.QUIET, EventKind.CHAT, EventKind.REFLECTION, EventKind.NIGHT_BEGAN, EventKind.NIGHT_ENDED})
# Words with which a person points at a need, so that "were you thirsty?" finds dry soil even when no text is alike
WORDS_FOR: Final[dict[Need, re.Pattern[str]]] = {
    need: re.compile(rf"\b({words})\b", re.IGNORECASE)
    for need, words in {
        Need.WATER: r"thirst\w*|water\w*|dry|dried|drink\w*|soil|drown\w*|dorst\w*|droog|droge|uitgedroogd|aarde",
        Need.WARMTH: r"cold|colder|freez\w*|froze\w*|warm\w*|hot|hotter|heat\w*|chilly|temperature|"
        r"koud\w*|warmte|heet|hete|hitte|temperatuur",
        Need.AIR_MOISTURE: r"humid\w*|damp|muggy|dry air|vochtig\w*|droge lucht",
        Need.LIGHT: r"dark|darkness|sun|sunny|sunlight|sunshine|shade|gloomy|donker\w*|zon|zonlicht|schaduw",
        Need.REST: r"sleep\w*|slept|lamp|slaap\w*|slapen|geslapen",
        Need.CALM: r"touch\w*|shake\w*|shook|shaken|moved|bump\w*|knock\w*|dropped|aangeraakt|verplaatst|geschud",
    }.items()
}

# Words that ask to look back, and the time they are about
LOOKS_BACK: Final = re.compile(
    r"\bhow (?:was|were|has|have|did)\b|\blook(?:ing)? back\b|\bremember\b|\bwhat (?:has )?happened\b|\btell me about\b|\bhave you been\b"
    r"|\bwhat (?:was|were)\b|\bwhat did (?:we|you|i)\b|\bwhat (?:have )?we talk\w*"
    r"|\bhoe (?:was|waren|ging)\b|\bweet je nog\b|\bherinner\w*\b|\bwat (?:is er gebeurd|gebeurde|was|deed|zei\w*|heb\w*)\b"
    r"|\bvertel\w*\b|\bwaar hadden we\b",
    re.IGNORECASE,
)
PERIODS: Final[tuple[tuple[re.Pattern[str], str], ...]] = tuple(
    (re.compile(rf"\b(?:{words})\b", re.IGNORECASE), name)
    for words, name in (
        (r"yesterday|gisteren", "yesterday"),
        (r"last week|vorige week", "last week"),
        (r"last night|(?:the|this|your) night|vannacht|afgelopen nacht", "last night"),
        (r"today|(?:your|the|this) (?:day|morning|afternoon|evening)|"
         r"vandaag|(?:je|jouw|de) dag|vanochtend|vanmorgen|vanmiddag|vanavond", "today"),
        (r"(?:this|your|the|past) week|last (?:few|couple of) days|past days|these days|"
         r"(?:deze|afgelopen|je|jouw|de) week|(?:afgelopen|laatste) dagen", "this week"),
        (r"(?:this|last|past|the) month|(?:last|past|these) (?:few )?weeks|"
         r"(?:deze|afgelopen|vorige) maand|(?:afgelopen|laatste) weken", "this month"),
        (r"lately|recently|have you been|de laatste tijd|onlangs", "lately"),
    )
)

# "The day you were repotted" is some day, not today
SOME_DAY: Final = re.compile(
    r"\b(?:the|de) (?:day|morning|afternoon|evening|night|week|month|dag|week)\b(?=\W+\w)", re.IGNORECASE,
)

TALKED: Final = re.compile(
    r"\b(?:talk\w*|sa(?:y|id)|t(?:ell|old)|discuss\w*|praat\w*|gepraat|zei\w*|gezegd|verteld\w*|hadden we het)\b",
    re.IGNORECASE,
)
SHORT: Final = 6  # words; a longer message is understood by itself
MESSAGES_BACK: Final = 2  # earlier words of a person that a short message can still be about
SAME_SUBJECT: Final = 0.45  # likeness from which words are about the subject of an earlier talk without sharing a word with it
RESTS: Final = timedelta(hours=20)  # after an earlier talk came back
HOW_LONG: Final = re.compile(r" and the plant talked for ")  # the line of such a memory that names no subject


class _Match(NamedTuple):
    """A memory that may surface, with everything its score is made of."""

    memory: Memory
    strength: float
    likeness: float
    base: float  # score without the bonus
    felt_alike: float  # 0 to 1, compared with the present feeling
    bonus: float
    reasons: tuple[str, ...]
    relation: float = 0.0  # bonus because of whoever speaks

    def surfaced(self, *reasons: str) -> RecalledMemory:
        return RecalledMemory(
            memory=self.memory,
            score=self.base + self.bonus + self.relation,
            likeness=self.likeness,
            mood_bonus=self.bonus,
            relation_bonus=self.relation,
            strength=self.strength,
            reasons=(*reasons, *self.reasons),
        )


class Relation(NamedTuple):
    """Who speaks, and how much what they did still hurts, 0 to 1."""

    who: str
    soreness: float = 0.0


def recall(
    situation: Situation,
    feeling: Pad | None,
    memories: Sequence[Memory],
    *,
    now: datetime,
    embedder: Embedder,
    settings: Settings,
    switches: Switches,
    rng: Random,
    talk: Sequence[Exchange] = (),
    relation: Relation | None = None,
) -> tuple[RecalledMemory, ...]:
    """Return the memories that surface in a situation, highest score first. Often there are none.

    Args:
        situation: What the plant faces
        feeling: How it feels already; None gives no mood bonus
        memories: Every memory of this life
        now: Present time; later memories are ignored
        embedder: Compares texts; without it, needs and kind of event decide
        settings: Places, floors and limits
        switches: `recall`, `mood_bias`, `shuffled_recall`, and `body`, without which needs play no part
        rng: Used by shuffled recall only
        talk: Earlier lines of the talk that goes on, oldest first
        relation: Whoever speaks, if they gave a name
    """
    if not switches.recall:
        return ()
    known = _until(memories, now, settings)
    looked_up = _from_asked_period(situation, known, settings, _asked(situation, talk), use_needs=switches.body)
    if not looked_up and _names_a_period(situation):
        return ()  # nothing is known of that time, and another time would be no answer
    if looked_up and not switches.shuffled_recall:
        return looked_up
    alive = [(memory, strength) for memory, strength in known if strength >= settings.strength_floor]
    if not alive or (talk and not switches.shuffled_recall and _only_reacts(situation, known, use_needs=switches.body)):
        return ()
    matches = _matches(
        situation, alive, feeling if switches.mood_bias else None, embedder, settings, talk, now=now, use_needs=switches.body,
    )
    if relation and switches.opinions and not switches.shuffled_recall:
        matches = [_with_relation(match, relation, settings) for match in matches]
    likely = [match for match in matches if match.base >= settings.recall_floor]
    if switches.shuffled_recall:
        count = min(len(looked_up) or len(_chosen(likely, settings)), len(matches))
        return tuple(match.surfaced("chosen at random (shuffled recall)") for match in rng.sample(matches, count))
    if not likely:
        return ()
    chosen = _chosen(likely, settings)
    return tuple(match.surfaced(*(["best match to the situation"] if place == 0 else [])) for place, match in _by_total(chosen))


def _with_relation(match: _Match, relation: Relation, settings: Settings) -> _Match:
    """Let a memory with whoever speaks come up a little easier; while they are sore, a good one less so."""
    memory = match.memory
    if relation.who.casefold() not in {name.casefold() for name in memory.who}:
        return match
    is_painful = (memory.peak.pleasure + memory.end.pleasure) / 2 <= PAINFUL
    limit = min(settings.relation_bonus_limit, LARGEST_BONUS_LIMIT)
    share = limit / (1 - limit)
    share *= (1 + relation.soreness if is_painful else 1 - relation.soreness) / 2
    why = f"it is about what {relation.who} did, which still hurts" if is_painful and relation.soreness else f"{relation.who} was there"
    return match._replace(relation=match.base * share, reasons=(*match.reasons, why))


def _chosen(likely: Sequence[_Match], settings: Settings) -> list[_Match]:
    """Return the matches that get a place, the best match to the situation first. One trouble gets one place."""
    if not likely:
        return []

    # One place goes to the most alike situation. Strength must not decide it: intense feelings fade slowest, so the
    # saddest would win here too. Between equally alike situations the one that felt least like now wins, for variety.
    best = min(likely, key=lambda match: (-round(match.likeness, 2), match.felt_alike, -match.base))
    if settings.recall_places == 1:
        best = max(likely, key=_total)
    chosen = [best]
    for match in sorted(likely, key=_total, reverse=True):
        if len(chosen) == settings.recall_places:
            break
        if match is not best and not any(_tell_the_same(match.memory, other.memory) for other in chosen):
            chosen.append(match)
    return chosen


def _by_total(chosen: Sequence[_Match]) -> list[tuple[int, _Match]]:
    """Return the matches with their first place, highest score first."""
    return sorted(enumerate(chosen), key=lambda item: _total(item[1]), reverse=True)


def _span(memory: Memory) -> tuple[datetime, datetime]:
    """Return from when to when a memory tells: an episode since it began, a night of its day, a moment of itself."""
    end = memory.time.astimezone(UTC)
    if memory.kind == "night":
        return end - timedelta(days=1), end
    if memory.kind == "episode":
        # The id of an episode starts with the time it began, see `mood`. A memory has no field for it
        found = re.search(r"/episode/(.+)-\D+$", memory.id)
        try:
            return (datetime.fromisoformat(found[1]).astimezone(UTC) if found else end), end
        except ValueError:
            return end, end
    return end, end


def _tell_the_same(one: Memory, other: Memory) -> bool:
    """Tell whether two memories of different kinds are about the same trouble: a need unmet at the same time."""
    if one.kind == other.kind or not _unmet(one.needs).keys() & _unmet(other.needs).keys():
        return False
    (start, end), (other_start, other_end) = _span(one), _span(other)
    return start <= other_end and other_start <= end


# ---------- looking back on purpose ----------


def _asked(situation: Situation, talk: Sequence[Exchange]) -> tuple[str, ...]:
    """Return a person's words, newest first: the message, and what a short one may still be about."""
    message = situation.event.message if situation.event.kind == EventKind.CHAT else None
    if not message:
        return ()
    if len(message.split()) > SHORT:
        return (message,)
    before = [line.text for line in talk if line.speaker == "person"]
    return (message, *reversed(before[-MESSAGES_BACK:]))


def _asked_period(situation: Situation, asked: Sequence[str]) -> tuple[str, datetime, datetime] | None:
    """Return the time that a person asks to look back on: its name, start and end. None for any other message."""
    names = (name for text in asked if LOOKS_BACK.search(text) for words, name in PERIODS if words.search(text))
    if (name := next(names, None)) is None:
        return None
    now = situation.time  # in the timezone of the plant, so days begin at its midnight
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    monday = today - timedelta(days=today.weekday())
    start, end = {
        "yesterday": (today - timedelta(days=1), today),
        "last week": (monday - timedelta(days=7), monday),
        "last night": (now - timedelta(hours=18), now),
        "today": (today, now),
        "this week": (now - timedelta(days=7), now),
        "this month": (now - timedelta(days=30), now),
        "lately": (now - timedelta(days=7), now),
    }[name]
    return name, start.astimezone(UTC), end.astimezone(UTC)


def _names_a_period(situation: Situation) -> bool:
    """Tell whether the message itself, not one before it, clearly asks about a certain time."""
    message = situation.event.message if situation.event.kind == EventKind.CHAT else None
    if not message or not LOOKS_BACK.search(message):
        return False
    return any(words.search(SOME_DAY.sub("", message)) for words, _ in PERIODS)


def _from_asked_period(
    situation: Situation,
    known: Sequence[tuple[Memory, float]],
    settings: Settings,
    asked_in: Sequence[str],
    *,
    use_needs: bool,
) -> tuple[RecalledMemory, ...]:
    """Return the weightiest memories of the time a person asks about, each trouble once; none when nobody asks.

    Mood has no say, because the person chose the time. A person who names a need as well means only that one.
    """
    if not (asked := _asked_period(situation, asked_in)):
        return ()
    name, start, end = asked
    named = set(_named_needs(asked_in)) if use_needs else set()
    is_about_talk = any(TALKED.search(text) for text in asked_in)
    found = []
    for memory, strength in known:
        if start <= memory.time.astimezone(UTC) <= end and (not named or named & _unmet(memory.needs).keys()):
            likeness = max(ASKED_LIKENESS, memory.importance)
            found.append(_Match(memory, strength, likeness, likeness * min(1.0, strength), 0.0, 0.0, (f"asked about: {name}",)))
    chosen: list[_Match] = []
    for match in sorted(found, key=lambda one: (is_about_talk and one.memory.kind == "talk", _total(one)), reverse=True):
        if len(chosen) < settings.recall_places and not any(_tell_the_same(match.memory, other.memory) for other in chosen):
            chosen.append(match)
    return tuple(match.surfaced() for match in chosen)


def search(
    text: str,
    memories: Sequence[Memory],
    *,
    now: datetime,
    embedder: Embedder,
    settings: Settings,
    n: int,
) -> tuple[RecalledMemory, ...]:
    """Look for memories on purpose, by words alone. Faded ones are found too.

    Args:
        text: What to look for
        memories: Every memory of this life
        now: Present time; later memories are ignored
        embedder: Compares texts; without it, shared words decide
        settings: For the present strength
        n: Most memories to return
    """
    known = _until(memories, now, settings)
    if not text.strip() or not known or n < 1:
        return ()
    try:
        likenesses = _text_likeness(text, [_all_texts(memory) for memory, _ in known], embedder)
        label, note = "similar words", ""
    except ServiceError as error:
        likenesses = [_shared_words(text, " ".join(_all_texts(memory))) for memory, _ in known]
        label, note = "shared words", f"; text similarity unavailable: {error}"
    found = [
        _Match(memory, strength, likeness, likeness, 0.0, 0.0, (f"{label} ({likeness:.2f}){note}",))
        for (memory, strength), likeness in zip(known, likenesses, strict=True)
        if likeness >= SEARCH_FLOOR
    ]
    return tuple(match.surfaced() for match in sorted(found, key=_total, reverse=True)[:n])


def _until(memories: Sequence[Memory], now: datetime, settings: Settings) -> list[tuple[Memory, float]]:
    """Return the memories up to now with their strength, newest first, so that equal scores favour the newest."""
    now = now.astimezone(UTC)
    past = [memory for memory in memories if memory.time.astimezone(UTC) <= now]
    past.sort(key=lambda memory: (memory.time.astimezone(UTC), memory.id), reverse=True)
    return [(memory, strength_now(memory, now, settings)) for memory in past]


def _total(match: _Match) -> float:
    return round(match.base + match.bonus + match.relation, 6)


def _matches(
    situation: Situation,
    alive: Sequence[tuple[Memory, float]],
    feeling: Pad | None,
    embedder: Embedder,
    settings: Settings,
    talk: Sequence[Exchange],
    *,
    now: datetime,
    use_needs: bool,
) -> list[_Match]:
    kind = situation.event.kind
    message = situation.event.message if kind == EventKind.CHAT else None
    unmet = _unmet_now(situation) if use_needs else {}
    named = dict.fromkeys(_named_needs(_asked(situation, talk)), 1.0) if message and use_needs else {}
    unmet = named or unmet  # a person who asks about a need means that one, not what is wrong at present
    going_on = {} if named else _going_on(situation, unmet)
    problem = None
    try:
        if message:
            texts = _text_likeness(message, [_all_texts(memory) for memory, _ in alive], embedder)
            words = subjects(message, _names([memory for memory, _ in alive]))
            texts = [
                text if memory.kind != "talk" or _is_on_subject(words, text, memory, now) else 0.0
                for (memory, _), text in zip(alive, texts, strict=True)
            ]
        else:
            texts = _text_likeness(" ".join(situation.fact_texts), [(" ".join(memory.facts),) for memory, _ in alive], embedder)
    except ServiceError as error:
        texts = [0.0] * len(alive)
        problem = f"text similarity unavailable: {error}"

    limit = min(settings.mood_bonus_limit, LARGEST_BONUS_LIMIT)
    bonus_share = limit / (1 - limit)  # makes the bonus at most `limit` of base and bonus together
    found = []
    for (memory, strength), text in zip(alive, texts, strict=True):
        ever_since = {need for need, start in going_on.items() if memory.time.astimezone(UTC) >= start}
        needs, shared = _need_likeness({need: value for need, value in unmet.items() if need not in ever_since}, memory, ever_since)
        same_kind = kind == memory.event_kind and kind not in ROUTINE
        if kind == EventKind.NEED_UNMET and unmet and not shared:
            same_kind = False  # another need went unmet, which is not the same kind of trouble
        likeness = NEED_SHARE * needs + KIND_SHARE * same_kind + TEXT_SHARE * text
        if problem:
            likeness /= NEED_SHARE + KIND_SHARE if use_needs else KIND_SHARE
        elif not use_needs and kind not in ROUTINE:
            likeness /= KIND_SHARE + TEXT_SHARE  # or a plant without body feeling would hardly remember anything
        if message:
            likeness = max(likeness, text / SAME_WORDS, needs if named else 0.0)
        likeness = min(1.0, likeness)
        base = likeness * min(1.0, strength)
        felt_alike = max(0.0, 1 - feeling.distance(memory.peak) / MOOD_REACH) if feeling else 0.0
        reasons = (
            *(f"{need.replace('_', ' ')} was unmet then{'' if named else ' too'}" for need in shared),
            *([f"the same kind of event: {kind.replace('_', ' ')}"] if same_kind else []),
            *([f"similar {'words' if message else 'facts'} ({text:.2f})"] if text >= SEARCH_FLOOR else []),
            *([f"it felt like now ({felt_alike:.2f})"] if felt_alike else []),
            *([problem] if problem else []),
        )
        found.append(_Match(memory, strength, likeness, base, felt_alike, base * bonus_share * felt_alike, reasons))
    return found


def _names(memories: Sequence[Memory]) -> frozenset[str]:
    """Return the names of whoever was there, as single words. They say who it was with, not what about."""
    return frozenset(word for memory in memories for name in memory.who for word in name.casefold().split())


def _only_reacts(situation: Situation, known: Sequence[tuple[Memory, float]], *, use_needs: bool) -> bool:
    """Tell whether a person only reacts to what was just said, and names nothing that could remind of anything."""
    message = situation.event.message if situation.event.kind == EventKind.CHAT else None
    if not message or LOOKS_BACK.search(message) or (use_needs and _named_needs((message,))):
        return False
    return len(message.split()) <= SHORT and not subjects(message, _names([memory for memory, _ in known]))


def _is_on_subject(words: frozenset[str], likeness: float, memory: Memory, now: datetime) -> bool:
    """Tell whether words are about the subject of an earlier talk, and not only as chatty as it was."""
    if shares(words, " ".join(fact for fact in memory.facts if not HOW_LONG.search(fact))):
        return True
    is_resting = memory.times_recalled > 0 and now.astimezone(UTC) - memory.last_recalled.astimezone(UTC) < RESTS
    return likeness >= SAME_SUBJECT and not is_resting


def _named_needs(asked: Sequence[str]) -> list[Need]:
    """Return the needs that a person points at in the newest message that names any."""
    return next((found for text in asked if (found := [need for need, words in WORDS_FOR.items() if words.search(text)])), [])


def _unmet_now(situation: Situation) -> dict[Need, float]:
    """Return how far each reliable need is from being met. Only without a body does the event itself tell."""
    if situation.body:
        return _unmet({state.need: state.comfort for state in situation.body.needs if state.reliable and state.comfort is not None})
    return dict.fromkeys(situation.event.needs, 1.0) if situation.event.kind == EventKind.NEED_UNMET else {}


def _going_on(situation: Situation, unmet: dict[Need, float]) -> dict[Need, datetime]:
    """Return since when each unmet need has been so. What was remembered after that is the same trouble."""
    body, now = situation.body, situation.time.astimezone(UTC)
    if not body:
        return {}
    lasting = [state for state in body.needs if state.need in unmet and state.unmet_hours]
    return {state.need: now - timedelta(hours=state.unmet_hours) - SAME_START for state in lasting}


def _unmet(comfort: dict[Need, float]) -> dict[Need, float]:
    return {need: 1 - value for need, value in comfort.items() if 1 - value > WELL}


def _need_likeness(now: dict[Need, float], memory: Memory, ever_since: set[Need]) -> tuple[float, list[Need]]:
    """Compare unmet needs: what they share as part of all there is, less when even the shared part is mild."""
    then = {need: lack for need, lack in _unmet(memory.needs).items() if need not in ever_since}
    shared = [need for need in now if need in then]
    if not shared:
        return 0.0, []
    both = [min(now[need], then[need]) for need in shared]
    either = sum(max(now.get(need, 0.0), then.get(need, 0.0)) for need in now | then)
    return sum(both) / either * min(1.0, max(both) / CLEARLY_UNMET), shared


def _all_texts(memory: Memory) -> tuple[str, ...]:
    return " ".join(memory.facts), memory.story


def _text_likeness(text: str, others: Sequence[tuple[str, ...]], embedder: Embedder) -> list[float]:
    """Compare one text with the texts of each memory and return the best per memory, 0 to 1."""
    wanted = list(dict.fromkeys(other for group in others for other in group if other.strip()))
    if not text.strip() or not wanted:
        return [0.0] * len(others)
    vectors = np.asarray(embedder.embed([text, *wanted]), dtype=np.float32)
    # Rounded, because the last digits of a model's answer depend on what it was asked together with.
    likeness = dict(zip(wanted, np.clip(vectors[1:] @ vectors[0], 0, 1).astype(float).round(4).tolist(), strict=True))
    return [max(likeness.get(other, 0.0) for other in group) for group in others]


def _shared_words(text: str, other: str) -> float:
    words, others = ({word.strip(".,!?;:'\"()").lower() for word in one.split()} - {""} for one in (text, other))
    return len(words & others) / len(words) if words else 0.0
