"""What the plant said before about a subject, so that it does not say the opposite as if it never had. Limits: MATH.md, 9l.

Its answers are all in the store. Before it answers, those on the same subject are looked up and told to the model. A draft can bring
up a subject that nobody named; then its earlier words on that are looked up too, and it goes over the draft once more.

Nothing is kept twice: what is found is worked out anew each time, so what was forgotten or called a secret is not found any more.
"""

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
import re
from typing import Final, NamedTuple

from .claims import Line
from .knowing import FORGOTTEN, JUST_SAID, about_words, called, is_alike, subjects, words_of_names
from .opinions import key_of
from .own_mind import TO_THEM, TROUBLE_LASTS, is_beside_trouble, is_for_notes
from .ports import Embedder, LifeStore, ServiceError
from .reasons import ago, quoted
from .response import CHECK, CLAIMED, SAID
from .types import LifeState, Moment, MoodState, Opinion

__all__ = ["CHECK", "CLAIMED", "MOST", "SAID", "Earlier", "OwnWords", "earlier_in_words"]

MOST: Final = 4  # earlier answers that are told
DAYS: Final = 90
KEPT: Final = 3000  # answers that are looked through
COMPARED: Final = 60  # of those that share a word, and as many of the newest, for the text model
ALIKE: Final = 0.5  # how alike texts are that are about the same without sharing a word
ALIKE_WITH_WORD: Final = 0.33  # and with a word that they share
ALIKE_DRAFT: Final = 0.45  # what a draft needs, together with such a word, because another call costs money
LINE: Final = 200  # characters
# They tell what it said before, which can be wrong
TELLS_WHAT_IT_SAID: Final = re.compile(
    r"(?<!do )(?<!would )(?<!could )(?<!can )(?<!what )\byou (?:always |once |just |also )?(?:say|said|told|claimed|promised|called)\b"
    r"(?! (?:to )?(?:that|this|so)?\W*$)|\b(?:je|jij) (?:zei|zegt|vertelde|beloofde|noemde)\b|\b(?:zei|vertelde|beloofde) (?:je|jij)\b",
    re.IGNORECASE,
)


class Earlier(NamedTuple):
    """An answer of its own from before."""

    id: str
    time: datetime
    asked: str
    answer: str


def earlier_in_words(found: Iterable[Earlier], now: datetime) -> tuple[str, ...]:
    """Tell earlier answers with what they answered, without who asked."""
    return tuple(f"{ago(one.time, now)}, to {quoted(one.asked, LINE)} you said {quoted(one.answer, LINE)}" for one in found)


def _shares(words: frozenset[str], others: frozenset[str]) -> bool:
    return not words.isdisjoint(others) or any(is_alike(one, other) for one in words for other in others if one[:3] == other[:3])


def _takes_a_stand(answer: str) -> bool:
    """Tell whether an answer says anything, and does not only ask."""
    return any(not one.rstrip("\"')").endswith("?") for one in re.split(r"(?<=[.!?])\s+", answer.strip()) if about_words(one))


def _is_fit(
    one: Moment, place: int, moments: Sequence[Moment], people: Sequence[Opinion], names: frozenset[str], who: str | None,
) -> bool:
    """Tell whether an answer says something, and nothing that whoever hears of it now may not know."""
    return one.reply is not None and _takes_a_stand(one.reply.text or "") and _may_hear(one, place, moments, people, names, who)


def _may_hear(
    one: Moment, place: int, moments: Sequence[Moment], people: Sequence[Opinion], names: frozenset[str], who: str | None,
) -> bool:
    """Tell whether whoever hears of an exchange now may know it."""
    reply, heard = one.reply, one.heard
    if reply is None or heard is None:
        return False
    if who is not None and key_of(who) != key_of(None) and key_of(one.situation.event.who) == key_of(who):
        # Their own talk, but nothing grave or secret comes back by itself
        may = is_for_notes(one.model_copy(update={"heard": heard.model_copy(update={"is_personal": False, "facts": ()})}), (), names)
    else:
        # Once it knows somebody, all that it says to them is kept as personal; without "you" it is no more than its view
        may = not (reply.is_personal and TO_THEM.search(reply.text or "")) and is_for_notes(one, people, names)
    if not may:
        return False
    first = last = place
    while first and one.time - moments[first - 1].time <= TROUBLE_LASTS:
        first -= 1
    while last + 1 < len(moments) and moments[last + 1].time - one.time <= JUST_SAID:
        last += 1
    return not is_beside_trouble(one, moments[first : last + 1])


def _slim(moment: Moment) -> Moment:
    """Keep only what the search needs, because these stay in memory."""
    calm = MoodState.model_construct()
    return Moment.model_construct(
        id=moment.id, time=moment.time, situation=moment.situation.model_construct(event=moment.situation.event), heard=moment.heard,
        reply=moment.reply, mood_before=calm, mood_after=calm, is_game=moment.is_game,
    )


class OwnWords:
    """Looks up what it said before. It reads each saved moment once; call `renew` when some of them were changed."""

    def __init__(self, store: LifeStore, embedder: Embedder) -> None:
        self._store, self._embedder = store, embedder
        self.renew()

    def renew(self) -> None:
        """Forget what was read, so that it is read again."""
        self._read: list[Moment] = []
        self._until: datetime | None = None

    def _moments(self, now: datetime) -> list[Moment]:
        """Return the talks of the last months, oldest first."""
        begins = now - timedelta(days=DAYS)
        known = {one.id for one in self._read[-50:]}
        new = self._store.moments(max(begins, self._until) if self._until else begins, now)
        self._read += [_slim(one) for one in new if one.heard and one.id not in known]
        self._read = self._read[-KEPT:]
        self._until = max(now, self._until) if self._until else now
        return [one for one in self._read if begins <= one.time <= now]

    def about(
        self, text: str, state: LifeState, now: datetime, *, is_plant: Callable[[str | None], bool], name: str | None = None,
        who: str | None = None, without: Iterable[str] = (), seen: str = "", is_draft: bool = False,
    ) -> tuple[Earlier, ...]:
        """Return its earlier answers on the subject of a text, oldest first.

        Args:
            text: What somebody says, or a draft of its own
            state: Holds the talk that goes on, which is told anyway, and what is known of people
            now: The present
            is_plant: Tells whether a name is that of another plant
            name: What it is called itself, which says nothing of a subject
            who: The only one who hears it, who may be told of their own talks with it; None when others hear it too
            without: Those by the ids of their moments that it was shown already
            seen: What it has looked up already is about, so that only another subject counts
            is_draft: Look for a clear match only
        """
        names = words_of_names(state.opinions) | frozenset(word for one in (called(name) if name else ()) for word in one.split())
        known = subjects(seen, names)
        if not (words := frozenset(one for one in subjects(text, names) if not _shares(frozenset({one}), known))):
            return ()
        moments = self._moments(now)
        left_out = {line.time for line in state.talk} | {one.time for one in moments if one.id in set(without)}
        people = [one for one in state.opinions if one.kind == "person"]
        sharing: list[Earlier] = []
        others: list[Earlier] = []
        for place in range(len(moments) - 1, -1, -1):
            one = moments[place]
            message, answer = one.situation.event.message, one.reply.text if one.reply else None
            if not message or not answer or one.time > now - JUST_SAID or one.time in left_out or is_plant(one.situation.event.who):
                continue
            has_word = _shares(words, subjects(f"{message} {answer}", names))
            chosen = sharing if has_word else others
            if len(chosen) >= COMPARED or (is_draft and not has_word):
                continue
            if _is_fit(one, place, moments, people, names, who):
                chosen.append(Earlier(one.id, one.time, message, answer))
        return self._closest(text, sharing, others, is_draft=is_draft)

    def lines(
        self, words: frozenset[str], state: LifeState, now: datetime, *, is_plant: Callable[[str | None], bool], who: str | None = None,
    ) -> list[Line]:
        """Return what was said with one of these words, by people and by itself, that `who` may know; None when others hear it too.

        What it says is held against these, see `claims`. All that somebody said to it themselves counts for them, also what was grave.
        """
        moments, names = self._moments(now), words_of_names(state.opinions)
        people = [one for one in state.opinions if one.kind == "person"]
        found = []
        for place, one in enumerate(moments):
            speaker, message = one.situation.event.who, one.situation.event.message or ""
            answer = (one.reply.text if one.reply else None) or ""
            if FORGOTTEN in {message, answer} or is_plant(speaker) or not _shares(words, about_words(f"{message} {answer}")):
                continue
            is_theirs = who is not None and key_of(who) != key_of(None) and key_of(speaker) == key_of(who)
            if is_theirs or _may_hear(one, place, moments, people, names, None):
                found += [Line(key_of(speaker), message), *([Line(None, answer)] if answer else [])]
        return found

    def _closest(self, text: str, sharing: list[Earlier], others: list[Earlier], *, is_draft: bool) -> tuple[Earlier, ...]:
        every = [*sharing, *others]
        if not every:
            return ()
        try:
            texts = [part for one in every for part in ((one.answer if is_draft else one.asked), f"{one.asked} {one.answer}")]
            wanted, *vectors = self._embedder.embed([text, *texts])
        except ServiceError:
            found = [(0.0, one) for one in sharing]  # words alone then
        else:
            alike = [sum(a * b for a, b in zip(wanted, vector, strict=True)) for vector in vectors]
            scores = [max(alike[2 * place : 2 * place + 2]) for place in range(len(every))]
            least = ALIKE_DRAFT if is_draft else ALIKE_WITH_WORD
            found = [(score, one) for place, (score, one) in enumerate(zip(scores, every, strict=True))
                     if score >= (least if place < len(sharing) else ALIKE)]
        if not found:
            return ()
        newest = max((one for _, one in found), key=lambda one: one.time)  # that is where it stands now
        rest = sorted((pair for pair in found if pair[1] is not newest), key=lambda pair: (pair[0], pair[1].time), reverse=True)
        return tuple(sorted([newest, *(one for _, one in rest[: MOST - 1])], key=lambda one: one.time))
