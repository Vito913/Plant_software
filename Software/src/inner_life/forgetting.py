"""Forgetting on request: takes what a person wants forgotten out of everything that was kept, not only out of what is known.

It goes by records: one message with its photo and answer is one record. A record of that person goes as a whole when it is
from a time at which the fact was told, or when it shares a word with it that says what it is about. That can take more of
their own words than needed, never those of somebody else. What the plant wrote or said to nobody in particular goes too,
unless it names another person.

What people had with the plant besides facts goes in the same way: jokes, photos, how games ended and what was left open.
See `asked_things` for which of those somebody means.
"""

from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import UTC, datetime
import re
from typing import Final, NamedTuple, Self

from .games import FORGETS as FORGETS_SCORE, FORGETS_ALL, cleaned as cleaned_games
from .jokes import meant as meant_jokes, without as without_jokes
from .knowing import FORGOTTEN, about_words, is_named, same, shares, subjects
from .later import without as without_left_open
from .mood import SAME_TROUBLE
from .opinions import SOMEONE, key_of
from .own_mind import without as without_notes
from .photos import shown_by
from .reasons import quoted, straight
from .room import without_told
from .talk import PHOTO, in_records, owner_of
from .types import Act, Concern, Episode, Exchange, Joke, Known, LifeState, Look, Memory, Moment, MoodState, Opinion, OwnTurn, Span

REQUEST: Final = "(asked for something to be forgotten)"
GONE: Final = "It is forgotten."
GONE_DUTCH: Final = "Het is vergeten."
COMPARED: Final = 100  # letters, because words are kept cut to different lengths
# Everything that somebody had with the plant, but not "everything about my exam" or "everything Ben told you"
ALL: Final = re.compile(
    rf"\b(?:{FORGETS_ALL}(?! (?:that |wat |dat )?(?!(?:i|we|ik|that|wat|dat)\b)\w+ (?:\w+ )?(?:said|told|zei|vertelde)\b)|"
    r"all (?:about me\b|"
    r"(?:(?:of )?(?:the )?things )?(?:that )?(?:i|we)(?:'ve| have)? (?:ever |just )?(?:said|told you)\b(?! about (?!me\b)))|"
    r"(?:forget|delete|erase|remove|wipe) (?:about )?me\b(?! \w+ing\b)|(?:all )?(?:of )?my data\b|"
    r"(?:your|all|every) (?:\w+ )?memor(?:y|ies) (?:of|about) me\b|"
    r"whatever i(?:'ve| have)? (?:ever )?(?:said|told you)\b(?! about (?!me\b))|"
    r"(?:vergeet|verwijder|wis) (?:mij|me)\b|(?:al )?mijn gegevens\b)",
    re.IGNORECASE,
)


class Things(NamedTuple):
    """What somebody wants forgotten besides facts.

    Attributes:
        times: When those came up
        about: The words that say what their jokes are about
        has_score: How their games ended is part of it, and the games that they began
    """

    times: frozenset[datetime] = frozenset()
    about: frozenset[str] = frozenset()
    has_score: bool = False

    def __or__(self, other: Self) -> Self:
        """Return both together."""
        return type(self)(self.times | other.times, self.about | other.about, self.has_score or other.has_score)

    @property
    def is_any(self) -> bool:
        """Tell whether there is anything."""
        return bool(self.times or self.has_score)


def _of_jokes(jokes: Iterable[Joke]) -> Things:
    jokes = tuple(jokes)
    times = (time for one in jokes for time in (one.time, one.last, one.told) if time)
    return Things(frozenset(times), frozenset(word for one in jokes for word in one.about))


def _has_score(state: LifeState, key: str) -> bool:
    return any(key_of(one.who) == key for one in (*state.games.scores, *state.games.playing, state.games.over) if one)


def all_things(state: LifeState, who: str | None) -> Things:
    """Return everything besides facts that is kept of somebody, with what they said in the talk that goes on.

    Somebody without a name can be anybody, so nothing is found for them.
    """
    if (key := key_of(who)) == key_of(None):
        return Things()
    kept = (*state.games.playing, *state.awaited)
    lines = (*state.talk, *state.talked.to_answer, *(line for one in kept for line in one.lines))
    times = [line.time for line in lines if line.speaker == "person" and key_of(line.who) == key]
    times += [one.time for one in state.looks if key_of(one.by) == key]
    times += [one.time for one in state.later.left_open if key_of(one.who) == key]
    jokes = _of_jokes(one for one in state.jokes if key_of(one.who) == key)
    return jokes | Things(frozenset(times), has_score=_has_score(state, key))


def has_things(state: LifeState, who: str | None) -> bool:
    """Tell whether a joke, photo, score or something left open is kept of somebody, whatever else they said."""
    key = key_of(who)
    kept = (*(one.who for one in state.jokes), *(one.by for one in state.looks), *(one.who for one in state.later.left_open))
    return key != key_of(None) and (_has_score(state, key) or any(key_of(one) == key for one in kept))


def means_all(message: str) -> bool:
    """Tell whether somebody who asks to forget something means all that they ever said."""
    return ALL.search(straight(message)) is not None


def all_said(moments: Iterable[Moment], who: str | None) -> Things:
    """Return when somebody said something. Nothing is found for somebody without a name, who can be anybody."""
    if (key := key_of(who)) == key_of(None):
        return Things()
    said = (one for one in moments if key_of(one.situation.event.who) == key)
    return Things(frozenset(one.time for one in said if one.situation.event.message not in {None, REQUEST, FORGOTTEN}))


def asked_things(state: LifeState, lately: Sequence[Moment], who: str | None, message: str, now: datetime) -> Things:
    """Return the things that somebody means when they ask to forget something. `lately` holds the last day, for "that photo"."""
    words = straight(message)
    found = _of_jokes(meant_jokes(state.jokes, who, message, now)) | Things(shown_by(state.looks, lately, who, message))
    if FORGETS_SCORE.search(words) and _has_score(state, key_of(who)):
        found |= Things(has_score=True)
    return found | all_things(state, who) if means_all(message) else found


class Forgetting(NamedTuple):
    """What has to go.

    Attributes:
        name: The key of whoever wants it forgotten
        facts: The facts, in the form in which they are compared
        words: The words that say what they are about
        times: When it was told
        messages: The beginning of what was said then, as it stands in quotes
        others: The keys of everybody else it knows
        alike: Those of them who told something about the same
        nameless: When they spoke before they gave their name
        has_score: Whether how their games ended goes too
        about: The words that say what their jokes were about. They count only in what is theirs or names them, never for a fact:
            who wants a joke about sushi forgotten still works in the sushi bar
    """

    name: str
    facts: frozenset[str] = frozenset()
    words: frozenset[str] = frozenset()
    times: frozenset[datetime] = frozenset()
    messages: tuple[str, ...] = ()
    others: frozenset[str] = frozenset()
    alike: frozenset[str] = frozenset()
    nameless: tuple[Span, ...] = ()
    has_score: bool = False
    about: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls,
        name: str | None,
        gone: Sequence[Known],
        opinions: Iterable[Opinion],
        moments: Callable[[datetime, datetime], Iterable[Moment]],
    ) -> Self:
        """Work out what tells these facts of somebody: their earlier versions, and all that was said when they were told."""
        key, opinions = key_of(name), tuple(opinions)
        texts = [text for one in gone for text in (one.text, *one.earlier)]
        words = frozenset(word for text in texts for word in about_words(text))
        known = [one for opinion in opinions if key_of(opinion.name) == key for one in opinion.known if shares(words, one.text)]
        every = (*gone, *known)
        times = frozenset(time.astimezone(UTC) for one in every for time in (one.learned, *one.told))
        messages: list[str] = []
        for moment in (one for time in sorted(times) for one in moments(time, time)):
            message, who = moment.situation.event.message, moment.situation.event.who
            if message is None or message in {REQUEST, FORGOTTEN} or key_of(who) not in {key, key_of(None)}:
                continue
            messages.append(in_quotes(message))
            if not shares(words, message):  # in another language, or in other words
                words |= about_words(message)
        nameless = tuple(span for one in opinions if key_of(one.name) == key for span in one.nameless) if gone else ()
        for moment in (one for span in nameless for one in moments(span.start, span.end)):
            event = moment.situation.event  # said before they gave their name, so memories know it as said by "a person"
            if event.who is None and event.message and event.message not in {REQUEST, FORGOTTEN}:
                answer = moment.reply.text if moment.reply else None
                if any(shares(words, text) for text in (event.message, event.seen, answer) if text):
                    messages.append(in_quotes(event.message))
        others = [one for one in opinions if one.kind != "event" and key_of(one.name) not in {key, key_of(None)}]
        return cls(
            name=key,
            facts=frozenset(same(text) for one in every for text in (one.text, *one.earlier)),
            words=words,
            times=times,
            messages=tuple(dict.fromkeys(messages)),
            others=frozenset(key_of(one.name) for one in others),
            alike=frozenset(key_of(one.name) for one in others if any(shares(words, fact.text) for fact in one.known)),
            nameless=nameless,
        )

    def and_things(self, things: Things, moments: Callable[[datetime, datetime], Iterable[Moment]]) -> Self:
        """Return it with the things that they want forgotten, and all that was said when those came up."""
        messages = list(self.messages)
        for moment in (one for time in sorted(things.times) for one in moments(time, time)):
            event = moment.situation.event
            if event.message is None or event.message in {REQUEST, FORGOTTEN} or key_of(event.who) != self.name:
                continue
            answer = moment.reply.text if moment.reply else None
            # Words like "haha" or "look at you" are anybody's, so they tell nothing; then the answer does
            told = event.message if subjects(event.message) else answer
            messages += [in_quotes(text) for text in (told, event.seen) if text and subjects(text)]
        return self._replace(
            times=self.times | {time.astimezone(UTC) for time in things.times}, messages=tuple(dict.fromkeys(messages)),
            about=self.about | things.about, has_score=self.has_score or things.has_score,
        )

    # ---------- which texts tell it ----------

    def _tells(self, text: str | None) -> bool:
        # Messages stand in quotes, and there can be thousands of them
        return bool(text) and (shares(self.words, text) or ('"' in text and any(message in text for message in self.messages)))

    def _tells_own(self, text: str | None) -> bool:
        """Tell whether a text that is theirs, or about them, tells it."""
        return self._tells(text) or (bool(text) and shares(self.about, text))

    def _tells_unowned(self, text: str | None) -> bool:
        """Tell whether a text that is nobody's record tells it. If it names only somebody else, it is about them."""
        text = text or ""
        return self._tells_own(text) if is_named(text, {self.name}) else self._tells(text) and not is_named(text, self.others)

    def _tells_of_them(self, text: str) -> bool:
        """Tell whether words for somebody else tell it: they name whoever asks, or can only mean them."""
        is_meant = not self.alike and not is_named(text, self.others)
        return self._tells_own(text) if is_named(text, {self.name}) else is_meant and self._tells(text)

    def _quotes(self, text: str, who: str | None, own: str | None) -> bool:
        """Tell whether an explanation in the record of `who` brings it up. What somebody said or did stands in quotes there.

        `own` is what they said themselves in it: two people can say the same.
        """
        if '"' not in text:
            return False
        if who is None:
            return self._tells_unowned(text)
        if key_of(who) == self.name:
            return self._tells_own(text)
        if key_of(who) in self.alike or (own and in_quotes(own) in text):
            return False
        return any(one in text for one in self.messages) or (is_named(text, {self.name}) and self._tells_own(text))

    def _is_theirs(self, who: str | None, time: datetime) -> bool:
        if who is not None:
            return key_of(who) == self.name
        is_before_name = any(span.start <= time <= span.end for span in self.nameless)
        return is_before_name or time in self.times or self.name == key_of(None)

    # ---------- each thing that is kept ----------

    def may_be_in(self, kept: str) -> bool:
        """Tell quickly whether saved text can hold any of it."""
        kept = kept.casefold()
        beginnings = {word.removesuffix("s")[:3] for word in self.words | self.about}
        beginnings |= {quoted(message)[3:-3].casefold() for message in self.messages}
        return any(one in kept for one in beginnings)

    def moment(self, moment: Moment) -> Moment:
        """Return a moment without it."""
        event, heard, reply = moment.situation.event, moment.heard, moment.reply
        who = (event.who or SOMEONE) if event.message is not None else None
        told = [event.message, event.seen, reply.text if reply else None, *([heard.gist, heard.own_fault_what] if heard else [])]
        told += [one.text for one in heard.facts] if heard else []
        is_request = event.message == REQUEST
        if is_theirs := who is not None and self._is_theirs(event.who, moment.time):
            who = self.name
        update: dict[str, object] = {}
        if is_theirs and not is_request and (moment.time in self.times or any(map(self._tells_own, told))):
            silent = event.model_copy(update={"message": FORGOTTEN, "seen": None, "facts": ()})
            update["situation"] = moment.situation.model_copy(update={"event": silent})
            if heard:
                update["heard"] = heard.model_copy(
                    update={"gist": "", "room_told": "", "facts": (), "forget": (), "own_fault_what": "", "about_others": ()},
                )
            if reply and reply.text:
                update["reply"] = reply.model_copy(update={"text": FORGOTTEN})
        elif reply and reply.text and (self._tells_own(reply.text) if is_theirs else who is None and self._tells_unowned(reply.text)):
            is_dutch = heard is not None and heard.language == "Dutch"
            answer = (GONE_DUTCH if is_dutch else GONE) if is_request else FORGOTTEN  # an answer to a request is still to be heard
            update["reply"] = reply.model_copy(update={"text": answer})
        kept = {
            "reasons": tuple(text for text in moment.reasons if not self._quotes(text, who, event.message)),
            "opinion": tuple(text for text in moment.opinion if not self._quotes(text, who, event.message)),
            "recalled": tuple(one.model_copy(update={"memory": self.memory(one.memory)}) for one in moment.recalled),
            "mood_before": self._mood(moment.mood_before),
            "mood_after": self._mood(moment.mood_after),
        }
        update |= {name: value for name, value in kept.items() if value != getattr(moment, name)}
        return moment.model_copy(update=update) if update else moment

    def memory(self, memory: Memory) -> Memory:
        """Return a memory without the records that tell it. Its story was told from all of them, so it goes too."""
        records = in_records(memory.facts)
        kept = [place for record in records if not self._is_told_in([memory.facts[place] for place in record]) for place in record]
        facts = tuple(memory.facts[place] for place in kept)
        is_theirs = {key_of(name) for name in memory.who or (None,)} == {self.name}  # and nobody else was there
        if facts == memory.facts and not (is_theirs and self._tells_own(memory.story)):
            return memory
        owners = tuple(memory.owners[place] for place in kept) if memory.owners else ()
        return memory.model_copy(update={"facts": facts, "owners": owners, "story": ""})

    def _is_told_in(self, record: Sequence[str]) -> bool:
        speaker = owner_of(record[0])
        if speaker == self.name:
            return any(map(self._tells_own, record))
        if speaker == key_of(None):
            return any(message in record[0] for message in self.messages)
        return record[0].startswith(PHOTO) and self._tells_unowned(record[0])

    def turn(self, turn: OwnTurn) -> OwnTurn:
        """Return a turn of its own without it."""

        def cleaned(act: Act) -> Act:
            is_for_others = bool(act.to) and key_of(act.to) in self.others
            tells = self._tells_of_them if is_for_others else self._tells_own if key_of(act.to) == self.name else self._tells_unowned
            # What a note of its own is about can stand in its name alone, and then the rest of it tells it as well
            if act.action in {"change_mind", "let_go_of"} and tells(" ".join((act.to, act.thought, act.text))):
                return act.model_copy(update={"thought": "", "to": "", "text": FORGOTTEN})
            fields = ("thought", "text", "result")
            is_theirs = tells(" ".join(getattr(act, field) for field in fields))  # a thought seldom repeats the name
            update = {field: FORGOTTEN for field in fields if is_theirs and self._tells_own(getattr(act, field))}
            return act.model_copy(update=update) if update else act

        after = turn.model_copy(update={
            "acts": tuple(map(cleaned, turn.acts)),
            **{field: FORGOTTEN for field in ("woke_because", "why") if self._tells_unowned(getattr(turn, field))},
        })
        return turn if after == turn else after

    def state(self, state: LifeState) -> LifeState:
        """Return the state without it."""
        talk = self._lines(state.talk)
        gone = {line.time for line in state.talk if line not in talk and line.speaker == "person"}
        return state.model_copy(update={
            "talk": talk,
            "talk_began": state.talk_began if talk else None,
            "exchanges": self._lines(state.exchanges),
            "talked": state.talked.model_copy(update={"to_answer": self._lines(state.talked.to_answer)}),
            "side_talks": {name: self._lines(lines) for name, lines in state.side_talks.items()},
            "diary": tuple(line for line in state.diary if not self._tells_unowned(line.text)),
            "untold": tuple(line for line in state.untold if not self._tells_unowned(line.text)),
            "wakes_because": "" if self._tells_unowned(state.wakes_because) else state.wakes_because,
            "mood": self._mood(state.mood, gone),
            "opinions": tuple(map(self._opinion, state.opinions)),
            "looks": tuple(one for one in state.looks if not self._is_shown(one)),
            "awaited": tuple(one for one in state.awaited if self._lines(one.lines) == one.lines),
            "games": cleaned_games(state.games, self._lines, self.name if self.has_score else None),
            "own_mind": without_notes(state.own_mind, self._tells_unowned),
            "later": without_left_open(state.later, self._is_told_with),
            "jokes": without_jokes(state.jokes, self._is_told_with),
            "lies": tuple(
                one for one in state.lies if not self._is_told_with(one.to, (one.time,), one.said) and not self._tells_unowned(one.truth)
            ),
            "room": without_told(state.room, lambda one: key_of(one.by) == self.name and (one.time in self.times or self._tells(one.text))),
        })

    def _is_told_with(self, who: str, times: Sequence[datetime], words: str) -> bool:
        """Tell whether something that is kept as somebody's words tells it."""
        if key_of(who) == self.name:
            return any(time.astimezone(UTC) in self.times for time in times) or self._tells_own(words)
        return self._tells_of_them(words)

    def _is_shown(self, look: Look) -> bool:
        """Tell whether how it looked on a photo was shown with it, or tells it."""
        if self._is_theirs(look.by, look.time):
            return look.time in self.times or self._tells(look.text)
        return look.by is None and self._tells_unowned(look.text)

    def _lines(self, lines: Sequence[Exchange]) -> tuple[Exchange, ...]:
        """Leave out the messages that tell it, with their answers, which have the same time."""

        def is_theirs(line: Exchange) -> bool:
            return self._is_theirs(line.who, line.time) if line.who or line.speaker == "person" else False

        times = {line.time for line in lines if is_theirs(line) and (line.time in self.times or self._tells_own(line.text))}

        def is_gone(line: Exchange) -> bool:
            if line.who is None and line.speaker != "person":
                return line.time in times or (line.speaker == "plant" and self._tells_unowned(line.text))
            return line.time in times and is_theirs(line)

        return tuple(line for line in lines if not is_gone(line))

    def _mood(self, mood: MoodState, gone: Collection[datetime] = ()) -> MoodState:
        """Return a mood without what tells it, and without their trouble if they told it then. `gone` holds more such times."""

        def cleaned(episode: Episode) -> Episode:
            facts = tuple(fact for fact in episode.facts if not (fact.startswith(PHOTO) and self._tells_unowned(fact)))
            return episode if facts == episode.facts else episode.model_copy(update={"facts": facts})

        def is_gone(one: Concern) -> bool:
            return any(time.astimezone(UTC) in self.times or time in gone for time in (one.time, *one.also))

        theirs = mood.concerns.get(self.name, ())
        if any(map(is_gone, theirs)):
            # What they said more of it goes too, but not something far worse. An older one has faded, so what counts is how bad it was
            most = SAME_TROUBLE * max(one.told for one in theirs if is_gone(one))
            left = tuple(one for one in theirs if one.told > most)
            others = {who: told for who, told in mood.concerns.items() if who != self.name}
            mood = mood.model_copy(update={"concerns": others | ({self.name: left} if left else {})})
        episodes = tuple(map(cleaned, mood.episodes))
        return mood if episodes == mood.episodes else mood.model_copy(update={"episodes": episodes})

    def _opinion(self, opinion: Opinion) -> Opinion:
        if key_of(opinion.name) != self.name:
            told = tuple(
                one for one in opinion.told if key_of(one.teller) != self.name or not (one.time in self.times or self._tells_own(one.what))
            )
            is_told = opinion.view is not None and is_named(opinion.view, {self.name}) and self._tells_own(opinion.view)
            return opinion.model_copy(update={"told": told, "view": None if is_told else opinion.view})

        def cleaned[T](kept: Sequence[T]) -> tuple[T, ...]:
            return tuple(
                one.model_copy(update={"what": FORGOTTEN}) if one.time in self.times or self._tells_own(one.what) else one for one in kept
            )

        return opinion.model_copy(update={
            "known": tuple(one for one in opinion.known if same(one.text) not in self.facts and not shares(self.words, one.text)),
            "experiences": cleaned(opinion.experiences),
            "hurts": cleaned(opinion.hurts),
            "regrets": cleaned(opinion.regrets),
            "told": tuple(one for one in opinion.told if not self._tells_own(one.what)),
            "view": None if self._tells_own(opinion.view) else opinion.view,
        })


def in_quotes(message: str) -> str:
    """Return the beginning of a message as it stands in quotes; a short one with its end, so that it is no part of a longer one."""
    return quoted(message)[:COMPARED]
