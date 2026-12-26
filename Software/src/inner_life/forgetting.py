"""Forgetting on request: takes what a person wants forgotten out of everything that was kept, not only out of what is known.

It goes by records: one message with its photo and answer is one record. A record of that person goes as a whole when it is
from a time at which the fact was told, or when it shares a word with it that says what it is about. That can take more of
their own words than needed, never those of somebody else. What the plant wrote or said to nobody in particular goes too,
unless it names another person.
"""

from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from typing import Final, NamedTuple, Self

from .games import cleaned as cleaned_games
from .jokes import without as without_jokes
from .knowing import FORGOTTEN, about_words, is_named, same, shares
from .later import without as without_left_open
from .opinions import SOMEONE, key_of
from .own_mind import without as without_notes
from .reasons import quoted
from .room import without_told
from .talk import PHOTO, in_records, owner_of
from .types import Act, Episode, Exchange, Known, LifeState, Look, Memory, Moment, MoodState, Opinion, OwnTurn, Span

REQUEST: Final = "(asked for something to be forgotten)"
GONE: Final = "It is forgotten."
GONE_DUTCH: Final = "Het is vergeten."
COMPARED: Final = 100  # letters, because words are kept cut to different lengths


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

    # ---------- which texts tell it ----------

    def _tells(self, text: str | None) -> bool:
        return bool(text) and (shares(self.words, text) or any(message in text for message in self.messages))

    def _tells_unowned(self, text: str | None) -> bool:
        """Tell whether a text that is nobody's record tells it. If it names only somebody else, it is about them."""
        return self._tells(text) and (is_named(text or "", {self.name}) or not is_named(text or "", self.others))

    def _tells_of_them(self, text: str) -> bool:
        """Tell whether words for somebody else tell it: they name whoever asks, or can only mean them."""
        is_meant = not self.alike and not is_named(text, self.others)
        return self._tells(text) and (is_named(text, {self.name}) or is_meant)

    def _quotes(self, text: str, who: str | None) -> bool:
        """Tell whether an explanation in the record of `who` brings it up. What somebody said or did stands in quotes there."""
        if '"' not in text:
            return False
        if who is None:
            return self._tells_unowned(text)
        if key_of(who) == self.name:
            return self._tells(text)
        if key_of(who) in self.alike:
            return False
        return any(one in text for one in self.messages) or (is_named(text, {self.name}) and self._tells(text))

    def _is_theirs(self, who: str | None, time: datetime) -> bool:
        if who is not None:
            return key_of(who) == self.name
        is_before_name = any(span.start <= time <= span.end for span in self.nameless)
        return is_before_name or time in self.times or self.name == key_of(None)

    # ---------- each thing that is kept ----------

    def may_be_in(self, kept: str) -> bool:
        """Tell quickly whether saved text can hold any of it."""
        kept = kept.casefold()
        beginnings = {word.removesuffix("s")[:3] for word in self.words} | {quoted(message)[3:-3].casefold() for message in self.messages}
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
        if is_theirs and not is_request and (moment.time in self.times or any(map(self._tells, told))):
            silent = event.model_copy(update={"message": FORGOTTEN, "seen": None, "facts": ()})
            update["situation"] = moment.situation.model_copy(update={"event": silent})
            if heard:
                update["heard"] = heard.model_copy(
                    update={"gist": "", "room_told": "", "facts": (), "forget": (), "own_fault_what": "", "about_others": ()},
                )
            if reply and reply.text:
                update["reply"] = reply.model_copy(update={"text": FORGOTTEN})
        elif reply and reply.text and (self._tells(reply.text) if is_theirs else who is None and self._tells_unowned(reply.text)):
            is_dutch = heard is not None and heard.language == "Dutch"
            answer = (GONE_DUTCH if is_dutch else GONE) if is_request else FORGOTTEN  # an answer to a request is still to be heard
            update["reply"] = reply.model_copy(update={"text": answer})
        kept = {
            "reasons": tuple(text for text in moment.reasons if not self._quotes(text, who)),
            "opinion": tuple(text for text in moment.opinion if not self._quotes(text, who)),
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
        if facts == memory.facts and not (is_theirs and self._tells(memory.story)):
            return memory
        owners = tuple(memory.owners[place] for place in kept) if memory.owners else ()
        return memory.model_copy(update={"facts": facts, "owners": owners, "story": ""})

    def _is_told_in(self, record: Sequence[str]) -> bool:
        speaker = owner_of(record[0])
        if speaker == self.name:
            return any(map(self._tells, record))
        if speaker == key_of(None):
            return any(message in record[0] for message in self.messages)
        return record[0].startswith(PHOTO) and self._tells_unowned(record[0])

    def turn(self, turn: OwnTurn) -> OwnTurn:
        """Return a turn of its own without it."""

        def cleaned(act: Act) -> Act:
            is_for_others = bool(act.to) and key_of(act.to) in self.others
            tells = self._tells_of_them if is_for_others else self._tells if key_of(act.to) == self.name else self._tells_unowned
            # What a note of its own is about can stand in its name alone, and then the rest of it tells it as well
            if act.action in {"change_mind", "let_go_of"} and tells(" ".join((act.to, act.thought, act.text))):
                return act.model_copy(update={"thought": "", "to": "", "text": FORGOTTEN})
            fields = ("thought", "text", "result")
            is_theirs = tells(" ".join(getattr(act, field) for field in fields))  # a thought seldom repeats the name
            update = {field: FORGOTTEN for field in fields if is_theirs and self._tells(getattr(act, field))}
            return act.model_copy(update=update) if update else act

        after = turn.model_copy(update={
            "acts": tuple(map(cleaned, turn.acts)),
            **{field: FORGOTTEN for field in ("woke_because", "why") if self._tells_unowned(getattr(turn, field))},
        })
        return turn if after == turn else after

    def state(self, state: LifeState) -> LifeState:
        """Return the state without it."""
        talk = self._lines(state.talk)
        return state.model_copy(update={
            "talk": talk,
            "talk_began": state.talk_began if talk else None,
            "exchanges": self._lines(state.exchanges),
            "talked": state.talked.model_copy(update={"to_answer": self._lines(state.talked.to_answer)}),
            "side_talks": {name: self._lines(lines) for name, lines in state.side_talks.items()},
            "diary": tuple(line for line in state.diary if not self._tells_unowned(line.text)),
            "untold": tuple(line for line in state.untold if not self._tells_unowned(line.text)),
            "wakes_because": "" if self._tells_unowned(state.wakes_because) else state.wakes_because,
            "mood": self._mood(state.mood),
            "opinions": tuple(map(self._opinion, state.opinions)),
            "looks": tuple(one for one in state.looks if not self._is_shown(one)),
            "games": cleaned_games(state.games, self._lines, self.name if self.has_score else None),
            "own_mind": without_notes(state.own_mind, self._tells_unowned),
            "later": without_left_open(state.later, self._is_told_with),
            "jokes": without_jokes(state.jokes, self._is_told_with),
            "room": without_told(state.room, lambda one: key_of(one.by) == self.name and (one.time in self.times or self._tells(one.text))),
        })

    def _is_told_with(self, who: str, times: Sequence[datetime], words: str) -> bool:
        """Tell whether something that is kept as somebody's words tells it."""
        if key_of(who) == self.name:
            return any(time.astimezone(UTC) in self.times for time in times) or self._tells(words)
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

        times = {line.time for line in lines if is_theirs(line) and (line.time in self.times or self._tells(line.text))}

        def is_gone(line: Exchange) -> bool:
            if line.who is None and line.speaker != "person":
                return line.time in times or (line.speaker == "plant" and self._tells_unowned(line.text))
            return line.time in times and is_theirs(line)

        return tuple(line for line in lines if not is_gone(line))

    def _mood(self, mood: MoodState) -> MoodState:
        def cleaned(episode: Episode) -> Episode:
            facts = tuple(fact for fact in episode.facts if not (fact.startswith(PHOTO) and self._tells_unowned(fact)))
            return episode if facts == episode.facts else episode.model_copy(update={"facts": facts})

        episodes = tuple(map(cleaned, mood.episodes))
        return mood if episodes == mood.episodes else mood.model_copy(update={"episodes": episodes})

    def _opinion(self, opinion: Opinion) -> Opinion:
        if key_of(opinion.name) != self.name:
            told = tuple(
                one for one in opinion.told if key_of(one.teller) != self.name or not (one.time in self.times or self._tells(one.what))
            )
            is_told = opinion.view is not None and is_named(opinion.view, {self.name}) and self._tells(opinion.view)
            return opinion.model_copy(update={"told": told, "view": None if is_told else opinion.view})

        def cleaned[T](kept: Sequence[T]) -> tuple[T, ...]:
            return tuple(
                one.model_copy(update={"what": FORGOTTEN}) if one.time in self.times or self._tells(one.what) else one for one in kept
            )

        return opinion.model_copy(update={
            "known": tuple(one for one in opinion.known if same(one.text) not in self.facts and not shares(self.words, one.text)),
            "experiences": cleaned(opinion.experiences),
            "hurts": cleaned(opinion.hurts),
            "regrets": cleaned(opinion.regrets),
            "told": tuple(one for one in opinion.told if not self._tells(one.what)),
            "view": None if self._tells(opinion.view) else opinion.view,
        })


def in_quotes(message: str) -> str:
    """Return the beginning of a message as it stands in quotes; a short one with its end, so that it is no part of a longer one."""
    return quoted(message)[:COMPARED]
