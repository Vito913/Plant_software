"""Whom the plant waits for: after its question, or words that gave somebody the turn, their next words are for it.

Without this, somebody who takes hours to answer in a channel with everybody would seem to talk with others: the talk is over by
then, and nothing in "no, you go first" tells for whom it is.
"""

from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
import re
from typing import Final

from .games import going_on
from .opinions import SOMEONE, key_of
from .types import Awaited, Event, Exchange, Heard, LifeState, Reply

WAITS: Final = timedelta(hours=12)
MOST: Final = 5  # people for whom it waits at once
AT_END: Final = re.compile(r"\?[^\w?.!]*$")
GIVES_TURN: Final = re.compile(
    r"\byour (?:turn|move|go|guess)\b|\b(?:you|u) (?:can |may |should |could )?(?:go(?: first| ahead)|start|begin|first)\b|"
    r"\bafter you\b|\bwhen(?:ever)? you(?: are|'re) ready\b|\bready when you are\b|"
    r"\bjouw beurt\b|\bjij (?:mag )?(?:eerst|begint|begin|beginnen|start)\b|\bbegin jij\b|\bga jij eerst\b",
    re.IGNORECASE,
)


def leaves_the_turn(text: str) -> bool:
    """Tell whether words of the plant end with a question, or say that the other may go."""
    plain = text.replace("\u2019", "'")
    return AT_END.search(plain) is not None or GIVES_TURN.search(plain) is not None


def awaited(state: LifeState, who: str | None, now: datetime) -> Awaited | None:
    """Return what the plant said to somebody that is still to be answered. Whoever has no name can be anybody."""
    if key_of(who) == key_of(SOMEONE):
        return None
    return next((one for one in state.awaited if key_of(one.who) == key_of(who) and timedelta(0) <= now - one.time <= WAITS), None)


def with_talk(state: LifeState, event: Event, now: datetime, *, is_open: bool) -> LifeState:
    """Bring back the lines that are still to be answered when somebody speaks and they are no longer in the talk.

    `is_open` tells that they speak in the channel. Words to another person bring back nothing.
    """
    one = awaited(state, event.who, now) if is_open and event.message is not None and event.to is None else None
    if one is None or any(line.time == one.time for line in state.talk):
        return state
    talk = tuple(sorted((*one.lines, *state.talk), key=lambda line: line.time))
    return state.model_copy(update={"talk": talk, "talk_began": state.talk_began or now})


def with_lines(those: Iterable[Awaited], change: Callable[[Iterable[Exchange]], tuple[Exchange, ...]]) -> tuple[Awaited, ...]:
    """Return them with each line as `change` makes it."""
    return tuple(one.model_copy(update={"lines": change(one.lines)}) for one in those)


def answers_it(state: LifeState, event: Event, heard: Heard) -> bool:
    """Tell whether words in the channel are surely the answer: nobody else spoke since, and they are not for anybody else.

    A game has its own rules for what is a move, and words that begin or end with the name of another person can be to them; then
    the listener decides.
    """
    one = awaited(state, event.who, event.time)
    if one is None or not one.is_next or event.to is not None or heard.asks_everybody:
        return False
    return going_on(state, event.who, event.time, is_open=True) is None and not _calls_another(state, event)


def _calls_another(state: LifeState, event: Event) -> bool:
    words, key = re.findall(r"\w+", (event.message or "").casefold()), key_of(event.who)
    others = [key_of(one.name) for one in state.opinions if one.kind == "person" and key_of(one.name) != key]
    names = [name for one in others if (name := re.findall(r"\w+", one))]
    return any(words[: len(name)] == name or words[-len(name) :] == name for name in names)


def after_words(
    state: LifeState, who: str | None, reply: Reply | None, heard: Heard | None, now: datetime, *, is_beside: bool,
) -> LifeState:
    """Keep for whom it waits after words in the channel. The lines of this moment are in the talk already.

    A sign in place of an answer leaves open what was open. Words that were not for it end nothing, but then others talk too.
    """
    kept = [one for one in state.awaited if timedelta(0) <= now - one.time <= WAITS]
    is_settled = not is_beside and ((reply is not None and bool(reply.text)) or (heard is not None and heard.leaves))
    if is_settled:
        kept = [one for one in kept if key_of(one.who) != key_of(who)]
    kept = [one.model_copy(update={"is_next": False}) if is_beside or key_of(one.who) != key_of(who) else one for one in kept]
    lines: tuple[Exchange, ...] = tuple(line for line in state.talk if line.time == now and line.speaker != "surroundings")
    is_open = is_settled and reply is not None and reply.text is not None and leaves_the_turn(reply.text)
    if is_open and who and lines and not (heard is not None and heard.leaves):
        kept.append(Awaited(who=who, time=now, lines=lines))
    return state.model_copy(update={"awaited": tuple(kept[-MOST:])})
