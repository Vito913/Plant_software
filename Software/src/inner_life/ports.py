"""What the inner life needs from outside. Everything here is passed in, so tests need no network."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .types import (
    Exchange,
    Heard,
    Intent,
    Judgement,
    LifeState,
    Memory,
    ModelReply,
    Moment,
    OwnTurn,
    Reading,
    ReplyJudgement,
    Sensor,
    Shape,
    Tone,
)

if TYPE_CHECKING:
    from .forgetting import Forgetting


class ServiceError(Exception):
    """A judge, language model or similarity model could not answer. The caller falls back or stays silent."""


class JudgeInput(Shape):
    """What a judge sees. It never sees the feelings of memories, which count only in the appraisal.

    Attributes:
        facts: Neutral sentences about the event and the body
        needs: Reliable needs in words, such as "water: not met for 5 hours, worsening"
        message: A person's words, if any
        memories: Facts of recalled memories, one text per memory
        recent: Neutral sentences on the last days, for judging how unexpected this is
        reply: The plant's reply; only given to a judge with `reads = "reply"`
        words: What the message does to the plant, -1 to 1, when a listener has already found out
        lean: What an older hurt or earlier events like this add to that
        caused_by: Who or what brought it about, when that is known; a judge finds it out by itself otherwise
        intent: How much harm somebody meant
        blame: How much of the harm is somebody's fault and can be answered, 0 to 1
    """

    facts: tuple[str, ...]
    needs: tuple[str, ...] = ()
    message: str | None = None
    memories: tuple[str, ...] = ()
    recent: tuple[str, ...] = ()
    reply: str | None = None
    words: float | None = None
    lean: float = 0.0
    caused_by: Literal["person", "nature", "unknown"] | None = None
    intent: Intent | None = None
    blame: float | None = None


class Judge(Protocol):
    """Answers fixed, typed questions. Raises ServiceError when it cannot."""

    name: str
    reads: Literal["situation", "reply"]  # "reply": can judge only after the plant has spoken

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Judge what the situation means to the plant."""
        ...

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Judge how the plant deals with the situation in `given.reply`."""
        ...

    def judge_tone(self, text: str) -> Tone:
        """Judge how pleasant a text sounds."""
        ...


class LanguageModel(Protocol):
    """Writes text. Raises ServiceError when it cannot."""

    name: str

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        """Answer one prompt."""
        ...


class FormFiller(Protocol):
    """A language model that fills in a form. Raises ServiceError when it cannot."""

    name: str

    def fill(self, system: str, prompt: str, form: dict[str, Any], *, max_tokens: int = 500) -> dict[str, Any]:
        """Return an object that follows a JSON schema."""
        ...


class Listener(Protocol):
    """Finds out what a person's words mean to the plant. Always answers."""

    name: str

    def listen(
        self, message: str, talk: Sequence[Exchange], who: str | None, *, known: Sequence[str] = (), now: datetime | None = None,
        room: Mapping[str, bool] | None = None, to: str | None = None,
    ) -> Heard:
        """Read a message, given the talk before it, who says it, what is known of their life, and the local time.

        `room` holds the plant's guesses about its room, only when the words can be about them, and whether it asked about each.
        `to` is the other person whom the message answers or tags.
        """
        ...


class Thing(Shape):
    """Something in the plant's surroundings that it can use. `waters` names the states that give it water."""

    name: str
    what: str
    states: tuple[str, ...]
    now: str | None = None
    waters: tuple[str, ...] = ()


class World(Protocol):
    """What the plant can do outside itself."""

    def things(self) -> tuple[Thing, ...]:
        """Return what there is to use."""
        ...

    def use(self, name: str, state: str) -> tuple[bool, str]:
        """Bring a thing into a state; return whether that worked, and what happened in one sentence."""
        ...


class Messenger(Protocol):
    """Reaches the other plants that this one can talk with."""

    def names(self) -> tuple[str, ...]:
        """Return the names of the plants that can be reached."""
        ...

    def say(self, name: str, text: str) -> tuple[bool, str]:
        """Say something to another plant; return whether it arrived, and its answer or why there is none."""
        ...


class Group(Protocol):
    """People who are together in one place, such as a channel, and whom the plant can reach there without talking to one of them."""

    def said(self) -> tuple[str, ...]:
        """Return what they said lately, each beginning with its number."""
        ...

    def emoji(self) -> tuple[str, ...]:
        """Return the emoji that the plant can give."""
        ...

    def react(self, place: str, emoji: str) -> tuple[bool, str]:
        """Put an emoji on what has this number; return whether that worked, and what came of it."""
        ...

    def why_no_question(self) -> str | None:
        """Tell why it cannot ask everybody something now, None when it can."""
        ...

    def ask(self, question: str, choices: tuple[str, ...]) -> None:
        """Get a question ready, to go out with the words themselves."""
        ...

    def show(self, text: str) -> None:
        """Show a line of its own under its name for some hours."""
        ...


class Embedder(Protocol):
    """Turns texts into vectors of length 1, so that a dot product is their similarity."""

    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text."""
        ...


class ReadingHistory(Protocol):
    """Past readings."""

    def latest(self, before: datetime) -> Reading | None:
        """Return the newest reading at or before a time."""
        ...

    def between(self, start: datetime, end: datetime) -> list[Reading]:
        """Return the readings from start up to and including end, oldest first."""
        ...

    def value_at(self, sensor: Sensor, time: datetime, *, within_minutes: float = 30) -> float | None:
        """Return the value of one sensor closest to a time, or None when there is none that close."""
        ...


class LifeStore(ReadingHistory, Protocol):
    """One life on disk. It can only open the life it was made for."""

    life_id: str
    memory_reads: int  # memories returned since opening; proves in the lab that memory was used
    memory_writes: int

    def add_reading(self, reading: Reading) -> bool:
        """Store a reading; False when this message was already stored."""
        ...

    def load_state(self) -> LifeState | None:
        """Return the state after the last complete moment, None for a new life."""
        ...

    def memories(self) -> list[Memory]:
        """Return every memory."""
        ...

    def save_moment(
        self,
        moment: Moment,
        state: LifeState,
        *,
        new_memories: Sequence[Memory] = (),
        refreshed: Sequence[Memory] = (),
    ) -> None:
        """Save a moment with its new state and memories in one transaction: all of it, or nothing."""
        ...

    def save_turn(self, turn: OwnTurn, state: LifeState) -> None:
        """Save what the plant did in its own time with its new state: both, or nothing."""
        ...

    def save_state(self, state: LifeState) -> None:
        """Save a state that changed between moments."""
        ...

    def forget(self, gone: "Forgetting", state: LifeState) -> None:
        """Take what somebody wants forgotten out of all memories, moments and turns, and save the new state."""
        ...

    def turns(self, limit: int) -> list[OwnTurn]:
        """Return the last turns of its own, oldest first."""
        ...

    def moments(self, start: datetime | None = None, end: datetime | None = None) -> list[Moment]:
        """Return saved moments, oldest first."""
        ...
