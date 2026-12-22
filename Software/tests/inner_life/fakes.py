"""Stand-ins for everything outside the inner life, and short ways to make its shapes."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal
import zlib

from src.inner_life.forgetting import Forgetting
from src.inner_life.ports import JudgeInput, ServiceError, Thing
from src.inner_life.types import (
    BodyState,
    Event,
    EventKind,
    Fact,
    Judgement,
    LifeState,
    Memory,
    ModelReply,
    Moment,
    Need,
    NeedState,
    OwnTurn,
    Pad,
    Reading,
    ReplyJudgement,
    Sensor,
    SensorStatus,
    Situation,
    Tone,
)

NOON = datetime(2025, 6, 1, 10, tzinfo=UTC)  # noon in Amsterdam
AFRAID = Pad(pleasure=-0.64, arousal=0.6, dominance=-0.42)
HAPPY = Pad(pleasure=0.46, arousal=0.2, dominance=0.15)
FINE: dict[Sensor, float] = {
    Sensor.TEMPERATURE: 22.0,
    Sensor.HUMIDITY: 55.0,
    Sensor.SOIL_MOISTURE: 35.0,
    Sensor.LIGHT: 1000.0,
    Sensor.SHOCKS: 0.0,
}


def make_reading(time: datetime = NOON, **values: float | None) -> Reading:
    """A comfortable reading, changed by sensor name: `make_reading(soil_moisture=3)`. None means failed."""
    wanted = {**FINE, **{Sensor(name): value for name, value in values.items()}}
    return Reading(
        time=time,
        received_at=time,
        values={sensor: value for sensor, value in wanted.items() if value is not None},
        status={sensor: SensorStatus.FAILED if value is None else SensorStatus.OK for sensor, value in wanted.items()},
    )


def make_body(time: datetime = NOON, *, gut: Pad | None = None, gut_strength: float = 0.0, **comfort: float) -> BodyState:
    """A body that is well except for the needs given: `make_body(water=0.1)`."""
    needs = tuple(
        NeedState(need=need, comfort=comfort.get(need, 1.0), side="too_little" if comfort.get(need, 1.0) < 1 else "right") for need in Need
    )
    return BodyState(time=time, needs=needs, facts=(), gut=gut or Pad(), gut_strength=gut_strength)


def make_situation(
    text: str = "Soil moisture is 3%.",
    *,
    kind: EventKind = EventKind.NEED_UNMET,
    time: datetime = NOON,
    message: str | None = None,
    body: BodyState | None = None,
) -> Situation:
    """A situation with one fact."""
    event = Event(kind=kind, time=time, facts=(Fact(text=text),), message=message)
    return Situation(time=time, event=event, body=body or make_body(time))


def make_memory(id_: str = "m1", *, time: datetime = NOON, feeling: Pad = AFRAID, **changes: object) -> Memory:
    """A memory of dry soil, changed by field name."""
    fields: dict[str, object] = {
        "id": id_,
        "time": time,
        "kind": "episode",
        "event_kind": EventKind.NEED_UNMET,
        "facts": ("Soil moisture is 3%.",),
        "needs": {Need.WATER: 0.1},
        "before": Pad(),
        "peak": feeling,
        "end": feeling,
        "emotion": "frightened",
        "importance": 0.8,
        "story": "The soil was dry and nobody came.",
        "last_recalled": time,
    }
    return Memory.model_validate({**fields, **changes})


class FakeJudge:
    """Gives fixed answers and keeps what it was asked. Set `broken` to make it unreachable."""

    def __init__(self, *, reads: Literal["situation", "reply"] = "situation", tone: float = 0.0, **answers: object) -> None:
        self.name = "fake-judge"
        self.reads: Literal["situation", "reply"] = reads
        self.answers = answers
        self.tone = tone
        self.reply_answers: dict[str, float] = {}
        self.asked: list[JudgeInput] = []
        self.toned: list[str] = []
        self.broken = False

    def _check(self) -> None:
        if self.broken:
            msg = "judge unreachable"
            raise ServiceError(msg)

    def judge_situation(self, given: JudgeInput) -> Judgement:
        self._check()
        self.asked.append(given)
        neutral = {"unexpected": 0, "helps": 0, "relief": 1, "matters": 0, "cause": "unknown", "emotion": "neutral"}
        return Judgement.model_validate({**neutral, **self.answers, "judge": self.name})

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        self._check()
        self.asked.append(given)
        return ReplyJudgement(**self.reply_answers, judge=self.name)

    def judge_tone(self, text: str) -> Tone:
        self._check()
        self.toned.append(text)
        return Tone(pleasure=self.tone, judge=self.name)


class FakeModel:
    """Writes fixed text, or what a function makes of (system, prompt). Set `broken` to make it unreachable."""

    def __init__(self, text: str | Callable[[str, str], str] = "I notice it.") -> None:
        self.name = "fake-model"
        self.text = text
        self.prompts: list[tuple[str, str]] = []
        self.broken = False

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        if self.broken:
            msg = "model unreachable"
            raise ServiceError(msg)
        self.prompts.append((system, prompt))
        text = self.text if isinstance(self.text, str) else self.text(system, prompt)
        return ModelReply(text=text, model=self.name, tokens_in=len(prompt) // 4, tokens_out=min(len(text) // 4, max_tokens))


class FakeMind:
    """Fills in forms with what it was given, one after the other; the last one stays."""

    name = "fake-mind"

    def __init__(self, *forms: dict[str, object]) -> None:
        self.forms = list(forms)
        self.prompts: list[tuple[str, str]] = []
        self.broken = False

    def fill(self, system: str, prompt: str, form: dict[str, object], *, max_tokens: int = 500) -> dict[str, object]:
        if self.broken:
            msg = "model unreachable"
            raise ServiceError(msg)
        self.prompts.append((system, prompt))
        given = self.forms.pop(0) if len(self.forms) > 1 else self.forms[0]
        return {"thought": "", "action": "sleep", "to": "", "text": "", "minutes": 30} | given


class FakeWorld:
    """A lamp that can be switched."""

    def __init__(self) -> None:
        self.lamp = "off"

    def things(self) -> tuple[Thing, ...]:
        return (Thing(name="lamp", what="shines on your leaves", states=("on", "off"), now=self.lamp),)

    def use(self, name: str, state: str) -> tuple[bool, str]:
        self.lamp = state
        return True, f"The {name} is {state}."


class WordEmbedder:
    """Bag of words: texts that share words are similar."""

    name = "fake-words"
    size = 512

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.size
            for word in text.lower().split():
                vector[zlib.crc32(word.strip(".,!?").encode()) % self.size] += 1.0
            length = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / length for value in vector])
        return vectors


class FakeStore:
    """A life in memory."""

    def __init__(self, readings: Sequence[Reading] = (), memories: Sequence[Memory] = (), life_id: str = "test") -> None:
        self.life_id = life_id
        self.readings = sorted(readings, key=lambda reading: reading.time)
        self.kept = {memory.id: memory for memory in memories}
        self.state: LifeState | None = None
        self.saved: list[Moment] = []
        self.saved_turns: list[OwnTurn] = []
        self.memory_reads = 0
        self.memory_writes = 0

    def latest(self, before: datetime) -> Reading | None:
        return next((reading for reading in reversed(self.readings) if reading.time <= before), None)

    def between(self, start: datetime, end: datetime) -> list[Reading]:
        return [reading for reading in self.readings if start <= reading.time <= end]

    def value_at(self, sensor: Sensor, time: datetime, *, within_minutes: float = 30) -> float | None:
        span = timedelta(minutes=within_minutes)
        near = [reading for reading in self.between(time - span, time + span) if sensor in reading.values]
        return min(near, key=lambda reading: abs(reading.time - time)).values[sensor] if near else None

    def add_reading(self, reading: Reading) -> bool:
        if any((old.time, old.boot, old.sequence) == (reading.time, reading.boot, reading.sequence) for old in self.readings):
            return False
        self.readings = sorted([*self.readings, reading], key=lambda item: item.time)
        return True

    def load_state(self) -> LifeState | None:
        return self.state

    def memories(self) -> list[Memory]:
        self.memory_reads += len(self.kept)
        return list(self.kept.values())

    def save_moment(
        self,
        moment: Moment,
        state: LifeState,
        *,
        new_memories: Sequence[Memory] = (),
        refreshed: Sequence[Memory] = (),
    ) -> None:
        self.saved.append(moment)
        self.state = state
        self.kept |= {memory.id: memory for memory in (*new_memories, *refreshed)}
        self.memory_writes += len(new_memories)

    def save_turn(self, turn: OwnTurn, state: LifeState) -> None:
        self.saved_turns.append(turn)
        self.state = state

    def save_state(self, state: LifeState) -> None:
        self.state = state

    def forget(self, gone: Forgetting, state: LifeState) -> None:
        self.kept = {id_: gone.memory(memory) for id_, memory in self.kept.items()}
        self.saved = list(map(gone.moment, self.saved))
        self.saved_turns = list(map(gone.turn, self.saved_turns))
        self.state = state

    def turns(self, limit: int) -> list[OwnTurn]:
        return self.saved_turns[max(0, len(self.saved_turns) - limit) :]

    def moments(self, start: datetime | None = None, end: datetime | None = None) -> list[Moment]:
        return [m for m in self.saved if (start is None or m.time >= start) and (end is None or m.time <= end)]
