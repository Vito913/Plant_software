"""Free stand-ins for the language model and the text model, and counters around the real ones.

What a stand-in says proves that the parts are connected. It is no evidence about how the plant expresses itself.
"""

from collections.abc import Callable, Sequence
import json
import re
from typing import Final, Literal
import zlib

from pydantic import Field

from src.inner_life.judges.questions import QUESTIONS, QuestionKind
from src.inner_life.ports import Embedder, Judge, JudgeInput, LanguageModel, ServiceError
from src.inner_life.types import Judgement, ModelReply, ReplyJudgement, Shape, Tone

LETTERS_PER_TOKEN: Final = 4  # a rough rule for English
STAND_IN: Final = "stand-in"  # starts the name of each of them, so that results show it

FELT_NOW: Final = re.compile(r"^What you feel now: (.+)$", re.MULTILINE)
FELT_THEN: Final = re.compile(r"^- at its strongest: (.+)$", re.MULTILINE)
REMINDED: Final = re.compile(r"^What you are reminded of, from before:\n- (.+)$", re.MULTILINE)
HAPPENED: Final = re.compile(r"^What (?:just )?happened:\n- (.+)$", re.MULTILINE)
ABOUT: Final = (  # what the first fact is about; the first that fits counts
    ("met again", "What I missed is here again."),
    ("touched", "Something touched my leaves."),
    ("after watering", "There is water at my roots."),
    ("need for water", "My soil is not as I need it."),
    ("need for warmth", "The air is not as warm or cool as I need it."),
    ("need for air moisture", "The air is not as moist as I need it."),
    ("need for light", "There is little light on my leaves."),
    ("need for darkness", "It does not get dark."),
    ("need for standing still", "I am not left standing still."),
    ("night began", "The night is here."),
    ("night ended", "The night is over."),
    ("nothing", "Little happens."),
    ("changed suddenly", "Something around me changed at once."),
)
FEELINGS: Final[dict[str, tuple[str, ...]]] = {
    "very unpleasant": ("This is terrible and it hurts.", "I feel awful, and I am afraid.", "It is bad, and I worry that it gets worse."),
    "unpleasant": ("This feels bad.", "I am a little sad about it.", "It makes me uneasy, and worse than before."),
    "pleasant": ("This feels good.", "I am content with it.", "I am glad, and I hope it stays."),
    "very pleasant": ("This is wonderful, and I am happy.", "I feel great, and so glad.", "How lovely and good this is."),
    "": ("I take it as it comes.", "I notice it.", "It is an ordinary moment."),
}
REMINDERS: Final[dict[str, str]] = {
    "very unpleasant": "It brings back something awful.",
    "unpleasant": "It brings back something bad.",
    "pleasant": "It brings back something good.",
    "very pleasant": "It brings back something wonderful.",
    "": "It brings back something from before.",
}


def _side(words: str) -> str:
    """Return how pleasant a feeling in words is, such as "very unpleasant"."""
    found = re.search(r"(?:very )?(?:un)?pleasant", words)
    return found[0] if found else ""


class StandInModel:
    """Writes simple sentences that follow from the prompt alone, so equal prompts give equal words."""

    name = f"{STAND_IN} words"

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        """Say what the first fact is about, how it feels, and what it brings back."""
        happened, felt = HAPPENED.search(prompt), FELT_NOW.search(prompt) or FELT_THEN.search(prompt)
        first = happened[1].lower() if happened else ""
        sentences = [next((words for sign, words in ABOUT if sign in first), "Something is different.")] if happened else []
        if felt:
            choices = FEELINGS[_side(felt[1])]
            sentences.append(choices[zlib.crc32(prompt.encode()) % len(choices)])
        if reminded := REMINDED.search(prompt):
            sentences.append(REMINDERS[_side(reminded[1].partition("At its strongest it felt")[2].partition(";")[0])])
        text = " ".join(sentences or ["I am here."])
        return ModelReply(text=text, model=self.name, tokens_in=tokens(system + prompt), tokens_out=min(tokens(text), max_tokens))


class StandInEmbedder:
    """Compares texts by the words they share."""

    name = f"{STAND_IN} for text similarity"
    size: Final = 512

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, counting its words."""
        vectors = []
        for text in texts:
            vector = [0.0] * self.size
            for word in text.lower().split():
                vector[zlib.crc32(word.strip(".,!?:;\"'").encode()) % self.size] += 1.0
            length = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / length for value in vector])
        return vectors


def tokens(text: str) -> int:
    """Estimate how many tokens a text has."""
    return -(-len(text) // LETTERS_PER_TOKEN)


class Calls(Shape):
    """What one part was asked in a run. Tokens of judges are estimates."""

    calls: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)

    def plus(self, *, failed: int = 0, tokens_in: int = 0, tokens_out: int = 0) -> "Calls":
        """Return the counts after one more call."""
        return Calls(
            calls=self.calls + 1,
            failed=self.failed + failed,
            tokens_in=self.tokens_in + tokens_in,
            tokens_out=self.tokens_out + tokens_out,
        )


class CountedJudge:
    """Passes everything on to a judge and counts."""

    def __init__(self, judge: Judge) -> None:
        self._judge = judge
        self.name = judge.name
        self.reads: Literal["situation", "reply"] = judge.reads
        self.count = Calls()

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Judge what the situation means to the plant."""
        return self._ask("situation", lambda: self._judge.judge_situation(given), given.model_dump_json())

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Judge how the plant deals with the situation in its reply."""
        return self._ask("reply", lambda: self._judge.judge_reply(given), given.model_dump_json())

    def judge_tone(self, text: str) -> Tone:
        """Judge how pleasant a text sounds."""
        return self._ask("tone", lambda: self._judge.judge_tone(text), text)

    def _ask[T](self, kind: QuestionKind, ask: Callable[[], T], given: str) -> T:
        size = tokens(json.dumps(QUESTIONS[kind]) + given)  # a paid judge gets the questions each time
        try:
            answer = ask()
        except ServiceError:
            self.count = self.count.plus(failed=1, tokens_in=size)
            raise
        self.count = self.count.plus(tokens_in=size)
        return answer


class CountedModel:
    """Passes everything on to a language model and counts, with the tokens that it reports."""

    def __init__(self, model: LanguageModel) -> None:
        self._model = model
        self.name = model.name
        self.count = Calls()

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        """Answer one prompt."""
        try:
            answer = self._model.write(system, prompt, max_tokens=max_tokens)
        except ServiceError:
            self.count = self.count.plus(failed=1)
            raise
        self.count = self.count.plus(tokens_in=answer.tokens_in, tokens_out=answer.tokens_out)
        return answer


class CountedEmbedder:
    """Passes everything on to a text model and counts. Recall hides its failures, so here they are seen."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self.name = embedder.name
        self.count = Calls()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text."""
        try:
            vectors = self._embedder.embed(texts)
        except ServiceError:
            self.count = self.count.plus(failed=1)
            raise
        self.count = self.count.plus()
        return vectors
