"""Saving what a judge was asked and answered, and replaying it.

The file has one JSON object per line: first the questions in use, then per call its kind, the input and either the
answer or the problem.
"""

from collections import defaultdict
from collections.abc import Callable
import json
import logging
from pathlib import Path
from typing import Any, Final, Literal

from src.inner_life.ports import Judge, JudgeInput, ServiceError
from src.inner_life.types import Judgement, ReplyJudgement, Tone
from src.utils.logging_config import get_component_logger

from .questions import QUESTIONS, QuestionKind

ADDED: Final = frozenset({"caused_by", "intent", "blame"})  # parts of a question that older recordings do not hold


class RecordingJudge:
    """Passes every call on to another judge and appends it to a file, failures too."""

    def __init__(self, judge: Judge, path: Path) -> None:
        self._judge = judge
        self._path = Path(path)
        self.name = judge.name
        self.reads: Literal["situation", "reply"] = judge.reads
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.is_file() and (old := self._path.read_bytes()) and not old.endswith(b"\n"):
            with self._path.open("a", encoding="utf-8") as file:
                file.write("\n")  # a power cut left half a line
        self._write({"kind": "questions", "questions": QUESTIONS})

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Judge what the situation means to the plant."""
        return self._pass_on("situation", given.model_dump(mode="json"), lambda: self._judge.judge_situation(given))

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Judge how the plant deals with the situation in its reply."""
        return self._pass_on("reply", given.model_dump(mode="json"), lambda: self._judge.judge_reply(given))

    def judge_tone(self, text: str) -> Tone:
        """Judge how pleasant a text sounds."""
        return self._pass_on("tone", text, lambda: self._judge.judge_tone(text))

    def _pass_on[T: (Judgement, ReplyJudgement, Tone)](self, kind: QuestionKind, given: object, ask: Callable[[], T]) -> T:
        line = {"kind": kind, "judge": self.name, "reads": self.reads, "given": given}
        try:
            answer = ask()
        except ServiceError as e:
            self._write({**line, "problem": str(e)})
            raise
        self._write({**line, "answer": answer.model_dump(mode="json")})
        return answer

    def _write(self, line: dict[str, Any]) -> None:
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


class RecordedJudge:
    """Answers from a recording, free and offline.

    A question that was asked more than once gets its answers in the recorded order; after the last one, that one stays.
    Answers keep the name of the judge that gave them.
    """

    name = "recorded"

    def __init__(self, path: Path) -> None:
        self._answers: dict[str, list[dict[str, Any]]] = defaultdict(list)
        logger = get_component_logger(component="inner_life", name="recorded_judge", level=logging.INFO)
        sides: set[Literal["situation", "reply"]] = set()
        for number, text in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
            try:
                line = json.loads(text)
                if line["kind"] == "questions":
                    continue
                key = _key(line["kind"], line["given"])
                sides.add(line["reads"])
            except (ValueError, KeyError, TypeError):
                logger.warning("Line %s of %s cannot be read and is skipped", number, path)
                continue
            self._answers[key].append(line)
        if len(sides) > 1:
            msg = "the recording mixes judges that read the situation with judges that read the reply"
            raise ValueError(msg)
        self.reads: Literal["situation", "reply"] = sides.pop() if sides else "situation"

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Return the recorded judgement of the situation."""
        return self._replay("situation", given.model_dump(mode="json"), Judgement)

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Return the recorded judgement of the reply."""
        return self._replay("reply", given.model_dump(mode="json"), ReplyJudgement)

    def judge_tone(self, text: str) -> Tone:
        """Return the recorded tone."""
        return self._replay("tone", text, Tone)

    def _replay[T: (Judgement, ReplyJudgement, Tone)](self, kind: QuestionKind, given: object, shape: type[T]) -> T:
        lines = self._answers.get(_key(kind, given)) or self._answers.get(_key(kind, _as_before(given)))
        if not lines:
            msg = f"no answer was recorded for this {kind}"
            raise ServiceError(msg)
        line = lines.pop(0) if len(lines) > 1 else lines[0]
        if "answer" not in line:
            raise ServiceError(line.get("problem", "the recording holds no answer"))
        try:
            return shape.model_validate_json(json.dumps(line["answer"]))
        except ValueError as e:
            msg = f"the recorded answer for this {kind} does not fit"
            raise ServiceError(msg) from e


def _as_before(given: object) -> object:
    """Return a question without what older recordings did not hold yet."""
    return {name: value for name, value in given.items() if name not in ADDED} if isinstance(given, dict) else given


def _key(kind: str, given: object) -> str:
    return f"{kind} {json.dumps(given, sort_keys=True)}"
