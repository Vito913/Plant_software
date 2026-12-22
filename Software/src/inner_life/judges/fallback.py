"""A second judge for when the first cannot answer."""

from collections.abc import Callable
import logging
from typing import Literal

from src.inner_life.ports import Judge, JudgeInput, ServiceError
from src.inner_life.types import Judgement, ReplyJudgement, Tone
from src.utils.logging_config import get_component_logger


class FallbackJudge:
    """Asks the first judge, and the second when the first raises ServiceError.

    The `judge` field of an answer names the one that gave it. `last_problem` says why the first failed in the latest
    call, and is None when it answered.
    """

    def __init__(self, first: Judge, second: Judge) -> None:
        if first.reads == "situation" and second.reads == "reply":
            msg = "the second judge needs a reply, which is not there yet when the first is asked"
            raise ValueError(msg)
        self._first = first
        self._second = second
        self.name = f"{first.name}, else {second.name}"
        self.reads: Literal["situation", "reply"] = first.reads
        self.last_problem: str | None = None
        self._logger = get_component_logger(component="inner_life", name="fallback_judge", level=logging.INFO)

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Judge what the situation means to the plant."""
        return self._ask(lambda judge: judge.judge_situation(given))

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Judge how the plant deals with the situation in its reply."""
        return self._ask(lambda judge: judge.judge_reply(given))

    def judge_tone(self, text: str) -> Tone:
        """Judge how pleasant a text sounds."""
        return self._ask(lambda judge: judge.judge_tone(text))

    def _ask[T: (Judgement, ReplyJudgement, Tone)](self, question: Callable[[Judge], T]) -> T:
        self.last_problem = None
        try:
            return question(self._first)
        except ServiceError as e:
            self.last_problem = f"{self._first.name}: {e}"
        self._logger.warning("%s; asking %s", self.last_problem, self._second.name)
        try:
            return question(self._second)
        except ServiceError as e:
            self.last_problem = f"{self.last_problem}; {self._second.name}: {e}"
            raise ServiceError(self.last_problem) from e
