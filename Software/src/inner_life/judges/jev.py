"""Jev, TypeSafe's hosted decision model.

Request and answers: https://docs.typesafe.ai/primitives/score, /primitives/choice, /api/errors and
https://api.typesafe.ai/openapi.json. Versions: https://docs.typesafe.ai/models. All read on 2026-12-21.
"""

import json
import math
import os
from pathlib import Path
import time
from typing import Any, Final, Literal

import requests

from src.inner_life.ports import JudgeInput, ServiceError
from src.inner_life.types import Judgement, ReplyJudgement, Tone

from .given import reply_of, text_of
from .questions import QUESTIONS, TWO_SIDED, QuestionKind

JEV_URL: Final = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL: Final = "jev-1.16.0"  # exact version, supported until at least 2028-12-16; never an alias such as jev-latest
JEV_KEY_ENV: Final = "TYPESAFE_API_KEY"
JEV_KEY_FILE: Path = Path(".secrets/jev_key")

TIMEOUT: Final = (3.05, 10.0)  # seconds to connect, seconds to answer
PAUSE: Final = 1.0  # seconds before the second try
LONGEST_PAUSE: Final = 5.0  # even when Jev asks for more: the plant has a fallback
TOLERANCE: Final = 0.001  # rounding in a score
TRY_AGAIN: Final = (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)


def load_jev_key() -> str | None:
    """Return the Jev key from the environment, else from the secrets folder, else None."""
    key = os.environ.get(JEV_KEY_ENV, "").strip()
    if not key and JEV_KEY_FILE.is_file():
        key = JEV_KEY_FILE.read_text(encoding="utf-8").strip()
    return key or None


class JevJudge:
    """Asks Jev, one paid request per call. Each answer names the exact version that gave it."""

    reads: Literal["situation", "reply"] = "situation"

    def __init__(self, api_key: str, *, session: requests.Session | None = None) -> None:
        self._api_key = api_key.strip()
        if not self._api_key:
            msg = "the Jev key is empty"
            raise ValueError(msg)
        self._session = session or requests.Session()
        self.name = JEV_MODEL

    def judge_situation(self, given: JudgeInput) -> Judgement:
        """Judge what the situation means to the plant."""
        if not (given.facts or given.message):
            msg = "there is nothing to judge"  # Jev stays confident when the evidence is missing
            raise ServiceError(msg)
        return Judgement(**self._ask("situation", _state(given)))

    def judge_reply(self, given: JudgeInput) -> ReplyJudgement:
        """Judge how the plant deals with the situation in its reply."""
        return ReplyJudgement(**self._ask("reply", {**_state(given), "reply_of_the_plant": reply_of(given)}))

    def judge_tone(self, text: str) -> Tone:
        """Judge how pleasant a text sounds."""
        answer = self._ask("tone", {"text": text_of(text)})
        return Tone(pleasure=answer["tone"], judge=answer["judge"], raw=answer["raw"])

    def _ask(self, kind: QuestionKind, state: dict[str, Any]) -> dict[str, Any]:
        """Ask one set of questions; return the answers with `judge` and `raw`."""
        questions = QUESTIONS[kind]
        response = self._post({"model": self.name, "state": state, "questions": questions})
        try:
            raw = json.loads(response.content.decode("utf-8").replace(self._api_key, "[key]"), parse_constant=_refuse_constant)
            values = {name: _value(name, question, raw["answers"][name]) for name, question in questions.items()}
            answered_by = raw["model"]
            if not isinstance(answered_by, str) or not answered_by:
                msg = "no model name"
                raise ValueError(msg)
        except KeyError as e:
            msg = f"Jev's answer lacks {e}"
            raise ServiceError(msg) from e
        except (ValueError, TypeError) as e:
            msg = "Jev answered in an unexpected form"
            raise ServiceError(msg) from e
        return {**values, "judge": answered_by, "raw": raw}

    def _post(self, body: dict[str, Any]) -> requests.Response:
        """Send a request, a second time when that may help.

        Errors are raised outside the except blocks and name only the kind of failure: the text of a request error can
        contain the key.
        """
        problem = ""
        for is_last in (False, True):
            pause = PAUSE
            try:
                response = self._session.post(
                    JEV_URL,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=body,
                    timeout=TIMEOUT,
                    allow_redirects=False,
                )
            except TRY_AGAIN as e:
                problem = f"Jev could not be reached ({type(e).__name__})"
            except (requests.RequestException, UnicodeError) as e:
                problem = f"the request to Jev could not be sent ({type(e).__name__})"
                break
            else:
                status = response.status_code
                if status == requests.codes.ok:
                    return response
                problem = f"Jev answered with status {status}"
                if status != requests.codes.too_many_requests and status < requests.codes.server_error:
                    break
                pause = _pause(response)
            if not is_last:
                time.sleep(pause)
        raise ServiceError(problem)


def _state(given: JudgeInput) -> dict[str, Any]:
    """Name the parts as the questions do, and leave out what is not there."""
    state = {
        "facts": list(given.facts),
        "needs_of_the_plant": list(given.needs),
        "words_of_a_person": given.message,
        "similar_past_moments": list(given.memories),
        "recent_days": list(given.recent),
    }
    return {name: value for name, value in state.items() if value}


def _value(name: str, question: dict[str, Any], answer: dict[str, Any]) -> float | str:
    """Read one answer: an option, or a score scaled to 0 to 1, or -1 to 1 for two-sided questions."""
    if answer["type"] != question["type"]:
        msg = f"{name} has the wrong type of answer"
        raise ValueError(msg)
    if question["type"] == "choice":
        choice = answer["choice"]
        if not isinstance(choice, str) or choice not in question["criteria"]:
            msg = f"{name} is not one of the options"
            raise ValueError(msg)
        return choice
    score, top = answer["score"], len(question["criteria"]) - 1
    if isinstance(score, bool) or not isinstance(score, int | float) or not -TOLERANCE <= score <= top + TOLERANCE:
        msg = f"{name} is not a possible score"
        raise ValueError(msg)
    fraction = min(1.0, max(0.0, score / top))
    return 2 * fraction - 1 if name in TWO_SIDED else fraction


def _pause(response: requests.Response) -> float:
    """Return how long Jev asks to wait, within limits."""
    try:
        wanted = float(response.headers.get("retry-after", PAUSE))
    except ValueError:  # it may also be a date
        return PAUSE
    return min(LONGEST_PAUSE, max(0.0, wanted)) if math.isfinite(wanted) else PAUSE


def _refuse_constant(name: str) -> None:
    msg = f"{name} is not a number"
    raise ValueError(msg)
