"""The request to OpenAI, its answers and its failures, with a session that never leaves this machine."""

import logging
import traceback

import pytest
import requests

from src.inner_life import openai_model
from src.inner_life.openai_model import OpenAIModel, load_openai_key
from src.inner_life.ports import ServiceError

KEY = "sk-very-secret"


def make_answer(status: int = 200, body: object = None, **headers: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers)
    response.json = lambda **_: body
    return response


def make_body(text: str = "My soil is dry.", **changes: object) -> dict:
    """The documented shape: reasoning may come before the message."""
    message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text, "annotations": []}]}
    return {
        "status": "completed",
        "model": "some-model-2026-01-01",
        "error": None,
        "incomplete_details": None,
        "output": [{"type": "reasoning", "summary": []}, message],
        "usage": {"input_tokens": 36, "output_tokens": 8, "total_tokens": 44},
        **changes,
    }


class FakeSession:
    """Gives prepared answers in turn; an exception is raised."""

    def __init__(self, *answers: requests.Response | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, dict]] = []

    def post(self, url: str, **options: object) -> requests.Response:
        self.calls.append((url, options))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def waits(monkeypatch) -> list[float]:
    seconds: list[float] = []
    monkeypatch.setattr(openai_model.time, "sleep", seconds.append)
    return seconds


def write(*answers: requests.Response | Exception, max_tokens: int = 300):
    session = FakeSession(*answers)
    return OpenAIModel("some-model", KEY, session=session).write("persona", "facts", max_tokens=max_tokens), session


def failure(*answers: requests.Response | Exception) -> tuple[str, FakeSession]:
    session = FakeSession(*answers)
    with pytest.raises(ServiceError) as caught:
        OpenAIModel("some-model", KEY, session=session).write("persona", "facts")
    assert KEY not in "".join(traceback.format_exception(caught.value))
    return str(caught.value), session


def test_request_and_answer_follow_the_reference() -> None:
    reply, session = write(make_answer(body=make_body()))
    url, options = session.calls[0]
    assert url == "https://api.openai.com/v1/responses"
    assert options["headers"] == {"Authorization": f"Bearer {KEY}"}
    assert options["json"] == {
        "model": "some-model",
        "instructions": "persona",
        "input": "facts",
        "max_output_tokens": 300,
        "store": False,
    }
    assert options["timeout"]
    assert reply.model_dump() == {"text": "My soil is dry.", "model": "some-model-2026-01-01", "tokens_in": 36, "tokens_out": 8}


def test_a_model_that_would_think_first_is_told_not_to() -> None:
    session = FakeSession(make_answer(body=make_body()))
    OpenAIModel("gpt-6-luna", KEY, session=session).write("persona", "facts")
    assert session.calls[0][1]["json"]["reasoning"] == {"effort": "none"}


def test_the_smallest_limit_is_respected() -> None:
    _, session = write(make_answer(body=make_body()), max_tokens=5)
    assert session.calls[0][1]["json"]["max_output_tokens"] == 16


@pytest.mark.parametrize("first", [requests.ConnectionError(KEY), make_answer(429), make_answer(500), make_answer(503)])
def test_a_passing_problem_is_tried_once_more(first: requests.Response | Exception, waits: list[float]) -> None:
    reply, session = write(first, make_answer(body=make_body()))
    assert reply.text
    assert len(session.calls) == 2
    assert len(waits) == 1


def test_a_wait_asked_by_the_service_is_followed_up_to_a_limit(waits: list[float]) -> None:
    for asked in ("3", "9999", "soon"):
        write(make_answer(429, **{"Retry-After": asked}), make_answer(body=make_body()))
    assert waits == [3, openai_model.LONGEST_WAIT, openai_model.WAIT]


def test_two_failures_are_a_service_error() -> None:
    message, session = failure(make_answer(503), make_answer(503))
    assert "503" in message
    assert len(session.calls) == 2
    assert "ConnectionError" in failure(requests.ConnectionError(KEY), requests.ConnectionError(KEY))[0]


def test_other_failures_are_not_repeated() -> None:
    refused = make_answer(401, {"error": {"code": "invalid_api_key", "message": f"Incorrect API key provided: {KEY}"}})
    message, session = failure(refused)
    assert "401" in message
    assert "invalid_api_key" in message
    assert len(session.calls) == 1
    # the answer may have been written, and paid for, already
    assert len(failure(requests.ReadTimeout(KEY))[1].calls) == 1
    failure(requests.exceptions.InvalidHeader(f"Bearer {KEY}"))


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        make_body(output=None),
        make_body(output=["text"]),
        make_body(text=""),
        make_body(status="failed", error={"code": "server_error", "message": "x"}),
        make_body(status="incomplete", incomplete_details={"reason": "content_filter"}),
        make_body(output=[{"type": "message", "content": [{"type": "refusal", "refusal": "I cannot."}]}]),
        make_body(text="My soil is", status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
    ],
)
def test_an_answer_without_usable_text_is_a_service_error(body: object) -> None:
    failure(make_answer(body=body))


def test_an_answer_cut_short_keeps_its_whole_sentences() -> None:
    cut = make_body(text="My soil is dry. Nobody has", status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    assert write(make_answer(body=cut))[0].text == "My soil is dry."


def test_the_key_is_not_shown(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    assert KEY not in repr(OpenAIModel("some-model", KEY))
    write(make_answer(500), make_answer(body=make_body()))
    assert KEY not in caplog.text


def test_the_key_comes_from_the_environment_then_the_file(monkeypatch, tmp_path) -> None:
    file = tmp_path / "key"
    monkeypatch.setattr(openai_model, "KEY_FILE", file)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert load_openai_key() is None
    file.write_text("from-file\n", encoding="utf-8")
    assert load_openai_key() == "from-file"
    monkeypatch.setenv("OPENAI_API_KEY", " from-environment ")
    assert load_openai_key() == "from-environment"
