"""Claude as language model, with an intercepted network."""

from collections.abc import Callable
import json
from pathlib import Path

import httpx2
import pytest

from src.inner_life import claude_model
from src.inner_life.claude_model import HAIKU, SONNET, ClaudeModel, load_claude_key
from src.inner_life.ports import ServiceError

KEY = "sk-ant-secret"


def answer(*blocks: dict, stop: str = "end_turn", model: str = HAIKU) -> httpx2.Response:
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": list(blocks),
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }
    return httpx2.Response(200, json=body)


def said(text: str, end: str = '"}') -> dict:
    """An answer in its form. One that was cut off has no end."""
    return {"type": "text", "text": f'{{"words": "{text}{end}'}


def make(
    replies: list[httpx2.Response | Exception],
    name: str = HAIKU,
    before: Callable[[], None] | None = None,
) -> tuple[ClaudeModel, list]:
    sent: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        reply = replies[min(len(sent), len(replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    return ClaudeModel(name, KEY, before_request=before, transport=httpx2.MockTransport(handle)), sent


def test_it_asks_with_the_persona_and_the_prompt_and_skips_thoughts() -> None:
    model, sent = make([answer({"type": "thinking", "thinking": "", "signature": "x"}, said(" The soil is dry. "))])
    reply = model.write("persona", "why?", max_tokens=200)
    assert (reply.text, reply.model, reply.tokens_in, reply.tokens_out) == ("The soil is dry.", HAIKU, 120, 30)
    body = json.loads(sent[0].content)
    assert body["system"] == "persona"
    assert body["messages"] == [{"role": "user", "content": "why?"}]
    assert body["max_tokens"] > 1000
    assert body["output_config"] == {"effort": "low", "format": claude_model.WORDS}
    assert not {"temperature", "top_p", "top_k", "thinking", "fallbacks"} & set(body)
    assert KEY in {sent[0].headers.get("x-api-key"), sent[0].headers.get("authorization", "").removeprefix("Bearer ")}


def test_it_looks_at_a_photo_before_it_reads_the_question() -> None:
    model, sent = make([answer(said("A fern with brown tips."))])
    assert model.look("describe", "what is it?", b"\xff\xd8\xff photo", "image/jpeg").text == "A fern with brown tips."
    body = json.loads(sent[0].content)
    image, question = body["messages"][0]["content"]
    assert image["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "/9j/IHBob3Rv"}
    assert (body["system"], question) == ("describe", {"type": "text", "text": "what is it?"})
    with pytest.raises(ServiceError):
        make([answer(said("No."), stop="refusal")])[0].look("s", "p", b"x", "image/png")


def test_only_sonnet_can_hand_over() -> None:
    model, sent = make([answer(said("Hello."), model=SONNET)], SONNET)
    model.write("persona", "hi")
    assert json.loads(sent[0].content)["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in sent[0].headers["anthropic-beta"]


def test_a_cut_answer_ends_at_its_last_sentence() -> None:
    for cut in ("I am dry. And then I", "I am dry. And then\\"):
        assert make([answer(said(cut, end=""), stop="max_tokens")])[0].write("s", "p").text == "I am dry."


def test_notes_outside_the_form_are_not_spoken() -> None:
    with pytest.raises(ServiceError):
        make([answer({"type": "text", "text": "Dutch reply. Keep it short. Hoi."})])[0].write("s", "p")


@pytest.mark.parametrize(
    "reply",
    [
        answer(said("I can't."), stop="refusal"),
        answer(),
        answer(said("And then I", end=""), stop="max_tokens"),
        httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": f"bad {KEY} why?"}}),
        httpx2.ConnectError(f"no route {KEY}"),
    ],
)
def test_every_failure_is_a_service_error_without_secrets(reply: httpx2.Response | Exception) -> None:
    with pytest.raises(ServiceError) as caught:
        make([reply])[0].write("persona", "why?")
    assert KEY not in str(caught.value)
    assert "why?" not in str(caught.value)


def test_every_sent_request_is_counted_and_a_reached_limit_stops_it() -> None:
    counted = []
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    busy = httpx2.Response(529, json=error, headers={"retry-after-ms": "1"})
    model, sent = make([busy, answer(said("Hello."))], before=lambda: counted.append(1))
    assert model.write("s", "p").text == "Hello."
    assert len(counted) == len(sent) == 2

    def full() -> None:
        msg = "claude reached its limit of 60 calls for today"
        raise ServiceError(msg)

    model, sent = make([answer(said("Hello."))], before=full)
    with pytest.raises(ServiceError, match="limit of 60"):
        model.write("s", "p")
    assert not sent


def test_the_key_comes_from_the_environment_or_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(claude_model, "KEY_FILE", tmp_path / "claude_key")
    assert load_claude_key() is None
    (tmp_path / "claude_key").write_text(" from-file \n")
    assert load_claude_key() == "from-file"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert load_claude_key() == "from-env"
