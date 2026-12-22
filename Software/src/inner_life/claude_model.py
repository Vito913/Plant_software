"""Claude as the language model, through Anthropic's own library.

Models, effort and refusals follow https://platform.claude.com/docs, read on 2026-12-22. Errors name only a kind and a
status, because the service's own messages can repeat what a person said.
"""

import base64
from collections.abc import Callable
import json
import os
from pathlib import Path
import re
from typing import Any, Final

import anthropic

from .ports import ServiceError
from .types import ModelReply

SONNET: Final = "claude-sonnet-5-6"
HAIKU: Final = "claude-haiku-5-5"
KEY_FILE: Path = Path(__file__).resolve().parents[2] / ".secrets" / "claude_key"
TIMEOUT: Final = 20.0  # seconds; answers take two to six, and somebody waits. One that hangs is asked again
ROOM_TO_THINK: Final = 2000  # tokens on top of the answer; these models think first, and that counts too
EFFORT: Final = "low"  # a few sentences of talk need little thought, and somebody is waiting


def load_claude_key() -> str | None:
    """Return the key from ANTHROPIC_API_KEY, else from .secrets/claude_key, else None."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    return key or None


# Without a form Haiku now and then writes its own notes before the answer, and the plant would say them aloud
WORDS: Final[dict[str, Any]] = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"words": {"type": "string", "description": "Only the text that was asked for, without notes about it"}},
        "required": ["words"],
        "additionalProperties": False,
    },
}
BACKSLASH: Final = "\\"


class ClaudeModel:
    """Writes text with one Claude model. Every call costs money."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        before_request: Callable[[], None] | None = None,
        transport: Any = None,  # noqa: ANN401 - a transport of the HTTP library inside anthropic
    ) -> None:
        """Keep the model name and the connection. Nothing is called yet.

        Args:
            model: Exact model name, such as SONNET or HAIKU
            api_key: Key of the Claude Console; None uses what the library finds, such as a sign-in with `ant auth login`
            before_request: Called before every request that is sent, repeated ones too; it raises ServiceError to stop it
            transport: Replaces the network, for tests
        """
        self.name = model
        hooks = {"request": [lambda _: before_request()]} if before_request else {}
        http = anthropic.DefaultHttpxClient(event_hooks=hooks, **({"transport": transport} if transport else {}))
        self._client = anthropic.Anthropic(api_key=api_key, timeout=TIMEOUT, max_retries=1, http_client=http)

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        """Answer one prompt.

        Raises:
            ServiceError: If there is no usable answer
        """
        return _read_answer(self._ask(system, prompt, max_tokens, {"effort": EFFORT, "format": WORDS}))

    def fill(self, system: str, prompt: str, form: dict[str, Any], *, max_tokens: int = 500) -> dict[str, Any]:
        """Fill in a form, given as a JSON schema.

        Raises:
            ServiceError: If there is no usable answer
        """
        output = {"effort": EFFORT, "format": {"type": "json_schema", "schema": form}}
        answer = self._ask(system, prompt, max_tokens, output)
        try:
            filled = json.loads("".join(block.text for block in answer.content if block.type == "text"))
        except ValueError:
            filled = None
        if answer.stop_reason != "end_turn" or not isinstance(filled, dict):
            msg = f"Claude did not fill in the form ({answer.stop_reason})"
            raise ServiceError(msg)
        return filled

    def look(self, system: str, prompt: str, photo: bytes, kind: str, *, max_tokens: int = 200) -> ModelReply:
        """Answer one prompt about a photo. `kind` is its media type, such as "image/jpeg".

        Raises:
            ServiceError: If there is no usable answer
        """
        source = {"type": "base64", "media_type": kind, "data": base64.standard_b64encode(photo).decode("ascii")}
        content = [{"type": "image", "source": source}, {"type": "text", "text": prompt}]
        return _read_answer(self._ask(system, content, max_tokens, {"effort": EFFORT, "format": WORDS}))

    def _ask(self, system: str, prompt: str | list[dict[str, Any]], max_tokens: int, output: dict[str, Any]) -> Any:  # noqa: ANN401
        # When its safety check declines by mistake, Sonnet may hand over to another Claude model. Haiku has no such option
        handover = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if "sonnet" in self.name else {}
        try:
            return self._client.beta.messages.create(
                model=self.name,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens + ROOM_TO_THINK,
                output_config=output,
                **handover,
            )
        except anthropic.APIStatusError as error:
            msg = f"Claude refused the request: {error.status_code} {type(error).__name__}"
            raise ServiceError(msg) from None
        except anthropic.APIConnectionError as error:
            if isinstance(error.__cause__, ServiceError):
                raise error.__cause__ from None
            msg = f"Claude could not be reached: {type(error).__name__}"
            raise ServiceError(msg) from None
        except (anthropic.AnthropicError, TypeError):
            # The library raises TypeError when it finds neither key nor sign-in
            msg = "Claude could not be asked: no usable key or sign-in"
            raise ServiceError(msg) from None


def _words_in(given: str) -> str:
    try:
        return str(json.loads(given)["words"]).strip()
    except (ValueError, KeyError, TypeError):
        return ""


def _read_answer(answer: Any) -> ModelReply:  # noqa: ANN401
    """Take the text out of an answer. A refusal is not the being speaking, so it does not count as text."""
    given = "".join(block.text for block in answer.content if block.type == "text").strip()
    text = _words_in(given) or (_words_in(f'{given.rstrip(BACKSLASH)}"}}') if answer.stop_reason == "max_tokens" else "")
    if answer.stop_reason == "max_tokens":
        whole = re.match(r".*[.!?](?=\s|$)", text, re.DOTALL)  # up to the last finished sentence
        text = whole[0] if whole else ""
    elif answer.stop_reason != "end_turn":
        text = ""
    if not text:
        msg = f"Claude gave no usable text ({answer.stop_reason})"
        raise ServiceError(msg)
    return ModelReply(
        text=text,
        model=answer.model,
        tokens_in=answer.usage.input_tokens,
        tokens_out=answer.usage.output_tokens,
    )
