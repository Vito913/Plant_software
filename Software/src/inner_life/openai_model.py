"""OpenAI as the language model, through its Responses API.

Request and answer follow https://developers.openai.com/api/reference/resources/responses/methods/create, read on
2026-12-21, reasoning and models on 2026-12-22. Errors name only a status and a code: the service's own messages can repeat part of the key.
"""

import os
from pathlib import Path
import re
import time
from typing import Any, Final

import requests

from .ports import ServiceError
from .types import ModelReply

URL: Final = "https://api.openai.com/v1/responses"
KEY_FILE: Path = Path(__file__).resolve().parents[2] / ".secrets" / "key"
TIMEOUT: Final = (5.0, 60.0)  # seconds to connect, and to wait for the answer
SMALLEST_LIMIT: Final = 16  # tokens; the service refuses less
CAN_SKIP_THINKING: Final = ("gpt-6-luna",)  # these think before every answer unless told not to, and that uses up `max_tokens`
WAIT: Final = 1.0  # seconds before the second try
LONGEST_WAIT: Final = 10.0


def load_openai_key() -> str | None:
    """Return the key from OPENAI_API_KEY, else from .secrets/key, else None."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    return key or None


class OpenAIModel:
    """Writes text with one pinned OpenAI model. Every call costs money."""

    def __init__(self, model: str, api_key: str, *, session: requests.Session | None = None) -> None:
        """Keep the model name, the key and the connection.

        Args:
            model: Exact model name; `max_tokens` also counts hidden reasoning, so prefer one that can answer without reasoning
            api_key: Key of the OpenAI project
            session: Connection to use, for tests
        """
        self.name = model
        self._api_key = api_key
        self._session = session or requests.Session()

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        """Answer one prompt.

        Raises:
            ServiceError: If there is no usable answer, after one more try where that can help
        """
        request = {
            "model": self.name,
            "instructions": system,
            "input": prompt,
            "max_output_tokens": max(SMALLEST_LIMIT, max_tokens),
            "store": False,  # what people say to the plant is not kept for later retrieval
        }
        if self.name.startswith(CAN_SKIP_THINKING):
            request["reasoning"] = {"effort": "none"}  # an older model would refuse this
        response = self._post(request, last=False) or self._post(request, last=True)
        try:
            return _read_answer(response.json())
        except (ValueError, TypeError, KeyError, AttributeError):
            msg = "OpenAI answered in an unknown format"
            raise ServiceError(msg) from None

    def _post(self, request: dict[str, Any], *, last: bool) -> requests.Response | None:
        """Send the request once. Return None, after a pause, when a second try can help."""
        wait = WAIT
        try:
            response = self._session.post(URL, headers={"Authorization": f"Bearer {self._api_key}"}, json=request, timeout=TIMEOUT)
        except (requests.RequestException, ValueError) as error:
            # The error's text can hold the key, so only its kind is told. After a read timeout the answer may already be paid for.
            if last or not isinstance(error, requests.ConnectionError):
                msg = f"OpenAI could not be reached: {type(error).__name__}"
                raise ServiceError(msg) from None
        else:
            if response.status_code == requests.codes.ok:
                return response
            if last or not (response.status_code == requests.codes.too_many_requests or response.status_code >= 500):
                msg = f"OpenAI refused the request: {response.status_code} {_error_code(response)}".strip()
                raise ServiceError(msg)
            asked = response.headers.get("Retry-After", "")
            wait = min(float(asked), LONGEST_WAIT) if asked.isdecimal() else WAIT
        time.sleep(wait)
        return None


def _error_code(response: requests.Response) -> str:
    """Return the short code of an error, such as "invalid_api_key"."""
    try:
        code = response.json()["error"]["code"]
    except (ValueError, TypeError, KeyError):
        return ""
    return code if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,60}", code) else ""


def _read_answer(answer: dict[str, Any]) -> ModelReply:
    """Take the text out of an answer. A refusal is not the plant speaking, so it does not count as text."""
    parts = [
        part
        for item in answer["output"]
        if item["type"] == "message" and item.get("phase") != "commentary"
        for part in item["content"]
    ]
    text = "".join(part["text"] for part in parts if part["type"] == "output_text").strip()
    status = answer["status"]
    if status == "incomplete" and answer["incomplete_details"]["reason"] == "max_output_tokens":
        status = "incomplete: too few tokens, possibly used up by reasoning"
        whole = re.match(r".*[.!?](?=\s|$)", text, re.DOTALL)  # up to the last finished sentence
        text = whole[0] if whole else ""
    elif status != "completed":
        text = ""
    if not text:
        refused = any(part["type"] == "refusal" for part in parts)
        msg = f"OpenAI gave no usable text ({'refusal' if refused else status})"
        raise ServiceError(msg)
    usage = answer.get("usage") or {}
    return ModelReply(
        text=text,
        model=answer["model"],
        tokens_in=usage.get("input_tokens", 0),
        tokens_out=usage.get("output_tokens", 0),
    )
