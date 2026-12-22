"""The judge, the language model and the text model of the real plant, and the brake on what they cost."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import sqlite3
import threading
from typing import Any, Final

import requests

from src.inner_life.claude_model import ClaudeModel, load_claude_key
from src.inner_life.judges import FallbackJudge, JevJudge, RulesJudge, load_jev_key
from src.inner_life.listening import ModelListener, RulesListener
from src.inner_life.ports import Embedder, FormFiller, Judge, LanguageModel, Listener, ServiceError
from src.inner_life.store import MODEL_FILES, LocalEmbedder
from src.inner_life.types import ModelReply

from .config import LivingConfig, PaidModel
from .ledger import Ledger
from .seeing import Eyes

JEV: Final = "jev"
CLAUDE: Final = "claude"
OWN_TIME: Final = "claude, own time"
TEXT_MODEL: Final = "text-model"  # folder of the text model
KEPT_FOR_TALKS: Final = "in the dry mode the language model only answers people"
KEY_STEP: Final = "put a key of the Claude Console in the file Software/.secrets/claude_key"
ON_STEP: Final = 'set "on": true under "paid", "claude" in configs/living.json'
NO_VOICE: Final = (
    "It has no voice yet, so it cannot answer. What it feels and why is worked out by code and shown here. To give it a voice: "
)
THEN: Final = " Then start it again. From then on, what you type or show is sent to Claude, at Anthropic."


class Brake:
    """Counts every paid request to one service before it is sent, and lets none through beyond the limit of the day."""

    def __init__(self, service: str, limit: int, *, ledger: Ledger, today: Callable[[], date], stopping: threading.Event) -> None:
        self._service = service
        self._limit = limit
        self._ledger = ledger
        self._today = today
        self._stopping = stopping

    def __call__(self) -> None:
        """Count one request.

        Raises:
            ServiceError: The limit is reached, the calls cannot be counted, or the service is stopping
        """
        if self._stopping.is_set():
            msg = "the service is stopping"
            raise ServiceError(msg)
        try:
            is_allowed = self._ledger.spend(self._service, self._today(), self._limit)
        except sqlite3.Error as error:
            msg = f"{self._service} is not called, because its calls cannot be counted: {error}"
            raise ServiceError(msg) from error
        if not is_allowed:
            msg = f"{self._service} reached its limit of {self._limit} calls for today"
            raise ServiceError(msg)


class CountedSession(requests.Session):
    """A connection that asks the brake before every paid request."""

    def __init__(self, brake: Brake) -> None:
        super().__init__()
        self._brake = brake

    def post(self, url: str, **options: Any) -> requests.Response:  # noqa: ANN401
        """Send a paid request, or raise ServiceError when the brake holds it."""
        self._brake()
        return super().post(url, **options)


class SilentModel:
    """Stands in when there is no language model: the plant feels and remembers, but has no words."""

    name = "none"

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        """Say why there are no words."""
        raise ServiceError(self.reason)


class NoEmbedder:
    """Stands in when there is no text model: recall then goes by needs, kinds of event and shared words."""

    name = "none"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:  # noqa: PLR6301 - an Embedder has methods
        """Say that texts cannot be compared."""
        msg = "there is no text model"
        raise ServiceError(msg)


@dataclass(frozen=True)
class Outside:
    """What the life asks questions of.

    Attributes:
        judge_reason: Why only the rules judge, None when Jev is asked
        model_reason: Why the plant has no words of a real language model, None when it has
        limits: Most paid calls a day, for each service that is on
        used: Tells how many calls a service had today
        listener: Finds out what people's words mean
        mind: Chooses what the plant does in its own time, None when it has no language model
        eyes: Looks at photos, None when it has no language model
        how_to_speak: What the owner has to do to give the plant a voice, None when it has one
    """

    judge: Judge
    model: LanguageModel
    embedder: Embedder
    judge_reason: str | None
    model_reason: str | None
    limits: dict[str, int]
    used: Callable[[str], int] = lambda _: 0
    how_to_speak: str | None = None
    listener: Listener = field(default_factory=RulesListener)
    mind: FormFiller | None = None
    eyes: Eyes | None = None


def connect(config: LivingConfig, *, ledger: Ledger, today: Callable[[], date], stopping: threading.Event) -> Outside:
    """Choose judge, model and text model from the settings and the keys that exist. Nothing is called yet."""

    def brake(service: str, limit: int) -> Brake:
        return Brake(service, limit, ledger=ledger, today=today, stopping=stopping)

    limits: dict[str, int] = {}
    judge: Judge = RulesJudge()
    judge_reason = _reason_against(JEV, is_on=config.paid.jev.on, find_key=load_jev_key)
    if judge_reason is None:
        limits[JEV] = config.paid.jev.calls_per_day
        judge = FallbackJudge(JevJudge(load_jev_key() or "", session=CountedSession(brake(JEV, limits[JEV]))), judge)

    claude = config.paid.claude
    model_reason = _reason_against(CLAUDE, is_on=claude.on, find_key=load_claude_key)
    model: LanguageModel
    listener: Listener = RulesListener()
    mind: FormFiller | None = None
    eyes: Eyes | None = None
    if model_reason is None:
        limits[CLAUDE] = claude.calls_per_day
        count = brake(CLAUDE, limits[CLAUDE])
        model = voice = eyes = ClaudeModel(claude.model, load_claude_key(), before_request=count)
        listener = ModelListener(voice)
        if claude.own_calls_per_day:
            limits[OWN_TIME] = claude.own_calls_per_day
            count_own = brake(OWN_TIME, limits[OWN_TIME])

            def count_both() -> None:
                count_own()
                count()

            mind = ClaudeModel(claude.model, load_claude_key(), before_request=count_both)
    else:
        model = SilentModel(model_reason)
    embedder = LocalEmbedder(config.home / TEXT_MODEL) if config.text_model else NoEmbedder()
    return Outside(
        judge,
        model,
        embedder,
        judge_reason,
        model_reason,
        limits,
        used=lambda service: ledger.spent(service, today()),
        how_to_speak=how_to_speak(claude) if model_reason else None,
        listener=listener,
        mind=mind,
        eyes=eyes,
    )


def has_voice(claude: PaidModel) -> bool:
    """Tell whether the owner turned the language model on and gave it a key."""
    return _reason_against(CLAUDE, is_on=claude.on, find_key=load_claude_key) is None


def how_to_speak(claude: PaidModel) -> str:
    """Tell which of the two steps to a voice are still to be done."""
    steps = [*([] if load_claude_key() else [KEY_STEP]), *([] if claude.on else [ON_STEP])]
    return f"{NO_VOICE}{' and '.join(steps)}.{THEN}"


def downloaded_embedder(folder: Path) -> Embedder:
    """Return the text model if it is already in this folder; never download it."""
    embedder = LocalEmbedder(folder)
    has_all = all((embedder.folder / name).is_file() for name in MODEL_FILES)
    return embedder if has_all else NoEmbedder()


def _reason_against(service: str, *, is_on: bool, find_key: Callable[[], str | None]) -> str | None:
    if not is_on:
        return f"{service} is off in the settings"
    return None if find_key() else f"{service} is on, but there is no key"
