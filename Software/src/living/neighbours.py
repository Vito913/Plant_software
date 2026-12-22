"""The other plants that this one can talk with, each reached through the page of its own living service.

Two plants can call each other at the same time. Neither then waits for the other: whoever is calling lets nobody in, so
both hear at once that the other is busy. An exchange ends by itself, because an answer is never a new message, and both
the messages sent and those let in are counted for the day.
"""

from collections.abc import Callable, Mapping
from contextlib import closing, suppress
from datetime import date
import hmac
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import socket
import sqlite3
import threading
import time
from typing import Any, Final
from urllib.parse import urlsplit

from src.inner_life.opinions import key_of

from .config import SHORTEST_TOKEN, ConfigError, LivingConfig, load_secret
from .ledger import Ledger
from .words import one_line

CONNECT_WAIT: Final = 3.0  # seconds
ANSWER_WAIT: Final = 25.0  # seconds in all; the other plant needs two calls to a language model
LOOK_UP_EVERY: Final = 0.1  # seconds between two looks whether a person speaks
LARGEST_ANSWER: Final = 64_000  # bytes
WORDS_OF_AN_ANSWER: Final = 500  # characters
SENT: Final = "messages to neighbours"
LET_IN: Final = "messages of "


class Neighbours:
    """Speaks to other plants, and knows which of them may speak to this one."""

    def __init__(
        self,
        config: LivingConfig,
        *,
        ledger: Ledger,
        today: Callable[[], date],
        tokens: Mapping[str, str] | None = None,
    ) -> None:
        """Keep who there is. `tokens` holds for each name the secret that both plants share."""
        self.limit = config.neighbour_messages_per_day
        self.is_wanted: Callable[[], bool] = lambda: False  # tells whether somebody else needs this plant now
        self._own_name = config.name or ""
        self._known = {key_of(one.name): one for one in config.neighbours}
        self._tokens = {key_of(name): token for name, token in (tokens or {}).items()}
        self._ledger = ledger
        self._today = today
        self._calling = threading.Event()

    def names(self) -> tuple[str, ...]:
        """Return the names of the plants that can be reached."""
        return tuple(one.name for one in self._known.values())

    def called(self, name: str | None) -> str | None:
        """Return the name of a neighbour as the settings write it, None when nobody is called that."""
        known = self._known.get(key_of(name)) if name else None
        return known.name if known else None

    def by_token(self, token: str) -> str | None:
        """Return the neighbour that shares this secret."""
        found = [key for key, known in self._tokens.items() if hmac.compare_digest(known.encode(), token.encode())]
        return self._known[found[0]].name if found else None

    @property
    def is_calling(self) -> bool:
        """Whether this plant waits for the answer of another one."""
        return self._calling.is_set()

    @property
    def sent_today(self) -> int:
        """How many messages went out."""
        return self._ledger.spent(SENT, self._today())

    def may_come_in(self, name: str) -> bool:
        """Count a message of a neighbour; False when it said enough for today."""
        try:
            return self._ledger.spend(f"{LET_IN}{key_of(name)}", self._today(), self.limit)
        except sqlite3.Error:
            return False

    def say(self, name: str, text: str) -> tuple[bool, str]:
        """Say something to a neighbour and wait for its answer, but not when a person speaks meanwhile. Every try counts."""
        known = self._known.get(key_of(name))
        if known is None:
            return False, f"There is no plant called {name} to talk with."
        try:
            if not self._ledger.spend(SENT, self._today(), self.limit):
                return False, "You have said enough to other plants for today."
        except sqlite3.Error:
            return False, f"{known.name} cannot be reached."
        answers: list[tuple[bool, str]] = []
        self._calling.set()
        try:
            asking = threading.Thread(target=lambda: answers.append(self._ask(known.name, known.url, text)), name="neighbour", daemon=True)
            asking.start()
            end = time.monotonic() + ANSWER_WAIT
            while asking.is_alive() and time.monotonic() < end and not self.is_wanted():
                asking.join(LOOK_UP_EVERY)
        finally:
            self._calling.clear()
        if answers:
            return answers[0]
        if self.is_wanted():
            return False, f"Somebody else needed you, so you did not wait for the answer of {known.name}."
        return False, f"{known.name} took too long to answer."

    def _ask(self, name: str, url: str, text: str) -> tuple[bool, str]:
        token = self._tokens.get(key_of(name))
        words = json.dumps({"message": text, "name": self._own_name, "plant": True})
        headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {token}"} if token else {})
        try:
            status, body = _post(url, words, headers)
            if status == HTTPStatus.SERVICE_UNAVAILABLE:
                return False, f"{name} is busy now."
            if status != HTTPStatus.OK:
                return False, f"{name} does not let you in."
            said = _said(json.loads(body))
        except (OSError, HTTPException, ValueError, RecursionError):
            return False, f"{name} did not answer."
        return (True, said) if said else (False, f"{name} heard you, and said nothing.")


def _post(url: str, words: str, headers: Mapping[str, str]) -> tuple[int, bytes]:
    """Send words to the page of a neighbour; return the status and the body of its answer, without following it elsewhere.

    The connection is cut after ANSWER_WAIT. A limit on each read would not do, as an answer that comes letter by letter
    could then go on for hours.
    """
    address = urlsplit(url)
    kind = HTTPSConnection if address.scheme == "https" else HTTPConnection
    connection = kind(address.hostname or "", address.port, timeout=CONNECT_WAIT)
    with closing(connection):
        connection.connect()
        line: socket.socket = connection.sock
        line.settimeout(ANSWER_WAIT)

        def hang_up() -> None:
            with suppress(OSError):  # it was gone already
                line.shutdown(socket.SHUT_RDWR)

        timer = threading.Timer(ANSWER_WAIT, hang_up)
        timer.daemon = True
        timer.start()
        try:
            connection.request("POST", "/api/talk", words, headers)
            with connection.getresponse() as answer:
                body = answer.read(LARGEST_ANSWER + 1)
                status = answer.status
        finally:
            timer.cancel()
    if len(body) > LARGEST_ANSWER:
        msg = "the answer is too long"
        raise ValueError(msg)
    return status, body


def _said(given: Any) -> str | None:  # noqa: ANN401
    said = given.get("said") if isinstance(given, dict) else None
    return one_line(said, WORDS_OF_AN_ANSWER) if isinstance(said, str) else None


def load_neighbours(config: LivingConfig, *, ledger: Ledger, today: Callable[[], date]) -> Neighbours:
    """Join the neighbours in the settings with their secrets.

    Raises:
        ConfigError: A secret is easy to guess, or is also that of another neighbour or of the page
    """
    tokens: dict[str, str] = {}
    of_the_page = load_secret("LIVING_TOKEN")  # opens everything, so no neighbour may have it
    for one in config.neighbours:
        file = "neighbour_" + "".join(letter if letter.isalpha() else "_" for letter in one.name.lower())
        if (token := load_secret(file.upper())) is None:
            continue
        if len(token) < SHORTEST_TOKEN or not token.isascii() or token in {of_the_page, *tokens.values()}:
            msg = f".secrets/{file} needs at least {SHORTEST_TOKEN} plain characters, other than LIVING_TOKEN and those of other neighbours"
            raise ConfigError(msg)
        tokens[one.name] = token
    return Neighbours(config, ledger=ledger, today=today, tokens=tokens)
