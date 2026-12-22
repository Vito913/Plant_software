"""The two connections with Discord: the Gateway, on which it tells what happens, and plain requests to do something.

See https://docs.discord.com/developers/events/gateway. No text of an error of `requests` or `websockets` is ever passed on,
because such a text can hold the token; only the kind of error is told.
"""

from collections.abc import Callable
from contextlib import suppress
import json
import logging
import math
import random
import threading
import time
from typing import Any, Final
from urllib.parse import urlsplit

import requests
from urllib3.exceptions import HTTPError
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import ClientConnection, connect

from src.utils.logging_config import get_component_logger

API: Final = "https://discord.com/api/v10"
GATEWAY: Final = "wss://gateway.discord.gg"
VERSION: Final = "/?v=10&encoding=json"
AGENT: Final = "DiscordBot (https://discord.com, 1.0)"  # Discord asks for this form; it tells nothing of the owner

DISPATCH, HEARTBEAT, IDENTIFY, PRESENCE, RESUME, RECONNECT, INVALID, HELLO, HEARD = 0, 1, 2, 3, 6, 7, 9, 10, 11
FATAL: Final = {
    4004: "Discord does not accept the token: put a new one in .secrets/discord_token",
    4010: "Discord refuses the connection (4010, wrong shard)",
    4011: "the bot is in too many servers (4011)",
    4012: "Discord no longer speaks this version of its Gateway (4012)",
    4013: "Discord does not know what this program asks to hear (4013, invalid intents)",
    4014: "Discord does not let the bot read messages in a channel (4014): "
    "switch on MESSAGE CONTENT INTENT on the Bot page of the application, or set channel_id to null",
}
FORGETS_SESSION: Final = frozenset({4003, 4007, 4009})
STAYS_OPEN: Final = 4000  # our own code for closing; after 1000 or 1001 Discord would end the session

FIRST_WAIT: Final = 1.0  # seconds before the first new try to connect; doubled each time
LONGEST_WAIT: Final = 300.0  # so that a day has far fewer than the 1000 logins after which Discord takes the token away
STEADY_AFTER: Final = 60.0  # seconds after which a connection counts as good, and the waits start small again
TRIES_TO_RESUME: Final = 3
LOOK_EVERY: Final = 0.5  # seconds between two looks whether to stop
HELLO_WAIT: Final = 15.0
LARGEST_EVENT: Final = 4_000_000  # bytes

PHOTO_HOSTS: Final = frozenset({"cdn.discordapp.com", "media.discordapp.net"})
REQUEST_WAIT: Final = (5.0, 15.0)  # seconds to connect, and to answer
LONGEST_HOLD: Final = 60.0  # seconds that a request waits when Discord says it is too fast; longer, and it fails for now
NO_DIRECT_MESSAGES: Final = frozenset({50007, 50278})


class DiscordError(Exception):
    """A request failed; the text is fit for the log.

    Attributes:
        is_final: Trying again would give the same
    """

    def __init__(self, text: str, *, is_final: bool = False) -> None:
        """Keep why."""
        super().__init__(text)
        self.is_final = is_final


class Rest:
    """Sends requests. Any thread may use it."""

    def __init__(self, token: str, stopping: threading.Event, *, url: str = API) -> None:
        """Keep the token; nothing is sent yet."""
        self._token = token
        self._stopping = stopping
        self._url = url
        self._free_at = 0.0  # when Discord lets this program go on, on the clock that never goes back

    def call(self, method: str, path: str, body: dict[str, Any] | None = None, *, tries: int = 3) -> Any:  # noqa: ANN401
        """Send a request and return the answer, None when it is empty.

        Raises:
            DiscordError: Discord refused, or could not be reached in this many tries
        """
        why = "Discord cannot be reached"
        for attempt in range(tries):
            wait = max(self._free_at - time.monotonic(), 2.0 ** (attempt - 1) if attempt else 0.0)
            if wait > LONGEST_HOLD:
                why = "Discord asks to wait"
                break
            if self._stopping.wait(wait):
                why = "the service is stopping"
                break
            try:
                with requests.Session() as session:
                    session.trust_env = False  # a password file of this computer would replace the token
                    answer = session.request(
                        method, f"{self._url}{path}", json=body, timeout=REQUEST_WAIT, allow_redirects=False,
                        headers={"Authorization": f"Bot {self._token}", "User-Agent": AGENT},
                    )
                    given = _json(answer)
            except (requests.RequestException, OSError, ValueError) as error:
                why = f"Discord cannot be reached ({type(error).__name__})"
                continue
            if answer.ok and answer.status_code < requests.codes.multiple_choices:
                return given
            if answer.status_code == requests.codes.too_many_requests:
                self._free_at = max(self._free_at, time.monotonic() + _retry_after(answer, given))
                why = "Discord asks to wait"
            elif answer.status_code >= requests.codes.internal_server_error:
                why = f"Discord has a problem of its own ({answer.status_code})"
            else:
                raise DiscordError(_refusal(answer.status_code, given), is_final=True)
        raise DiscordError(why)


def _json(answer: requests.Response) -> Any:  # noqa: ANN401
    try:
        return answer.json() if answer.content else None
    except ValueError:
        return None


def _retry_after(answer: requests.Response, given: Any) -> float:  # noqa: ANN401
    told = given.get("retry_after") if isinstance(given, dict) else None
    try:
        seconds = float(answer.headers.get("Retry-After", 1) if told is None else told)
    except (TypeError, ValueError):
        return 1.0
    return max(0.0, seconds) if math.isfinite(seconds) else 1.0


def _refusal(status: int, given: Any) -> str:  # noqa: ANN401
    code = given.get("code") if isinstance(given, dict) else None
    if status == requests.codes.unauthorized:
        return FATAL[4004]
    if code in NO_DIRECT_MESSAGES:
        return "Discord delivers nothing to the owner: you and the bot need a server in common that allows direct messages"
    return f"Discord refused a request ({status}{f', code {code}' if isinstance(code, int) else ''})"


def fetch_photo(url: str, largest: int) -> bytes:
    """Return the bytes of a photo that somebody put in the channel, only from Discord itself and without the token.

    Raises:
        DiscordError: It could not be fetched, or is larger than this many bytes
    """
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc not in PHOTO_HOSTS:
        msg = "that photo is not at Discord"
        raise DiscordError(msg, is_final=True)
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.get(url, timeout=REQUEST_WAIT, allow_redirects=False, stream=True, headers={"User-Agent": AGENT}) as answer:
                data = b"" if answer.status_code != requests.codes.ok else answer.raw.read(largest + 1, decode_content=True)
    except (requests.RequestException, HTTPError, OSError) as error:
        msg = f"a photo could not be fetched ({type(error).__name__})"
        raise DiscordError(msg) from None
    if not 0 < len(data) <= largest:
        msg = "a photo could not be fetched, or is too large"
        raise DiscordError(msg)
    return data


def is_of_discord(url: object) -> bool:
    """Tell whether an address is a safe one of Discord's Gateway, because the token is sent there."""
    try:
        parts = urlsplit(url) if isinstance(url, str) else None
        if parts is None or parts.scheme != "wss" or parts.port not in {None, 443} or "@" in parts.netloc:
            return False
    except ValueError:
        return False
    host = parts.hostname or ""
    return host == "discord.gg" or host.endswith(".discord.gg")


class _LostError(Exception):
    """The connection has to be made anew; the text says why."""


class _RefusedError(Exception):
    """Discord will not have this bot; trying again would not help."""


class Gateway:
    """Hears what happens on Discord. `run` keeps the connection until it is told to stop or Discord refuses for good."""

    def __init__(
        self,
        token: str,
        intents: int,
        *,
        on_event: Callable[[str, dict[str, Any]], None],
        stopping: threading.Event,
        url: str = GATEWAY,
    ) -> None:
        """Prepare. `on_event` gets the name and the content of each event, and has to return at once."""
        self.state = "not started"  # "connected", or why not
        self.is_refused = False
        self._token = token
        self._intents = intents
        self._on_event = on_event
        self._stopping = stopping
        self._url = url
        self._session: str | None = None
        self._resume_url: str | None = None
        self._sequence: int | None = None
        self._connection: ClientConnection | None = None
        self._presence: dict[str, Any] | None = None
        self._logger = get_component_logger(component="living", name="discord", level=logging.INFO)
        self._wire_logger = logging.getLogger("living.discord.wire")
        self._wire_logger.disabled = True  # it would write down whole messages, the login among them

    def run(self) -> None:
        """Connect again and again, with growing waits."""
        failures = 0
        self.state = "connecting"
        while not self._stopping.is_set():
            if failures >= TRIES_TO_RESUME:
                self._forget_session()
            began = time.monotonic()
            try:
                self._connect_once()
            except _RefusedError as error:
                self.is_refused = True
                self._changed(str(error))
                return
            except _LostError as error:
                self._changed(f"connection lost: {error}")
            except Exception as error:  # noqa: BLE001 - whatever failed, it is tried again; the text could hold the token
                self._changed(f"cannot be reached ({type(error).__name__})")
            if time.monotonic() - began > STEADY_AFTER:
                failures = 0
            wait = min(LONGEST_WAIT, FIRST_WAIT * 2 ** min(failures, 20))
            failures += 1
            self._stopping.wait(wait * random.uniform(0.75, 1.0))  # noqa: S311 - not a secret
        self.state = "stopped"

    def show(self, text: str, *, is_idle: bool) -> None:
        """Show a line under the name of the bot. Any thread may call it; without a connection it is shown at the next login."""
        shown = {
            "since": None, "afk": False, "status": "idle" if is_idle else "online",
            "activities": [{"name": "Custom Status", "type": 4, "state": text}],
        }
        if shown == self._presence:
            return
        self._presence, connection = shown, self._connection
        if connection and self.state == "connected":
            with suppress(WebSocketException, OSError):  # the next login shows it
                self._send(connection, PRESENCE, shown)

    def _connect_once(self) -> None:
        connection = connect(
            (self._resume_url or self._url) + VERSION,
            open_timeout=10, close_timeout=1, ping_interval=None, max_size=LARGEST_EVENT, proxy=None, logger=self._wire_logger,
        )
        self._connection = connection
        try:
            self._listen(connection)
        except ConnectionClosed as closed:
            code = closed.rcvd.code if closed.rcvd else None
            if code in FATAL:
                raise _RefusedError(FATAL[code]) from None
            if code in FORGETS_SESSION:
                self._forget_session()
            msg = f"closed by Discord ({code})" if code else "the network went away"
            raise _LostError(msg) from None
        except (WebSocketException, KeyError, TypeError, ValueError, AttributeError) as error:
            msg = f"an unknown message ({type(error).__name__})"
            raise _LostError(msg) from None
        finally:
            self._connection = None
            connection.close(1000 if self._stopping.is_set() else STAYS_OPEN)

    def _listen(self, connection: ClientConnection) -> None:
        """Log in and pass events on, with a heartbeat in between, until something ends it."""
        hello = json.loads(connection.recv(timeout=HELLO_WAIT))
        if hello["op"] != HELLO:
            msg = "Discord did not say hello"
            raise _LostError(msg)
        every = max(0.01, float(hello["d"]["heartbeat_interval"]) / 1000)
        self._log_in(connection)
        next_beat = time.monotonic() + every * random.random()  # noqa: S311 - not a secret
        is_heard = True
        while not self._stopping.is_set():
            left = next_beat - time.monotonic()
            if left <= 0:
                if not is_heard:
                    msg = "no answer to the last heartbeat"
                    raise _LostError(msg)
                self._send(connection, HEARTBEAT, self._sequence)
                is_heard, next_beat = False, time.monotonic() + every
                continue
            try:
                event = json.loads(connection.recv(timeout=min(left, LOOK_EVERY)))
            except TimeoutError:
                continue
            match event["op"]:
                case code if code == HEARD:
                    is_heard = True
                case code if code == HEARTBEAT:
                    self._send(connection, HEARTBEAT, self._sequence)
                case code if code == RECONNECT:
                    msg = "Discord asked to connect again"
                    raise _LostError(msg)
                case code if code == INVALID:
                    if event.get("d") is not True:
                        self._forget_session()
                    msg = "the session has ended"
                    raise _LostError(msg)
                case code if code == DISPATCH:
                    self._dispatch(event)

    def _log_in(self, connection: ClientConnection) -> None:
        if self._session:
            self._send(connection, RESUME, {"token": self._token, "session_id": self._session, "seq": self._sequence})
            return
        self._sequence = None
        shown = {"presence": self._presence} if self._presence else {}
        about = {"os": "linux", "browser": "plant", "device": "plant"}
        self._send(connection, IDENTIFY, {"token": self._token, "intents": self._intents, "properties": about} | shown)

    def _dispatch(self, event: dict[str, Any]) -> None:
        name, data = event["t"], event["d"]
        if name == "READY":
            url = data["resume_gateway_url"]
            is_safe = is_of_discord(url)  # else the next login is a new one, at the usual address
            self._session, self._resume_url = (data["session_id"], url.rstrip("/")) if is_safe else (None, None)
        if name in {"READY", "RESUMED"}:
            self._changed("connected")
            if name == "RESUMED" and self._presence and self._connection:
                self._send(self._connection, PRESENCE, self._presence)
        self._on_event(name, data)
        self._sequence = event["s"]  # after it was passed on, so that a failure lets Discord send it again

    @staticmethod
    def _send(connection: ClientConnection, code: int, data: object) -> None:
        connection.send(json.dumps({"op": code, "d": data}))

    def _forget_session(self) -> None:
        self._session = self._resume_url = self._sequence = None

    def _changed(self, state: str) -> None:
        if state != self.state:
            self._logger.log(logging.INFO if state == "connected" else logging.WARNING, "discord: %s", state)
        self.state = state
