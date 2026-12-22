"""Lets the owner talk with the plant on Discord, both ways, and nobody else.

Threads, so that the life never waits for Discord:

    gateway   hears events, and throws away at once whatever is not a message of the owner
    hearing   collects what the owner types, asks the plant, and hands on the answer
    sending   sends answers and unasked words, one after the other

Discord vouches for the account, so what it says counts as said by the owner. A message counts as heard once its moment is
saved. At each new login the messages since then are fetched; those of the last day are heard together, as one message.
"""

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import timedelta
from itertools import groupby
import logging
import queue
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Final, NamedTuple

from src.inner_life.opinions import key_of
from src.inner_life.types import Reply
from src.utils import get_time
from src.utils.logging_config import get_component_logger

from .discord_wire import GATEWAY, DiscordError, Gateway, Rest
from .ledger import Ledger
from .service import BusyError, Service

GUILD_MESSAGES: Final = 1 << 9
DIRECT_MESSAGES: Final = 1 << 12
MESSAGE_CONTENT: Final = 1 << 15  # privileged; direct messages do not need it
ORDINARY: Final = frozenset({0, 19})  # a message and a reply; every other type is written by Discord itself
DIRECT: Final = 1  # type of a channel between two
LONGEST_MESSAGE: Final = 2000  # characters
NO_PREVIEWS: Final = 1 << 2  # of links

TOKEN: Final = re.compile(r"[\w.-]+", re.ASCII)
SENTENCE_END: Final = re.compile(r"""[.!?…]["'”\u2019)]*\s+|\n+""")
HALF_LETTERS: Final = re.compile(r"[\ud800-\udfff]")

QUIET_FOR: Final = 2.0  # seconds without a new message, after which the plant answers
LONGEST_TYPING: Final = 10.0  # seconds in which messages are collected
TYPING_AGAIN: Final = 8.0  # seconds; Discord shows it for ten
WAITING: Final = 100  # messages of the owner
UNSENT: Final = 20  # messages to the owner
WORTH_SENDING: Final = 3600.0  # seconds; after that its words are too old
LONGEST_WAIT: Final = 300.0  # seconds between two tries to send
CATCH_UP_AGAIN: Final = 30.0  # seconds
LATE: Final = timedelta(days=1)  # older messages from while it was away are not answered
FETCHED: Final = 100  # the most that Discord gives at once
NOTICE_EVERY: Final = 3600.0  # seconds between two notices of the same kind
STOP_WAIT: Final = 2.0  # seconds
DISCORD_BEGAN: Final = 1_420_070_400_000  # its numbers hold the milliseconds since then


class Message(NamedTuple):
    """Something that the owner sent."""

    channel: str
    number: int
    text: str
    has_file: bool


class Letter(NamedTuple):
    """Something to send. Each part has a mark, so that Discord does not show it twice when it is sent again."""

    channel: str | None  # None is the direct messages of the owner
    parts: deque[tuple[str, str]]
    written: float


class Discord:
    """The bot. `start` it, and `stop` it once."""

    def __init__(self, service: Service, ledger: Ledger, token: str | None, *, rest: Rest | None = None, url: str = GATEWAY) -> None:
        """Join it to the plant; nothing is sent yet."""
        settings = service.config.discord
        self._service = service
        self._ledger = ledger
        self._owner, self._owner_name, self._channel = settings.owner_id, settings.owner_name, settings.channel_id
        self._stopping = threading.Event()
        self._can_start = token is not None and TOKEN.fullmatch(token) is not None
        self._rest = rest or Rest(token or "", self._stopping)
        intents = DIRECT_MESSAGES | (GUILD_MESSAGES | MESSAGE_CONTENT if self._channel else 0)
        self._gateway = Gateway(token or "", intents, on_event=self._on_event, stopping=self._stopping, url=url)
        self._direct: str | None = None  # the channel with the owner
        self._me: str | None = None
        self._inbox: queue.Queue[Message | None] = queue.Queue(WAITING)
        self._outbox: queue.Queue[Letter | None] = queue.Queue(UNSENT)
        self._has_missed = threading.Event()  # messages may have come while it was away
        self._catch_up_after = 0.0
        self._held: deque[Message] = deque(maxlen=WAITING)  # they came before the missed ones could be read
        self._newest: dict[str, int] = {}
        self._noticed: dict[str, float] = {}
        self._problems: dict[str, str] = {}
        self._sent = self._unsent = 0
        self._logger = get_component_logger(component="living", name="discord", level=logging.INFO)
        self._threads = [
            threading.Thread(target=self._gateway.run, name="discord gateway", daemon=True),
            threading.Thread(target=self._again_and_again, args=(self._hear_next,), name="discord hearing", daemon=True),
            threading.Thread(target=self._again_and_again, args=(self._send_next,), name="discord sending", daemon=True),
        ]
        service.discord = self
        service.on_said = self.say_unasked

    # ---------- begin and end ----------

    def start(self) -> None:
        """Begin to connect; returns at once. Without a good token nothing happens, and the health report says why."""
        if not self._can_start:
            self._logger.error("discord: %s", self.problem)
            return
        self._logger.warning("what %s and the plant say to each other on Discord also passes through Discord", self._owner_name)
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """End within about two seconds. What the plant has not heard yet, it hears at the next start."""
        self._stopping.set()
        for box in (self._inbox, self._outbox):
            with suppress(queue.Full):
                box.put_nowait(None)  # wakes whoever waits
        end = time.monotonic() + STOP_WAIT
        for thread in self._threads:
            if thread.ident is not None:
                thread.join(max(0.0, end - time.monotonic()))

    def _again_and_again(self, step: Callable[[], None]) -> None:
        while not self._stopping.is_set():
            try:
                step()
            except Exception as error:  # noqa: BLE001 - a thread that ends would make the plant deaf or mute
                self._logger.error("discord: something went wrong (%s)", type(error).__name__)  # noqa: TRY400 - a text may hold words
                self._stopping.wait(1)

    # ---------- health ----------

    @property
    def problem(self) -> str | None:
        """What is wrong now, None when nothing is."""
        if not self._can_start:
            return "it is on, but there is no good token in DISCORD_TOKEN or .secrets/discord_token"
        states = [] if self._gateway.state == "connected" else [self._gateway.state]
        return "; ".join(dict.fromkeys([*states, *self._problems.copy().values()])) or None

    def health(self) -> dict[str, Any]:
        """Tell how it does, without anything that was said."""
        return {
            "state": self._gateway.state if self._can_start else "no token",
            "listens_in_channel": self._channel is not None,
            "sent": self._sent,
            "waiting_to_be_sent": self._outbox.qsize(),
            "given_up": self._unsent,
            "problem": self.problem,
        }

    # ---------- hearing ----------

    def _on_event(self, name: str, data: dict[str, Any]) -> None:
        """Keep what the owner says. Runs in the thread of the gateway, so it never waits."""
        if name == "READY":
            self._me = str(data["user"]["id"])
            self._has_missed.set()
        elif name == "MESSAGE_CREATE" and self._is_for_plant(data) and (message := self._read(data)):
            try:
                self._inbox.put_nowait(message)
            except queue.Full:
                self._logger.warning("discord: too many messages at once")

    def _is_for_plant(self, data: dict[str, Any]) -> bool:
        """Tell whether a message came in the place where the plant listens."""
        channel = data.get("channel_id")
        if data.get("guild_id") is not None:
            return self._channel is not None and channel == self._channel
        return data.get("channel_type", DIRECT) == DIRECT and self._direct in {None, channel}

    def _read(self, data: dict[str, Any]) -> Message | None:
        """Return a message if the owner wrote it; None for one of anybody or anything else."""
        author = data.get("author") or {}
        if author.get("id") != self._owner or author.get("bot") or data.get("webhook_id") or data.get("type") not in ORDINARY:
            return None
        text = HALF_LETTERS.sub("", str(data.get("content") or ""))
        if self._me:
            text = re.sub(rf"<@!?{self._me}>", "", text)
        has_file = bool(data.get("attachments") or data.get("sticker_items"))
        return Message(str(data["channel_id"]), int(data["id"]), text.strip(), has_file)

    def _hear_next(self) -> None:
        """Wait for messages, and answer them once the owner stops typing."""
        self._held.extend(self._collected())
        if self._stopping.is_set():
            return
        if self._has_missed.is_set() and time.monotonic() >= self._catch_up_after:
            self._held.extend(self._catch_up(tuple(self._held)))
        if self._has_missed.is_set():
            return  # a newer message that counts as heard would hide the missed ones for good
        messages = tuple(self._held)
        self._held.clear()
        fresh = self._not_heard_yet(messages)
        for channel, those in groupby(sorted(fresh, key=lambda one: (one.channel, one.number)), key=lambda one: one.channel):
            self._answer(channel, list(those))

    def _collected(self) -> list[Message]:
        messages: list[Message] = []
        end = time.monotonic() + LONGEST_TYPING
        while time.monotonic() < end:
            try:
                message = self._inbox.get(timeout=QUIET_FOR if messages else 0.5)
            except queue.Empty:
                break
            if message is None:
                break
            messages.append(message)
        return messages

    def _not_heard_yet(self, messages: Sequence[Message]) -> list[Message]:
        """Leave out what Discord told twice."""
        fresh = []
        for one in sorted(messages, key=lambda one: one.number):
            if one.number > (self._last_heard(one.channel) or 0):
                self._newest[one.channel] = one.number
                fresh.append(one)
        return fresh

    def _last_heard(self, channel: str) -> int | None:
        if channel not in self._newest:
            try:
                last = self._ledger.last_heard(f"discord {channel}")
            except sqlite3.Error:
                return None
            if last is None:
                return None
            self._newest[channel] = last
        return self._newest[channel]

    def _keep_heard(self, channel: str, number: int) -> None:
        self._newest[channel] = max(number, self._newest.get(channel, 0))
        try:
            self._ledger.keep_heard(f"discord {channel}", number)
        except sqlite3.Error as error:
            self._logger.warning("discord: the last message could not be noted (%s)", type(error).__name__)

    def _catch_up(self, live: Sequence[Message]) -> list[Message]:
        """Hear what the owner wrote while the program was off or had lost the connection, before the messages in `live`.

        Returns:
            What was missed after the first of those, to be heard together with them
        """
        self._has_missed.clear()
        later: list[Message] = []
        for place in (None, *([self._channel] if self._channel else [])):
            try:
                channel = place or self._channel_with_owner()
                given = self._rest.call("GET", f"/channels/{channel}/messages?limit={FETCHED}") or []
            except DiscordError as error:
                self._problems["reading"] = str(error)
                if not error.is_final:
                    self._has_missed.set()
                    self._catch_up_after = time.monotonic() + CATCH_UP_AGAIN
                continue
            self._problems.pop("reading", None)
            later += self._hear_missed(channel, given, {one.number for one in live if one.channel == channel})
        return later

    def _hear_missed(self, channel: str, given: Sequence[dict[str, Any]], live: set[int]) -> list[Message]:
        last, newest = self._last_heard(channel), max({int(one["id"]) for one in given} - live, default=0)
        if last is None:  # its first time here: what stands there from before was not meant for it
            self._keep_heard(channel, max((int(one["id"]) for one in given if not live or int(one["id"]) < min(live)), default=0))
            return [one for data in given if live and (one := self._read(data)) and one.number > min(live) and one.number not in live]
        since = max(last, number_at((get_time() - LATE).timestamp()))
        missed = [one for data in given if (one := self._read(data)) and one.number > since and one.number not in live]
        later = [one for one in missed if live and one.number > min(live)]
        if earlier := self._not_heard_yet([one for one in missed if one not in later]):
            self._answer(channel, earlier, only_once=True)
        elif newest > last and not live:
            self._keep_heard(channel, newest)
        return later

    # ---------- answering ----------

    def _answer(self, channel: str, messages: Sequence[Message], *, only_once: bool = False) -> None:
        """Let the plant hear messages as one, or as a few when they are too long together, and hand on what it answers."""
        name, limit = self._service.config.name or "The plant", self._service.config.http.message_limit
        if any(one.has_file for one in messages):
            self._notice(channel, "photo", f"{name} cannot see photos or files here. The page can show it a photo.")
        words = [one for one in messages if one.text]
        if any(len(one.text) > limit for one in words):
            self._post(channel, f"*{name} did not hear that: a message can have at most {limit} characters.*")
            words = [one for one in words if len(one.text) <= limit]
        groups = _joined(words, limit)
        if only_once and len(groups) > 1:
            groups = groups[-1:]
            self._post(channel, f"*{name} was away, and heard only the last of your messages.*")
        for group in groups:
            if not self._talk(channel, "\n".join(one.text for one in group), name):
                return  # it stops; the rest is heard at the next start
            self._keep_heard(channel, group[-1].number)
        self._keep_heard(channel, max(one.number for one in messages))

    def _talk(self, channel: str, text: str, name: str) -> bool:
        """Say something to the plant and hand on its answer. False when the service stops before the plant has heard it."""
        try:
            with self._typing(channel):
                reply = self._service.talk(text, self._owner_name).reply
        except BusyError:
            if self._stopping.is_set() or self._service.stopping.is_set():
                return False
            self._post(channel, f"*{name} was busy and did not hear that. Say it again in a while.*")  # each time, because each is lost
            return True
        except Exception as error:  # noqa: BLE001 - as on the page: it is told, and the bot goes on
            self._service.note_error("a message from Discord failed", error)
            self._post(channel, f"*Something went wrong, so {name} did not hear that.*")
            return True
        if reply and reply.text:
            self._post(channel, reply.text)
        elif why := self._why_no_words(reply, name):
            self._notice(channel, "no words", why)
        return True

    def _why_no_words(self, reply: Reply | None, name: str) -> str | None:
        """Tell why it could not speak. None when it did not want to, because that is its own choice."""
        if reply is None or not reply.reason.startswith("no words"):
            return None
        if self._service.outside.how_to_speak:
            return f"{name} heard you, but has no voice yet. The page tells how to give it one."
        if "reached its limit" in reply.reason:
            return f"{name} heard you, but has used all its calls to the language model for today."
        return f"{name} heard you, but its language model gave no words this time."

    @contextmanager
    def _typing(self, channel: str) -> Iterator[None]:
        """Show that it is typing, for as long as it thinks."""
        is_done = threading.Event()

        def show() -> None:
            while not (is_done.is_set() or self._stopping.is_set()):
                try:
                    self._rest.call("POST", f"/channels/{channel}/typing", tries=1)
                except DiscordError:
                    return  # it is only a nicety
                is_done.wait(TYPING_AGAIN)

        threading.Thread(target=show, name="discord typing", daemon=True).start()
        try:
            yield
        finally:
            is_done.set()

    # ---------- sending ----------

    def say_unasked(self, text: str, to: str | None) -> None:
        """Take what the plant says by itself, and send it to the owner if it is for them or for nobody in particular."""
        if self._can_start and (to is None or key_of(to) == key_of(self._owner_name)):
            self._post(None, text)

    def _notice(self, channel: str, kind: str, text: str) -> None:
        """Tell something that is not said by the plant, each kind at most once an hour."""
        now = time.monotonic()
        if now >= self._noticed.get(kind, now):
            self._noticed[kind] = now + NOTICE_EVERY
            self._post(channel, f"*{text}*")

    def _post(self, channel: str | None, text: str) -> None:
        parts = deque((secrets.token_hex(12), part) for part in split(text))
        try:
            self._outbox.put_nowait(Letter(channel, parts, time.monotonic()))
        except queue.Full:
            self._give_up("too many messages wait")

    def _send_next(self) -> None:
        letter = self._outbox.get()
        failures = 0
        while letter and not self._stopping.is_set():
            if self._gateway.is_refused:
                self._give_up(self._gateway.state)
                return
            if time.monotonic() - letter.written > WORTH_SENDING:
                self._give_up("it waited too long")
                return
            try:
                self._send(letter)
            except DiscordError as error:
                self._problems["sending"] = str(error)
                if error.is_final:
                    self._give_up(str(error))
                    return
                self._stopping.wait(min(LONGEST_WAIT, 2.0**failures))
                failures = min(failures + 1, 20)
            else:
                self._problems.pop("sending", None)
                self._sent += 1
                return

    def _send(self, letter: Letter) -> None:
        channel = letter.channel or self._channel_with_owner()
        while letter.parts:
            mark, text = letter.parts[0]
            self._rest.call("POST", f"/channels/{channel}/messages", {
                "content": text, "allowed_mentions": {"parse": []}, "flags": NO_PREVIEWS, "nonce": mark, "enforce_nonce": True,
            })
            letter.parts.popleft()

    def _give_up(self, why: str) -> None:
        self._unsent += 1
        self._logger.warning("discord: a message is not sent: %s", why)

    def _channel_with_owner(self) -> str:
        """Return the channel for direct messages with the owner, and open it if need be."""
        if self._direct is None:
            given = self._rest.call("POST", "/users/@me/channels", {"recipient_id": self._owner})
            if not (isinstance(given, dict) and str(given.get("id", "")).isdigit()):
                msg = "Discord opened no channel with the owner"
                raise DiscordError(msg)
            self._direct = str(given["id"])
        return self._direct


def split(text: str, longest: int = LONGEST_MESSAGE) -> list[str]:
    """Cut a text into parts that Discord takes: after a sentence, else after a word, else anywhere."""
    parts, left = [], text.strip()
    while len(left) > longest:
        ends = [found.end() for found in SENTENCE_END.finditer(left[: longest + 1])]
        cut = min(ends[-1], longest) if ends else left.rfind(" ", 1, longest + 1)
        cut = cut if cut > 0 else longest
        parts.append(left[:cut].rstrip())
        left = left[cut:].lstrip()
    return [part for part in (*parts, left) if part]


def _joined(messages: Sequence[Message], longest: int) -> list[list[Message]]:
    """Put messages together as long as they fit in one that the plant can hear. The last group gets as much as it can."""
    groups: list[list[Message]] = []
    for one in reversed(messages):
        if groups and sum(len(other.text) + 1 for other in groups[0]) + len(one.text) <= longest:
            groups[0].insert(0, one)
        else:
            groups.insert(0, [one])
    return groups


def number_at(seconds: float) -> int:
    """Return the number that Discord would give to a message at this time."""
    return max(0, int(seconds * 1000) - DISCORD_BEGAN) << 22
