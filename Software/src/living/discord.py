"""Lets the owner talk with the plant on Discord, both ways, and others only in one channel and only if the owner wants that.

Threads, so that the life never waits for Discord:

    gateway   hears events, and throws away at once whatever is not said by somebody whom the plant hears
    hearing   collects what somebody types, asks the plant, and hands on the answer
    commands  answers commands, and shows under its name how the plant feels
    sending   sends answers and unasked words, one after the other

Discord vouches for the account, so what it says counts as said by the owner, or by the person with that username: a name
belongs to one account for good, and no words make somebody another person. A message counts as heard once its moment is
saved. At each new login the messages since then are fetched; those of the last day are heard together, as one message.

In the channel with everybody people also talk with each other, and the plant hears that too. Code knows when words are surely
for the plant: they tag it, reply to it, hold its name, or go on with a talk. It also knows whom else they tag or answer. Of all
that is not surely for it the plant judges itself whether to join in, and mostly stays out. When somebody asked everybody
something and nobody writes for a while, it looks once more.
"""

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime, timedelta
from itertools import groupby
import logging
import queue
import random
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Final, NamedTuple
from urllib.parse import quote

from src.inner_life.listening import is_name
from src.inner_life.moment import SOMEBODY_ELSE
from src.inner_life.opinions import brings_up, find, key_of
from src.inner_life.ports import ServiceError
from src.inner_life.talking import NOD_REASON, OVERHEARD_REASON
from src.inner_life.types import Heard, Moment, Reply
from src.utils import get_time
from src.utils.logging_config import get_component_logger

from .discord_commands import Asked, Commands, read_command
from .discord_group import POLL_RESULT, ChannelGroup
from .discord_wire import GATEWAY, DiscordError, Gateway, Rest, fetch_photo
from .ledger import Ledger
from .seeing import KINDS, LARGEST_PHOTO, read_photo
from .service import BusyError, Service
from .views import feeling_now

GUILD_MESSAGES: Final = 1 << 9
GUILD_REACTIONS: Final = 1 << 10
DIRECT_MESSAGES: Final = 1 << 12
MESSAGE_CONTENT: Final = 1 << 15  # privileged; direct messages do not need it
ORDINARY: Final = frozenset({0, 19})  # a message and a reply; every other type is written by Discord itself
DIRECT: Final = 1  # type of a channel between two
LONGEST_MESSAGE: Final = 2000  # characters
LONGEST_LINE: Final = 128  # characters under its name
NO_PREVIEWS: Final = 1 << 2  # of links

TOKEN: Final = re.compile(r"[\w.-]+", re.ASCII)
PLANTS_AT_END: Final = re.compile(r"(?:\s*[🌿🌱]\ufe0f?)+\s*$")
EMOJI_AT_END: Final = re.compile(r"[\u2600-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff]\ufe0f?\s*$")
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
TOGETHER: Final = 600.0  # seconds in which others who spoke count as taking part, so that an answer shows whom it is for
PHOTOS_A_DAY: Final = 5  # of one person; each costs one call more
GOES_ON_FOR: Final = 300_000  # milliseconds after an answer in which the same person need not call it again
NOBODY_FOR: Final = 180.0  # seconds without any message after a question to everybody, before the plant looks at it again
SLEPT_FOR: Final = timedelta(minutes=2)  # longer than that wait by the clock: the computer slept, and others may have written
SHOW_EVERY: Final = 60.0  # seconds between two looks at how it feels, for the line under its name
SIGNS_A_DAY: Final = 5  # of one person that count
KIND: Final = frozenset("❤🧡💛💚💙💜🤍🤎🖤💗💖💕🥰😍😘😊🙂😄😂🤣👍👏🙌🤗🫶🌱🌿🌸🌻🌞✨🎉🔥💯🙏")
UNKIND: Final = frozenset("👎😠😡🤬🖕🤮🤢💩😒🙄")
WARM, GLAD, PLAIN, SORE, RESTING = "💚", "🌿", "🌱", "🥀", "🌙"  # what the plant gives itself
FUNNY: Final = "😄"  # what it gives to words that it answers as well
SIGN_BESIDE: Final = 0.4  # chance of an emoji on words that amused it or did it good, besides its answer
IN_TWO: Final = 0.35  # chance that an answer of more than one sentence comes as two messages, as people type
TYPES: Final = 12.0  # characters in a second, between two such messages
LONGEST_TYPING: Final = 5.0  # seconds
ENDS: Final = re.compile(r"(?<=[.!?…])\s+(?=[^\W\d_])")  # of a sentence, with words after it
POSTS_BETWEEN: Final = 3  # without an emoji at the end, before a plant may end one again
FEWEST_LETTERS: Final = 4  # of a username that is no ordinary word
DISCORD_BEGAN: Final = 1_420_070_400_000  # its numbers hold the milliseconds since then


class Message(NamedTuple):
    """Something that a person sent. `username` is unique on Discord, but can change; the account cannot."""

    channel: str
    number: int
    text: str
    has_file: bool
    account: str
    username: str
    photo: str | None = None  # where Discord keeps it
    is_addressed: bool = True  # by itself it is surely meant for the plant
    is_for_other: bool = False  # it tags or answers somebody else, and not the plant
    to: str | None = None  # the account of that person; None for a bot


class Answered(NamedTuple):
    """Whom the plant answered last in the channel with everybody."""

    account: str
    about: int  # their message
    at: int  # the number that a message would have had at the time of the answer


class Written(NamedTuple):
    """That a person wrote something, without the words."""

    number: int
    account: str
    is_for_other: bool


class Unanswered(NamedTuple):
    """The last thing that somebody asked everybody, as long as nobody has written after it."""

    number: int
    who: str
    text: str
    at: datetime
    look_at: float


class Sign(NamedTuple):
    """An emoji that somebody put on words of the plant."""

    account: str
    username: str
    is_kind: bool


class Result(NamedTuple):
    """What Discord tells when a question to everybody has closed."""

    data: dict[str, Any]


class Letter(NamedTuple):
    """Something to send. Each part has a mark, so that Discord does not show it twice when it is sent again."""

    channel: str | None  # None is the direct messages of the owner
    parts: deque[tuple[str, str]]
    written: float
    about: int | None = None  # the message that it answers
    emoji: str | None = None  # put on that message, in place of words
    poll: dict[str, Any] | None = None  # sent in place of the words, which it holds
    types_for: float = 0.0  # seconds before it goes, because it follows on another message


class Discord:
    """The bot. `start` it, and `stop` it once."""

    def __init__(self, service: Service, ledger: Ledger, token: str | None, *, rest: Rest | None = None, url: str = GATEWAY) -> None:
        """Join it to the plant; nothing is sent yet."""
        settings = service.config.discord
        self._service = service
        self._ledger = ledger
        self._owner, self._owner_name, self._channel = settings.owner_id, settings.owner_name, settings.channel_id
        self._is_only_there, self._hears_everyone = settings.only_channel, settings.everyone
        self._most_a_day = settings.messages_per_person
        self._stopping = threading.Event()
        self._can_start = token is not None and TOKEN.fullmatch(token) is not None
        self._rest = rest or Rest(token or "", self._stopping)
        intents = (0 if self._is_only_there else DIRECT_MESSAGES) | (GUILD_MESSAGES | MESSAGE_CONTENT if self._channel else 0)
        intents |= GUILD_REACTIONS if self._is_only_there else 0
        self._gateway = Gateway(token or "", intents, on_event=self._on_event, stopping=self._stopping, url=url)
        self._direct: str | None = None  # the channel with the owner
        self._me: str | None = None
        self._inbox: queue.Queue[Message | Sign | Result | None] = queue.Queue(WAITING)
        self._outbox: queue.Queue[Letter | None] = queue.Queue(UNSENT)
        self._asked: queue.Queue[Asked | str | None] = queue.Queue(WAITING)  # commands, or the application at each new login
        self._chance: Callable[[], float] = random.random  # noqa: S311 - not a secret
        self._naming = threading.Lock()
        self._show_at = 0.0
        self._commands = Commands(
            service, ledger, self._rest, name_of=self._name_of, tells_secret=self._tells_secret,
            may_ask=lambda account: account == self._owner or self._hears_everyone,
        )
        self._group = ChannelGroup(service, ledger, lambda number, emoji: self._react(str(self._channel), number, emoji))
        if self._is_only_there and self._hears_everyone:
            service.group = self._group
        self._has_missed = threading.Event()  # messages may have come while it was away
        self._catch_up_after = 0.0
        self._held: deque[Message] = deque(maxlen=WAITING)  # they came before the missed ones could be read
        self._newest: dict[str, int] = {}
        self._spoke: dict[str, float] = {}  # when each account last did
        self._wrote: deque[Written] = deque(maxlen=WAITING)
        self._last_there = 0  # the newest message in the channel, also of a bot or of the plant
        self._unanswered: Unanswered | None = None
        self._answered: Answered | None = None
        self._usernames: dict[str, str] = {}  # what each account is called on Discord now
        self._had_emoji: deque[bool] = deque(maxlen=POSTS_BETWEEN)  # at the end of what the plant said last in the channel
        self._noticed: dict[str, float] = {}
        self._problems: dict[str, str] = {}
        self._sent = self._unsent = 0
        self._logger = get_component_logger(component="living", name="discord", level=logging.INFO)
        self._threads = [
            threading.Thread(target=self._gateway.run, name="discord gateway", daemon=True),
            threading.Thread(target=self._again_and_again, args=(self._hear_next,), name="discord hearing", daemon=True),
            threading.Thread(target=self._again_and_again, args=(self._serve_next,), name="discord commands", daemon=True),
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
        if self._hears_everyone:
            self._logger.warning("what everybody in the channel on Discord says, also to each other, goes to its language model")
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """End within about two seconds. What the plant has not heard yet, it hears at the next start."""
        self._stopping.set()
        for box in (self._inbox, self._outbox, self._asked):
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
            "only_there": self._is_only_there,
            "hears_everyone": self._hears_everyone,
            "sent": self._sent,
            "waiting_to_be_sent": self._outbox.qsize(),
            "given_up": self._unsent,
            "problem": self.problem,
        }

    # ---------- hearing ----------

    def _on_event(self, name: str, data: dict[str, Any]) -> None:
        """Keep what the owner says. Runs in the thread of the gateway, so it never waits."""
        if name == "MESSAGE_CREATE" and data.get("channel_id") == self._channel:
            self._last_there = max(self._last_there, int(data["id"]))
        if name == "READY":
            self._me = str(data["user"]["id"])
            self._has_missed.set()
            if self._is_only_there:
                self._ask(str((data.get("application") or {}).get("id") or self._me))
        elif name == "INTERACTION_CREATE" and self._is_only_there and (asked := read_command(data, self._channel)):
            self._ask(asked)
        elif name == "MESSAGE_CREATE" and self._is_for_plant(data) and (message := self._read(data)):
            try:
                self._inbox.put_nowait(message)
            except queue.Full:
                self._logger.warning("discord: too many messages at once")

        elif name == "MESSAGE_CREATE" and self._is_result(data):
            with suppress(queue.Full):
                self._inbox.put_nowait(Result(data))
        elif name == "MESSAGE_REACTION_ADD" and (sign := self._read_sign(data)):
            with suppress(queue.Full):
                self._inbox.put_nowait(sign)

    def _ask(self, what: Asked | str) -> None:
        with suppress(queue.Full):
            self._asked.put_nowait(what)

    def _serve_next(self) -> None:
        """Answer one command, and keep the line under its name up to date."""
        try:
            asked = self._asked.get(timeout=1)
        except queue.Empty:
            asked = None
        if isinstance(asked, str) and self._channel:
            self._commands.register(asked, self._channel)
        elif isinstance(asked, Asked):
            self._commands.answer(asked)
        if self._is_only_there and time.monotonic() >= self._show_at and not self._stopping.is_set():
            self._show_at = time.monotonic() + SHOW_EVERY
            self._show_feeling()

    def _show_feeling(self) -> None:
        """Show how it feels, and nothing of why, because that can be about a person."""
        life, now = self._service.life, self._service.now()
        if life.state is None:
            return
        is_quiet = self._wants_quiet()
        if (line := self._group.line()) and not is_quiet:
            self._gateway.show(f"💭 {line}", is_idle=False)
            return
        words = "wants some quiet for now" if is_quiet else f"feels {feeling_now(life, self._service.store, now)['words']}"
        self._gateway.show(f"{RESTING if is_quiet else PLAIN} {words}"[:LONGEST_LINE], is_idle=is_quiet)

    def _wants_quiet(self) -> bool:
        return self._service.life.feels_like_talking(self._service.now())["quiet_until"] is not None

    def _is_result(self, data: dict[str, Any]) -> bool:
        """Tell whether Discord says here what people chose when the plant asked them something."""
        is_mine = self._me is not None and (data.get("author") or {}).get("id") == self._me
        return is_mine and data.get("type") == POLL_RESULT and data.get("channel_id") == self._channel

    def _read_sign(self, data: dict[str, Any]) -> Sign | None:
        """Return a plainly kind or unkind emoji that somebody put on words of the plant; None for any other."""
        user, who = (data.get("member") or {}).get("user") or {}, str(data.get("user_id"))
        is_there = self._is_only_there and data.get("channel_id") == self._channel
        if not is_there or self._me is None or data.get("message_author_id") != self._me or who == self._me or user.get("bot"):
            return None
        if who != self._owner and not self._hears_everyone:
            return None
        emoji = data.get("emoji") or {}
        face = "" if emoji.get("id") else str(emoji.get("name") or "")[:1]  # one of the server itself can mean anything
        return Sign(who, str(user.get("username") or ""), face in KIND) if face in KIND | UNKIND else None

    def _is_for_plant(self, data: dict[str, Any]) -> bool:
        """Tell whether a message came in the place where the plant listens."""
        channel = data.get("channel_id")
        if data.get("guild_id") is not None:
            return self._channel is not None and channel == self._channel
        return not self._is_only_there and data.get("channel_type", DIRECT) == DIRECT and self._direct in {None, channel}

    def _read(self, data: dict[str, Any]) -> Message | None:
        """Return a message of somebody whom the plant hears; None for one of anybody or anything else."""
        author = data.get("author") or {}
        is_heard = author.get("id") == self._owner or (self._hears_everyone and str(author.get("id") or "").isdigit())
        if not is_heard or author.get("system") or author.get("bot") or data.get("webhook_id") or data.get("type") not in ORDINARY:
            return None
        for one in (author, *(data.get("mentions") or ())):
            self._learn_username(str(one.get("id")), str(one.get("username") or ""))
        text = HALF_LETTERS.sub("", str(data.get("content") or ""))
        is_addressed = not self._hears_everyone or self._is_called(data, text)
        is_for_other, to = (False, None) if is_addressed else self._to_whom(data)
        self._wrote.append(Written(int(data["id"]), str(author["id"]), is_for_other))
        if self._me:
            text = re.sub(rf"<@!?{self._me}>", "", text)
        text = self._readable(text, data)
        has_file = bool(data.get("attachments") or data.get("sticker_items"))
        username = str(author.get("username") or "")
        return Message(
            str(data["channel_id"]), int(data["id"]), text.strip(), has_file, str(author["id"]), username, _photo_in(data), is_addressed,
            is_for_other, to,
        )

    def _is_called(self, data: dict[str, Any], text: str) -> bool:
        """Tell whether a message tags the plant, replies to it, or holds its name."""
        called, answered = _called_in(data)
        name = self._service.config.name
        has_name = name is not None and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE) is not None
        is_tagged = self._me in called or f"<@{self._me}>" in text or f"<@!{self._me}>" in text
        return has_name or is_tagged or (answered is not None and answered == self._me)

    def _goes_on(self, one: Message) -> bool:
        """Tell whether a message goes on with a talk: the plant answered this person last, not long ago, and nobody came in between."""
        last = self._answered
        if last is None or one.is_for_other or one.account != last.account or one.number - last.at > GOES_ON_FOR << 22:
            return False
        between = [it for it in self._wrote.copy() if last.about < it.number < one.number]
        return not any(it.is_for_other or it.account != one.account for it in between)

    @staticmethod
    def _readable(text: str, data: dict[str, Any]) -> str:
        """Put words in place of the codes in which Discord sends channels, groups, times and emoji of a server."""
        text = re.sub(r"<#(\d+)>", lambda found: "this channel" if found[1] == str(data["channel_id"]) else "another channel", text)
        text = re.sub(r"<@&\d+>", "a group", text)
        text = re.sub(r"<a?:(\w+):\d+>", r":\1:", text)
        return re.sub(r"<t:-?\d+(?::\w)?>", "a certain time", text)

    def _learn_username(self, account: str, username: str) -> None:
        """Remember what an account is called now. A username that somebody else had before is no longer theirs."""
        if not username:
            return
        for other, theirs in self._usernames.copy().items():
            if theirs == username and other != account:
                self._usernames.pop(other, None)
        self._usernames[account] = username

    def _with_names(self, text: str) -> str:
        """Call people in a message by the name under which the plant knows them, in place of their tag or username."""
        usernames = self._usernames.copy()
        accounts = {username.lower(): account for account, username in usernames.items()}
        any_of_them = "|".join(re.escape(one) for one in sorted(accounts, key=len, reverse=True)) or "(?!)"

        def name(found: re.Match[str]) -> str:
            tagged, at, username = found.groups()
            account = tagged or accounts.get(username.lower())
            if account is None or (username and not at and _is_ordinary(username)):
                return found[0]
            known = self._owner_name if account == self._owner else self._ledger.name_of(account)
            if tagged:
                return known or usernames.get(account, "somebody")
            return known if known and key_of(known) != key_of(username) else found[0]

        # Not in a longer word, a name with a number such as anna_92-2, or an address
        whole = rf"(?<![\w/@])(?<!\w[.-])(@?)({any_of_them})(?!\w|[.@]\w|-\d)"
        return re.sub(rf"<@!?(\d+)>|{whole}", name, text, flags=re.IGNORECASE)

    def _to_whom(self, data: dict[str, Any]) -> tuple[bool, str | None]:
        """Tell whether a message tags or answers somebody else than its writer, and the account of that person; None for a bot."""
        answered = data.get("referenced_message") or {}
        first = {**(answered.get("author") or {}), **({"bot": True} if answered.get("webhook_id") else {})}
        others = [one for one in (first, *(data.get("mentions") or ())) if one.get("id") not in {None, self._me, data["author"]["id"]}]
        people = [one for one in others if not one.get("bot")]
        for one in people:
            self._learn_username(str(one["id"]), str(one.get("username") or ""))
        return bool(others), str(people[0]["id"]) if people else None

    def _hear_next(self) -> None:
        """Wait for messages, and answer them once the owner stops typing."""
        self._held.extend(self._collected())
        if self._stopping.is_set():
            return
        if self._has_missed.is_set() and time.monotonic() >= self._catch_up_after:
            self._held.extend(self._catch_up(tuple(self._held)))
            self._unanswered = None  # others may have written meanwhile
        if self._has_missed.is_set():
            return  # a newer message that counts as heard would hide the missed ones for good
        messages = tuple(self._held)
        self._held.clear()
        fresh = sorted(self._not_heard_yet(messages), key=lambda one: (one.channel, one.number))
        for (channel, *_), those in groupby(fresh, key=lambda one: (one.channel, *_from_and_to(one))):
            if not self._answer(channel, list(those)):
                return
        self._look_again()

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
            if isinstance(message, Sign):
                self._see(message)
                continue
            if isinstance(message, Result):
                self._take_result(message)
                continue
            messages.append(message)
        return messages

    def _take_result(self, result: Result) -> None:
        try:
            self._group.take_result(result.data)
        except (BusyError, sqlite3.Error) as error:
            self._logger.warning("discord: what people chose was not noticed (%s)", type(error).__name__)

    def _see(self, sign: Sign) -> None:
        """Let the plant notice an emoji on its words. One that comes at a bad time is let go."""
        try:
            if self._ledger.spend(f"discord sign {sign.account}", get_time().date(), SIGNS_A_DAY):
                self._service.notice_sign(self._name_of(sign.account, sign.username), is_kind=sign.is_kind)
        except (BusyError, sqlite3.Error) as error:
            self._logger.warning("discord: an emoji was not noticed (%s)", type(error).__name__)

    def _name_of(self, account: str, username: str) -> str:
        """Return under which name the plant remembers an account: the username that it had first, or for the owner that of the settings."""
        if account == self._owner:
            return self._owner_name
        with self._naming:  # two threads can meet somebody at once
            return self._name_kept(account, username)

    def _name_kept(self, account: str, username: str) -> str:
        if name := self._ledger.name_of(account):
            return name
        wanted = re.sub(r"^[\W\d_]+", "", username, flags=re.ASCII)[:26]
        wanted = wanted if is_name(wanted) else "Guest"
        config, state = self._service.config, self._service.life.state
        taken = {key_of(one) for one in (None, self._owner_name, config.name, *(it.name for it in config.neighbours))}
        for number in range(1, 1000):
            name = wanted if number == 1 else f"{wanted}-{number}"
            # Whoever gave this name on the page need not be the same person, and may have told things about themselves
            known = find(state.opinions, name) if state else None
            is_met = known is not None and bool(known.known or known.evidence or known.promises)
            if key_of(name) in taken or is_met or self._ledger.account_of(key_of(name)):
                continue
            self._ledger.keep_name(account, key_of(name), name)
            return name
        msg = "no name is free"
        raise ValueError(msg)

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
        for place in (*(() if self._is_only_there else (None,)), *([self._channel] if self._channel else [])):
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
            for one in filter(self._is_result, given):
                self._take_result(Result(one))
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
            self._answer_missed(channel, earlier)
        elif newest > last and not live:
            self._keep_heard(channel, newest)
        return later

    # ---------- answering ----------

    def _answer_missed(self, channel: str, messages: Sequence[Message]) -> None:
        """Answer everybody who wrote meanwhile once, whoever has waited longest first. What they said to others is heard apart."""
        waiting: dict[tuple[str, bool, str | None], list[Message]] = {}
        for one in messages:
            waiting.setdefault(_from_and_to(one), []).append(one)
        while waiting:
            those = waiting.pop(next(iter(waiting)))
            first_left = min((left[0].number for left in waiting.values()), default=None)
            if not self._answer(channel, those, only_once=True, up_to=None if first_left is None else first_left - 1):
                return
        self._keep_heard(channel, max(one.number for one in messages))

    def _answer(self, channel: str, messages: Sequence[Message], *, only_once: bool = False, up_to: int | None = None) -> bool:
        """Let the plant hear messages of one person as one, or as a few when too long together, and hand on what it answers.

        All of them are to the same other person, or none is.

        `up_to` is the last number that may count as heard, because others wait. False when the service stops before all is heard.
        """
        account, now = messages[0].account, time.monotonic()
        who = self._name_of(account, messages[-1].username)
        to = self._name_to(messages[-1])  # before the names are put in the text, so that both are the same
        is_shared = any(other != account and now - at < TOGETHER for other, at in self._spoke.items())
        self._spoke[account] = now
        name, limit = self._service.config.name or "The plant", self._service.config.http.message_limit
        can_see = channel == self._channel and self._is_only_there and self._service.outside.eyes is not None
        messages = [one._replace(text=self._with_names(one.text), photo=one.photo if can_see else None) for one in messages]
        is_for_it = self._is_addressed(messages)  # else no notice tells them anything about words that were not for it
        if is_for_it and any(one.has_file and not one.photo for one in messages):
            what = "only photos (JPEG, PNG or WebP, at most 5 MB)" if can_see else "no photos or files here; the page can show it a photo"
            self._notice(channel, "photo", f"{name} can see {what}.")
        words = [one for one in messages if one.text or one.photo]
        if any(len(one.text) > limit for one in words):
            if is_for_it:
                self._post(channel, f"*{name} did not hear that: a message can have at most {limit} characters.*")
            words = [one for one in words if len(one.text) <= limit]
        groups = _joined(words, limit)
        if only_once and len(groups) > 1:
            groups = groups[-1:]
            if is_for_it:
                self._post(channel, f"*{name} was away, and heard only the last of your messages.*")

        def keep(number: int) -> None:
            self._keep_heard(channel, number if up_to is None else min(number, up_to))

        for those in groups:
            is_addressed = self._is_addressed(those)
            group = those if is_addressed else [one._replace(photo=None) for one in those if one.text]  # a look is paid for
            if not group:
                continue
            if account != self._owner and not self._has_time_for(account, is_addressed=is_addressed):
                if is_addressed:
                    self._notice(channel, f"enough {account}", f"{name} has listened to {who} enough for today.")
                continue
            if not self._talk(group, who, name, is_shared=is_shared, is_addressed=is_addressed, to=to):
                return False  # it stops; the rest is heard at the next start
            keep(group[-1].number)
        keep(max(one.number for one in messages))
        return True

    def _is_addressed(self, messages: Sequence[Message]) -> bool:
        return any(one.is_addressed or self._goes_on(one) for one in messages)

    def _name_to(self, one: Message) -> str | None:
        """Return the name of the other person to whom a message is; None when it is to nobody in particular."""
        if one.to is None or one.to == self._owner:
            return one.to and self._owner_name
        username = self._usernames.get(one.to)
        return self._name_of(one.to, username) if username else self._ledger.name_of(one.to)

    def _has_time_for(self, account: str, *, is_addressed: bool) -> bool:
        """Count words of somebody. What may not be for the plant has a count of its own, so that it takes nothing from their talks."""
        what = f"discord {account}" if is_addressed else f"discord overheard {account}"
        try:
            return self._ledger.spend(what, get_time().date(), self._most_a_day)
        except sqlite3.Error:
            return False

    def _talk(
        self, group: Sequence[Message], who: str, name: str, *, is_shared: bool, is_addressed: bool, to: str | None = None,
    ) -> bool:
        """Say something to the plant and hand on its answer. False when the service stops before the plant has heard it.

        When nobody surely spoke to it, it shows no typing, and nothing is told about what went wrong.
        """
        channel, about, text = group[-1].channel, group[-1].number, "\n".join(one.text for one in group if one.text)
        photo = next((one.photo for one in reversed(group) if one.photo), None)
        is_there = channel == self._channel
        try:
            with self._typing(channel) if is_addressed else nullcontext():
                how = {
                    "is_vouched": True, "can_nod": is_there and self._is_only_there, "is_overheard": is_there, "is_addressed": is_addressed,
                    "to": to or (SOMEBODY_ELSE if group[-1].is_for_other else None),  # a bot has no name that the plant knows
                }
                moment = self._show_photo(photo, group[-1].account, text, who, how) if photo else None
                if moment is None and not text:
                    self._notice(channel, "no photo", f"{name} could not look at that photo.")
                    return True
                moment = moment or self._service.talk(text, who, **how)
        except BusyError:
            if self._stopping.is_set() or self._service.stopping.is_set():
                return False
            if is_addressed:
                self._post(channel, f"*{name} was busy and did not hear that. Say it again in a while.*")  # each time, because each is lost
            return True
        except Exception as error:  # noqa: BLE001 - as on the page: it is told, and the bot goes on
            self._service.note_error("a message from Discord failed", error)
            if is_addressed:
                self._post(channel, f"*Something went wrong, so {name} did not hear that.*")
            return True
        is_theirs = group[-1].is_for_other and (moment.heard is None or moment.heard.joining == "stay out")
        if is_there and not is_theirs:
            self._group.keep(about, who, text)
        if moment.reply and moment.reply.reason == OVERHEARD_REASON:
            has_emoji = not is_theirs and self._group.pass_by(about, text, moment.heard, wants_quiet=self._wants_quiet())
            if moment.heard and moment.heard.asks_everybody and not has_emoji:
                self._unanswered = Unanswered(about, who, text, get_time(), time.monotonic() + NOBODY_FOR)
            return True
        self._hand_on(moment, group[-1], text, name, is_shared=is_shared, is_addressed=is_addressed)
        return True

    def _look_again(self) -> None:
        """Let the plant look once more at what somebody asked everybody, when nobody at all has written since."""
        one = self._unanswered
        if one is None:
            return
        if self._last_there > one.number:
            self._unanswered = None
            return
        if time.monotonic() < one.look_at:
            return
        self._unanswered = None
        has_slept = get_time() - one.at > timedelta(seconds=NOBODY_FOR) + SLEPT_FOR
        if has_slept or self._gateway.state != "connected" or self._group.has_emoji(one.number) or self._stopping.is_set():
            return
        try:
            moment = self._service.join_later(one.who, one.text, lambda: self._last_there <= one.number)
        except BusyError:
            return
        except Exception as error:  # noqa: BLE001 - as when it hears something
            self._service.note_error("a second look at a message from Discord failed", error)
            return
        if moment and moment.reply and moment.reply.text:
            self._group.leave(one.number)
            self._say(str(self._channel), moment.reply.text, one.text, one.number, is_reply=True, joins_in=True)

    def _hand_on(self, moment: Moment, last: Message, text: str, name: str, *, is_shared: bool, is_addressed: bool) -> None:
        """Send what came of the words that end with `last`: an answer, an emoji, a notice, or nothing."""
        channel, about, reply, is_there = last.channel, last.number, moment.reply, last.channel == self._channel
        if reply and reply.text:
            joins_in = moment.heard is not None and not moment.heard.is_for_plant
            if joins_in:
                self._group.leave(about)
            elif is_there:  # joining in with others is no answer
                self._answered = Answered(last.account, about, number_at(get_time().timestamp()))
            may_do_more = is_there and self._is_only_there and not joins_in and _is_light(moment.heard)
            if may_do_more and (sign := _sign_beside(moment.heard)) and self._chance() < SIGN_BESIDE:
                self._group.leave(about)
                self._react(channel, about, sign)
            others_wrote = any(one.number > about and one.account != last.account for one in self._wrote.copy())
            self._say(
                channel, reply.text, text, about, is_reply=is_shared or (joins_in and others_wrote), joins_in=joins_in,
                in_two=may_do_more and self._chance() < IN_TWO,
            )
        elif self._is_only_there and reply and (reply.kind == "wants_quiet" or reply.reason == NOD_REASON):
            self._react(channel, about, RESTING if reply.kind == "wants_quiet" else _sign_for(moment))
        elif is_addressed and (why := self._why_no_words(reply, name)):
            self._notice(channel, f"no words {last.account}", why)  # so that nobody waits because somebody else was told

    def _say(
        self, channel: str, text: str, their_words: str, about: int, *, is_reply: bool, joins_in: bool = False, in_two: bool = False,
    ) -> None:
        """Send words of the plant about a message, in the channel never with a secret.

        When it joins in with others, nobody waits for its words, so nobody is told that it kept some to itself.
        """
        if channel != self._channel:
            self._post(channel, text)
        elif self._tells_secret(text, their_words):
            name = self._service.config.name or "The plant"
            if not joins_in:
                self._post(channel, f"*{name} would rather not say that where others can read it.*", about)
        else:
            text = self._without_signature(text)
            first, then = _in_two(text) if in_two else (text, "")
            self._post(channel, first, about if is_reply else None)
            if then:
                self._post(channel, then, types_for=min(LONGEST_TYPING, len(then) / TYPES))

    def _show_photo(self, address: str, account: str, text: str, who: str, how: dict[str, Any]) -> Moment | None:
        """Hold up a photo from the channel, and return the moment; None when it could not be looked at, and nothing has happened."""
        try:
            if account != self._owner and not self._ledger.spend(f"discord photo {account}", get_time().date(), PHOTOS_A_DAY):
                return None
            return self._service.show(read_photo(fetch_photo(address, LARGEST_PHOTO)), text, who, **how)
        except (DiscordError, ServiceError, ValueError, sqlite3.Error) as error:
            self._logger.warning("discord: a photo was not looked at (%s)", type(error).__name__)
            return None

    def _tells_secret(self, text: str, their_words: str = "") -> bool:
        """Tell whether words hold what somebody told in confidence, unless the one who is answered just brought it up here."""
        state = self._service.life.state
        secrets_told = [one.text for person in state.opinions for one in person.known if one.is_secret] if state else []
        return any(
            brings_up(text, one, is_to_them=False) and not brings_up(their_words, one, is_to_them=False) for one in secrets_told
        )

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
        """Take what the plant says by itself, and send it to the owner if it is for them or for nobody in particular.

        With only a channel it goes there, also when it is for somebody who talks there, but never with a secret.
        """
        is_for_owner = to is None or key_of(to) == key_of(self._owner_name)
        if not self._can_start:
            return
        if not self._is_only_there:
            if is_for_owner:
                self._post(None, text)
            return
        try:
            is_for_them = is_for_owner or (self._hears_everyone and self._ledger.account_of(key_of(to)) is not None)
        except sqlite3.Error:
            return
        if is_for_them and not self._tells_secret(text):
            self._post(self._channel, self._without_signature(text), poll=self._group.poll_for(text))

    def _without_signature(self, text: str) -> str:
        """Take a plant off the end of what the plant says in the channel, when it ended with an emoji there just before too."""
        left = PLANTS_AT_END.sub("", text)
        if any(self._had_emoji.copy()) and re.search(r"\w", left):  # else the whole message is an emoji
            text = left
        self._had_emoji.append(EMOJI_AT_END.search(text) is not None)
        return text

    def _notice(self, channel: str, kind: str, text: str) -> None:
        """Tell something that is not said by the plant, each kind at most once an hour."""
        now = time.monotonic()
        if now >= self._noticed.get(kind, now):
            self._noticed[kind] = now + NOTICE_EVERY
            self._post(channel, f"*{text}*")

    def _react(self, channel: str, about: int, emoji: str) -> None:
        with suppress(queue.Full):
            self._outbox.put_nowait(Letter(channel, deque(), time.monotonic(), about, emoji))

    def _post(
        self, channel: str | None, text: str, about: int | None = None, *, poll: dict[str, Any] | None = None, types_for: float = 0.0,
    ) -> None:
        parts = deque((secrets.token_hex(12), part) for part in split(text))
        try:
            self._outbox.put_nowait(Letter(channel, parts, time.monotonic(), about, poll=poll, types_for=types_for))
        except queue.Full:
            self._give_up("too many messages wait")

    def _send_next(self) -> None:
        letter = self._outbox.get()
        failures = 0
        if letter and letter.channel and letter.types_for:
            with self._typing(letter.channel):
                self._stopping.wait(letter.types_for)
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
                if letter.emoji and error.is_final:
                    return  # the message is gone, or it may not; words still go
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
        if letter.emoji:
            self._rest.call("PUT", f"/channels/{channel}/messages/{letter.about}/reactions/{quote(letter.emoji)}/@me")
        answers = {"message_reference": {"message_id": str(letter.about), "fail_if_not_exists": False}} if letter.about else {}
        while letter.parts:
            mark, text = letter.parts[0]
            if letter.poll:
                sent = self._rest.call("POST", f"/channels/{channel}/messages", {"poll": letter.poll, "nonce": mark, "enforce_nonce": True})
                letter.parts.clear()
                if isinstance(sent, dict) and str(sent.get("id", "")).isdigit():
                    self._group.asked(int(sent["id"]))
                return
            self._rest.call("POST", f"/channels/{channel}/messages", {
                "content": text, "allowed_mentions": {"parse": []}, "flags": NO_PREVIEWS, "nonce": mark, "enforce_nonce": True, **answers,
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


def _from_and_to(one: Message) -> tuple[str, bool, str | None]:
    """Return what messages that are heard together have in common, besides the channel."""
    return one.account, one.is_for_other, one.to


def _sign_for(moment: Moment) -> str:
    """Return the emoji that fits how it took the words and how it feels."""
    effect = moment.heard.effect if moment.heard else 0.0
    if effect <= -0.3:
        return SORE
    return WARM if effect >= 0.3 else GLAD if moment.feeling.pleasure > 0.15 else PLAIN


def _is_light(heard: Heard | None) -> bool:
    """Tell whether nothing in words is sad, unkind or a call for help, so that an answer can be playful in its form."""
    if heard is None:
        return False
    is_grave = heard.needs_help or heard.may_need_help or heard.leaves or heard.offence or heard.own_fault or heard.apology
    return not is_grave and heard.their_mood > -0.3


def _sign_beside(heard: Heard) -> str | None:
    """Return the emoji for words that amused it or did it good; None for any other."""
    return FUNNY if heard.fun >= 0.5 else WARM if heard.effect >= 0.3 else None


def _in_two(text: str) -> tuple[str, str]:
    """Return an answer without its last sentence, and that sentence; nothing for it when there is only one."""
    ends = list(ENDS.finditer(text))
    return (text[: ends[-1].start()], text[ends[-1].end() :]) if ends else (text, "")


def _is_ordinary(username: str) -> bool:
    """Tell whether a username can also be a common word, so that it need not mean the person."""
    return sum(one.isalpha() for one in username) < FEWEST_LETTERS or not re.search(r"[\d._]", username)


def _called_in(data: dict[str, Any]) -> tuple[set[str], str | None]:
    """Return the accounts that a message tags, and the one to which it replies."""
    called = {str(one.get("id")) for one in data.get("mentions") or ()}
    return called, ((data.get("referenced_message") or {}).get("author") or {}).get("id")


def _photo_in(data: dict[str, Any]) -> str | None:
    """Return the address of the last photo of a message that the plant could look at."""
    files = data.get("attachments") or ()
    fit = [one for one in files if str(one.get("content_type")).split(";")[0] in KINDS and 0 < int(one.get("size") or 0) <= LARGEST_PHOTO]
    return str(fit[-1].get("url")) if fit else None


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
