"""What people can ask with a command in the channel: how the plant feels, to water it, and what it knows of them.

Only water costs a call to the language model, because the plant answers it. What it knows of somebody is shown to them alone.
"""

from collections.abc import Callable
import logging
import sqlite3
from typing import Any, Final, NamedTuple
import zlib

from src.inner_life.opinions import find, stance
from src.inner_life.ports import ServiceError
from src.inner_life.types import Known, Moment
from src.utils import get_time
from src.utils.logging_config import get_component_logger

from .discord_wire import DiscordError, Rest
from .ledger import Ledger
from .service import BusyError, Service
from .views import body_now, feeling_now
from .world import WaterError

ASKED, TYPING = 2, 4  # what Discord tells: a command was given, or somebody is still filling one in
SAY, LATER, CHOICES = 4, 5, 8  # what it can be answered with
ONLY_THEM: Final = 1 << 6
TEXT: Final = 3  # a kind of option
LONGEST: Final = 1900  # characters of an answer
MOST_CHOICES: Final = 25
LONGEST_CHOICE: Final = 100
WATERINGS_A_DAY: Final = 2  # by one person
ALL: Final = "everything"
BAR: Final = 8  # squares
THINKS: Final = {
    "offended": "is offended by you", "holds a grudge": "still holds a grudge against you", "torn": "is torn about you",
    "hardly knows them": "hardly knows you yet", "trusts them": "trusts you", "distrusts them": "does not trust you",
}

COMMANDS: Final[list[dict[str, Any]]] = [
    {"name": "mood", "description": "How it feels now, and how its body is"},
    {"name": "water", "description": "Give it some water"},
    {"name": "aboutme", "description": "What it thinks and knows of you. Only you can see the answer"},
    {
        "name": "forget",
        "description": "Let it forget something that you told about yourself. Only you can see this",
        "options": [{"type": TEXT, "name": "what", "description": "Choose from the list", "required": True, "autocomplete": True}],
    },
]


class Asked(NamedTuple):
    """A command that somebody gave. `key` lets this program answer it, so it is never written down."""

    kind: int
    number: str
    key: str
    command: str
    what: str
    account: str
    username: str
    is_here: bool


def read_command(data: dict[str, Any], channel: str | None) -> Asked | None:
    """Return what somebody asked with a command, None when it is something else."""
    user, asked = (data.get("member") or {}).get("user") or data.get("user") or {}, data.get("data") or {}
    if data.get("type") not in {ASKED, TYPING} or not str(user.get("id") or "").isdigit() or user.get("bot"):
        return None
    what = next((str(one.get("value") or "") for one in asked.get("options") or () if one.get("name") == "what"), "")
    is_here = channel is not None and str(data.get("channel_id")) == channel
    command = str(asked.get("name") or "")
    number, key, username = str(data["id"]), str(data["token"]), str(user.get("username") or "")
    return Asked(data["type"], number, key, command, what, str(user["id"]), username, is_here)


class Commands:
    """Answers commands, one after the other."""

    def __init__(
        self, service: Service, ledger: Ledger, rest: Rest, *,
        name_of: Callable[[str, str], str], may_ask: Callable[[str], bool], tells_secret: Callable[[str], bool],
    ) -> None:
        """Join it to the plant. `name_of` gives the name of an account, and `may_ask` tells whether the plant hears it."""
        self._service, self._ledger, self._rest = service, ledger, rest
        self._name_of, self._may_ask, self._tells_secret = name_of, may_ask, tells_secret
        self._application = ""
        self._logger = get_component_logger(component="living", name="discord", level=logging.INFO)

    def register(self, application: str, channel: str) -> None:
        """Tell Discord which commands there are, in the server of the channel only."""
        self._application = application
        try:
            server = str((self._rest.call("GET", f"/channels/{channel}") or {}).get("guild_id") or "")
            if server.isdigit():
                self._rest.call("PUT", f"/applications/{application}/guilds/{server}/commands", COMMANDS)
        except DiscordError as error:
            self._logger.warning("discord: people cannot use commands now: %s", error)

    def answer(self, asked: Asked) -> None:
        """Do what is asked, and say what came of it."""
        try:
            if asked.kind == TYPING:
                self._reply(asked, CHOICES, {"choices": self._choices(asked) if self._is_allowed(asked) else []})
            elif not self._is_allowed(asked):
                self._say(asked, "That works only in the channel of the plant.", is_for_all=False)
            elif asked.command == "mood":
                self._say(asked, self._mood())
            elif asked.command == "water":
                self._water(asked)
            elif asked.command == "aboutme":
                self._say(asked, self._about(self._name_of(asked.account, asked.username)), is_for_all=False)
            elif asked.command == "forget":
                self._forget(asked)
        except DiscordError as error:
            self._logger.warning("discord: a command was not answered: %s", error)

    def _is_allowed(self, asked: Asked) -> bool:
        return asked.is_here and self._may_ask(asked.account)

    # ---------- what they do ----------

    def _mood(self) -> str:
        """Tell the feeling that it lets be seen, and the needs, and nothing of what caused them, because that can be about a person."""
        life, store, now = self._service.life, self._service.store, self._service.now()
        name, needs = self._service.config.name or "The plant", body_now(life, store, now)["needs"]
        lines = [f"**{name} feels {feeling_now(life, store, now)['shows']}.**"]
        if quiet := life.feels_like_talking(now)["quiet_until"]:
            lines.append(f"It wants some quiet until about {quiet.astimezone(now.tzinfo):%H:%M}.")
        lines += [f"{_bar(one['comfort'])} {one['name']}: {one['state']}" for one in needs]
        return "\n".join(lines)

    def _water(self, asked: Asked) -> None:
        name = self._service.config.name or "The plant"
        if self._service.water is None:
            self._say(asked, f"Nobody can water {name} from here. Its pot stands somewhere real.", is_for_all=False)
            return
        self._reply(asked, LATER)
        who = self._name_of(asked.account, asked.username)
        try:
            used = f"discord water {asked.account}"
            if self._ledger.spent(used, get_time().date()) >= WATERINGS_A_DAY:
                told = f"{who} has watered {name} enough for today."
            else:
                moment = self._service.give_water(who)
                self._ledger.spend(used, get_time().date(), WATERINGS_A_DAY)
                told = f"💧 *{who} gave {name} some water.*{self._words(moment)}"
        except (WaterError, BusyError) as error:
            told = f"No water now: {error}."
        except (ServiceError, sqlite3.Error):
            told = "Something went wrong, so no water was given."
        self._finish(asked, told)

    def _words(self, moment: Moment) -> str:
        words = moment.reply.text if moment.reply else None
        return f"\n{words}" if words and not self._tells_secret(words) else ""

    def _about(self, name: str) -> str:
        """Tell somebody what the plant thinks and knows of them, secrets too, because nobody else can read it."""
        life, now = self._service.life, self._service.now()
        plant, known = self._service.config.name or "The plant", find(life.state.opinions, name) if life.state else None
        if known is None:
            return f"{plant} does not know you yet. When you talk with it, it will remember you as {name}."
        facts = [f"- {one.text}{' (a secret)' if one.is_secret else ''}" for one in known.known]
        lines = [f"**{plant} knows you as {name}, and {THINKS.get(stance(known, now, life.settings), 'is not sure about you yet')}.**"]
        lines += [f"In its own words: “{known.view}”"] if known.view else []
        lines += ["", "**What you told it about yourself:**", *facts, "With /forget it forgets any of this."] if facts else []
        return "\n".join(lines)

    def _forget(self, asked: Asked) -> None:
        self._reply(asked, LATER, {"flags": ONLY_THEM})
        name = self._name_of(asked.account, asked.username)
        try:
            if asked.what == ALL:
                gone = [self._service.forget_everything(name)]
            else:
                gone = [self._service.forget(name, one.text) for one in self._known(name) if asked.what in {_mark(one), one.text}]
            told = "It is gone." if any(gone) else "It does not know that. Choose something from the list."
        except BusyError:
            told = "It is busy and forgot nothing yet. Try it again in a while."
        except Exception as error:  # noqa: BLE001 - they have to hear that it is not forgotten
            self._service.note_error("forgetting something failed", error)
            told = "Something went wrong. It may not be forgotten; look with /aboutme."
        self._finish(asked, told)

    def _choices(self, asked: Asked) -> list[dict[str, str]]:
        name = self._name_of(asked.account, asked.username)
        known = self._known(name)
        fits = [one for one in reversed(known) if asked.what.casefold() in one.text.casefold()]
        choices = [{"name": one.text[:LONGEST_CHOICE], "value": _mark(one)} for one in fits[: MOST_CHOICES - 1]]
        has_any = self._service.life.has_anything_of(name)
        return [*choices, {"name": "Everything you ever said, with your jokes, photos and scores", "value": ALL}] if has_any else []

    def _known(self, name: str) -> tuple[Known, ...]:
        state = self._service.life.state
        person = find(state.opinions, name) if state else None
        return person.known if person else ()

    # ---------- answers ----------

    def _say(self, asked: Asked, text: str, *, is_for_all: bool = True) -> None:
        self._reply(asked, SAY, _content(text) | ({} if is_for_all else {"flags": ONLY_THEM}))

    def _reply(self, asked: Asked, kind: int, data: dict[str, Any] | None = None) -> None:
        # Once, because Discord waits three seconds
        self._rest.call("POST", f"/interactions/{asked.number}/{asked.key}/callback", {"type": kind, "data": data or {}}, tries=1)

    def _finish(self, asked: Asked, text: str) -> None:
        self._rest.call("PATCH", f"/webhooks/{self._application}/{asked.key}/messages/@original", _content(text))


def _content(text: str) -> dict[str, Any]:
    return {"content": text if len(text) <= LONGEST else f"{text[:LONGEST]}…", "allowed_mentions": {"parse": []}}


def _mark(known: Known) -> str:
    """Return a short mark for a fact, because Discord takes no long ones."""
    return f"{known.learned.isoformat()} {zlib.crc32(known.text.encode()):x}"


def _bar(comfort: float | None) -> str:
    if comfort is None:
        return "░" * BAR
    full = round(max(0.0, min(1.0, comfort)) * BAR)
    return "█" * full + "░" * (BAR - full)
