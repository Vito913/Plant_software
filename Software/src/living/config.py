"""Settings of the living service, from configs/living.json. Secrets never belong in that file."""

import ipaddress
import os
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, StringConstraints, ValidationError, model_validator

from src.inner_life.claude_model import HAIKU
from src.inner_life.listening import is_name
from src.inner_life.opinions import key_of
from src.inner_life.types import Shape

type Port = Annotated[int, Field(ge=0, le=65_535)]  # 0 takes any free port, for tests
type Seconds = Annotated[float, Field(gt=0)]
type Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,40}$")]  # it becomes part of file names
type PlantName = Annotated[str, StringConstraints(pattern=r"^\p{L}[\p{L}'-]*(?: \p{L}[\p{L}'-]*){0,2}$", max_length=30)]
type DiscordId = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]{15,19}$")]  # in quotes: JSON rounds such a long number

SECRETS: Path = Path(".secrets")
SHORTEST_TOKEN = 16


class ConfigError(Exception):
    """The service cannot start like this; the text says what to change."""


def is_this_computer(host: str) -> bool:
    """Tell whether a host can only be this computer. A name can point anywhere, so of the names only localhost counts."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


class Mqtt(Shape):
    """Where the broker is."""

    host: str = "127.0.0.1"
    port: Port = 1883


class Http(Shape):
    """Where the page is served, and how long a message may be."""

    host: str = "127.0.0.1"
    port: Port = 8080
    message_limit: Annotated[int, Field(ge=1, le=10_000)] = 1000

    @property
    def is_local(self) -> bool:
        """Whether only this computer can reach the page."""
        return is_this_computer(self.host)


class PaidService(Shape):
    """A service that costs money. Every request counts, also a second try."""

    on: bool = False
    calls_per_day: Annotated[int, Field(ge=0)] = 0


class PaidModel(PaidService):
    """The language model.

    Attributes:
        own_calls_per_day: How many of the calls it may use in its own time, so that enough stay for people
    """

    model: str = HAIKU
    own_calls_per_day: Annotated[int, Field(ge=0)] = 0


class Paid(Shape):
    """Both are off until the owner turns them on."""

    jev: PaidService = PaidService()
    claude: PaidModel = PaidModel()


class Device(Shape):
    """Something at home that the plant may use by itself, such as a lamp behind a smart plug.

    Attributes:
        name: What the plant calls it
        what: What it does, told to the plant
        states: For each state the address that brings it about
        waters: The states that give the plant water, so that it knows its own watering from that of people
    """

    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z ]{0,30}$")]
    what: str
    states: Annotated[dict[str, Annotated[str, StringConstraints(pattern=r"^https?://")]], Field(min_length=1)]
    waters: tuple[str, ...] = ()
    method: Literal["GET", "POST"] = "POST"
    minutes_between: Annotated[float, Field(ge=1)] = 30.0
    uses_per_day: Annotated[int, Field(ge=1, le=100)] = 6

    @model_validator(mode="after")
    def _waters_are_states(self) -> Self:
        if not self.states.keys() >= set(self.waters):
            msg = "`waters` can only name states of the device"
            raise ValueError(msg)
        return self


class Neighbour(Shape):
    """Another plant with a living service of its own.

    Attributes:
        name: What that plant is called; it has to use the same name for itself
        url: The address of its page
    """

    name: PlantName
    url: Annotated[str, StringConstraints(pattern=r"^https?://[^/?#@]+/?$")]


class DiscordBot(Shape):
    """A bot on Discord through which the owner, and others only if `everyone` is on, can talk with the plant.

    Attributes:
        owner_id: The number of the owner's account
        owner_name: What the plant calls the owner
        channel_id: A channel in which it listens too, besides direct messages
        only_channel: It listens and writes there and nowhere else
        everyone: Whoever can write in that channel can talk with it, each remembered under the username of their account;
            it also hears what they say to each other
        messages_per_person: How many messages of each of the others it hears a day, so that some calls stay for the owner,
            and as many again that are not surely for it
    """

    on: bool = False
    owner_id: DiscordId | None = None
    owner_name: PlantName | None = None
    channel_id: DiscordId | None = None
    only_channel: bool = False
    everyone: bool = False
    messages_per_person: Annotated[int, Field(ge=1)] = 40

    @model_validator(mode="after")
    def _knows_the_owner(self) -> Self:
        if self.on and not (self.owner_id and self.owner_name):
            msg = "discord needs `owner_id` and `owner_name` before it can be on"
            raise ValueError(msg)
        if self.owner_name and not is_name(self.owner_name):
            msg = "discord: `owner_name` has to be a name"
            raise ValueError(msg)
        if (self.only_channel and not self.channel_id) or (self.everyone and not self.only_channel):
            msg = "discord: `everyone` needs `only_channel`, and that needs a `channel_id`"
            raise ValueError(msg)
        return self


class LivingConfig(Shape):
    """Everything that can be set.

    Attributes:
        life_id: Name of the life; its files carry it
        name: What people and other plants call it
        folder: Holds the life, the counters, the text model and, unless told otherwise, the copies
        backup_folder: A folder on another device that gets the daily copies too; it has to exist
        plant_id: Number of the plant; readings that name another plant are refused
        tick_seconds: Time between two looks at the body
        things: Devices that the plant may use by itself
        neighbours: Other plants that it may talk with
        neighbour_messages_per_day: How many messages it may send them, and how many each of them may send it
        discord: Lets the owner talk with it on Discord
        trials_folder: Where the trials are that the page shows, see `src.trials`
        text_model: Compare memories with the local text model, which is downloaded once (80 MB, free)
    """

    model_config = ConfigDict(hide_input_in_errors=True)  # an address can hold a password, and errors go to the log

    life_id: Name = "plant"
    name: PlantName | None = None
    folder: Path = Path("~/plant-life")
    backup_folder: Path | None = None
    backups_kept: Annotated[int, Field(ge=1)] = 7
    plant_id: int = 1
    plant_config: Path = Path("configs/plant.json")
    tick_seconds: Seconds = 10.0
    mqtt: Mqtt = Mqtt()
    http: Http = Http()
    paid: Paid = Paid()
    things: tuple[Device, ...] = ()
    neighbours: tuple[Neighbour, ...] = ()
    neighbour_messages_per_day: Annotated[int, Field(ge=0, le=200)] = 10
    discord: DiscordBot = DiscordBot()
    trials_folder: Path = Path("~/plant-trials")
    text_model: bool = True

    @model_validator(mode="after")
    def _names_differ(self) -> Self:
        names = [key_of(one.name) for one in self.neighbours]
        if names and (not self.name or len({*names, key_of(self.name), key_of(None)}) < len(names) + 2):
            msg = "with neighbours, the plant needs a `name`, and all names have to differ"
            raise ValueError(msg)
        for name in (self.name, *(one.name for one in self.neighbours)) if self.neighbours else ():
            if not is_name(name or ""):
                msg = f"with neighbours, a plant cannot be called {name!r}: the other plant would not take that for a name"
                raise ValueError(msg)
        if self.discord.on and key_of(self.discord.owner_name) in {*names, key_of(self.name)}:
            msg = "discord: `owner_name` is the name of a plant"
            raise ValueError(msg)
        return self

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read the settings.

        Raises:
            ConfigError: The file is missing, or something in it is unknown or impossible
        """
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as error:
            msg = f"{path}: {error}"
            raise ConfigError(msg) from error

    @property
    def home(self) -> Path:
        """The folder of this life."""
        return self.folder.expanduser().absolute()

    @property
    def life_file(self) -> Path:
        """The life itself."""
        return self.home / f"{self.life_id}.db"

    @property
    def backups(self) -> Path:
        """The folder of the copies beside the life."""
        return self.home / "backups"

    @property
    def other_backups(self) -> Path | None:
        """The folder of the same copies on another device. It has to exist already."""
        return self.backup_folder.expanduser().absolute() if self.backup_folder else None


def load_secret(name: str) -> str | None:
    """Return a secret from the environment (LIVING_TOKEN), else from its file (.secrets/living_token), else None."""
    value = os.environ.get(name, "").strip()
    path = SECRETS / name.lower()
    if not value and path.is_file():
        value = path.read_text(encoding="utf-8").strip()
    return value or None


def load_token(http: Http) -> str | None:
    """Return the token that protects the page. Without one, only this computer may reach it.

    Raises:
        ConfigError: The page would be open to others, or the token is easy to guess
    """
    token = load_secret("LIVING_TOKEN")
    if token is None and not http.is_local:
        msg = f"serving on {http.host} lets others in: set LIVING_TOKEN or .secrets/living_token, or serve on 127.0.0.1"
        raise ConfigError(msg)
    if token is not None and (len(token) < SHORTEST_TOKEN or not token.isascii()):
        msg = f"LIVING_TOKEN needs at least {SHORTEST_TOKEN} plain characters"
        raise ConfigError(msg)
    return token
