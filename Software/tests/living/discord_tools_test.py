"""What people can do with the plant in its channel besides talking: commands, photos, and a line that shows how it feels."""
# ruff: noqa: F811 - a fixture is used by its name

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.inner_life.opinions import find
from src.inner_life.types import Joke
from src.living import discord, discord_wire
from src.living.discord_commands import COMMANDS
from src.living.discord_wire import DiscordError, fetch_photo
from src.living.world import WaterError
from tests.inner_life.fakes import FakeModel
from tests.living.discord_test import (  # noqa: F401
    ANNA,
    BEN,
    BOT,
    DIRECT,
    GUILD,
    OWNER,
    ROOM,
    TOGETHER,
    FakeGateway,
    FakeRest,
    _quick,
    gateway,
    heard,
    is_up,
    knows,
    living,
    says,
)
from tests.living.parts import wait_for
from tests.living.seeing_test import FakeEyes

KEY = "PRIVATE-KEY"
PHOTO = {"content_type": "image/png", "size": 900, "url": "https://cdn.discordapp.com/attachments/1/2/cat.png?ex=1"}
PNG = b"\x89PNG\r\n\x1a\n and more"
ONLY_THEM = 64


class ToolRest(FakeRest):
    """Also takes answers to commands."""

    def __init__(self) -> None:
        super().__init__()
        self.answers: list[dict[str, Any]] = []
        self.commands: list[tuple[str, Any]] = []

    def call(self, method: str, path: str, body: dict[str, Any] | None = None, *, tries: int = 3) -> Any:
        if path.startswith(("/interactions/", "/webhooks/")):
            assert KEY in path
            self.answers.append(body)
            return None
        if path == f"/channels/{ROOM}":
            return {"id": ROOM, "guild_id": GUILD}
        if path.startswith("/applications/"):
            self.commands.append((path, body))
            return []
        return super().call(method, path, body, tries=tries)


def asks(gateway: FakeGateway, command: str, what: str | None = None, *, who: str = ANNA, kind: int = 2, channel: str = ROOM) -> None:
    options = [] if what is None else [{"name": "what", "type": 3, "value": what}]
    user = {"id": who, "username": "anna" if who == ANNA else "ben"}
    gateway.tell(
        "INTERACTION_CREATE", id="7", token=KEY, type=kind, channel_id=channel, guild_id=GUILD, member={"user": user},
        data={"name": command, "options": options},
    )


def test_the_commands_are_told_to_the_server_of_the_channel(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=ToolRest(), **TOGETHER) as (_, bot, rest):
        assert wait_for(lambda: rest.commands != [])
        assert rest.commands == [(f"/applications/{BOT}/guilds/{GUILD}/commands", COMMANDS)]
        assert is_up(bot)
    with living(tmp_path, gateway, rest=ToolRest()) as (_, bot, rest):  # only for the owner, in direct messages
        assert wait_for(is_up(bot))
        asks(gateway, "mood", who=OWNER)
        assert not wait_for(lambda: rest.commands or rest.answers, 0.5)


def test_mood_tells_the_feeling_and_nobody_s_words(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=ToolRest(), **TOGETHER) as (_, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, "PRIVATE words, Ian", 11)
        assert wait_for(lambda: rest.sent != [])
        asks(gateway, "mood")
        assert wait_for(lambda: rest.answers != [])
        [answer] = rest.answers
        assert answer["type"] == 4
        assert "Ian feels" in answer["data"]["content"]
        assert "water: " in answer["data"]["content"]
        assert "PRIVATE" not in str(answer)
        assert "flags" not in answer["data"]


def test_commands_work_only_in_the_channel_and_for_whom_it_hears(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=ToolRest(), **(TOGETHER | {"everyone": False})) as (service, bot, rest):
        assert wait_for(is_up(bot))
        asks(gateway, "mood", who=OWNER, channel=DIRECT)
        asks(gateway, "aboutme", who=BEN)
        assert wait_for(lambda: len(rest.answers) == 2)
        assert all("only in the channel" in one["data"]["content"] and one["data"]["flags"] == ONLY_THEM for one in rest.answers)
        assert service.life.state is None or find(service.life.state.opinions, "ben") is None


def test_everybody_sees_only_what_it_knows_of_them_and_can_let_it_be_forgotten(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=ToolRest(), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        assert bot._name_of(ANNA, "anna") == "anna"
        knows(service, "anna", "they have a cat", is_secret=True)
        knows(service, "Vito", "PRIVATE")
        asks(gateway, "aboutme")
        assert wait_for(lambda: len(rest.answers) == 1)
        told = rest.answers[0]["data"]
        assert "Ian knows you as anna" in told["content"]
        assert "they have a cat (a secret)" in told["content"]
        assert told["flags"] == ONLY_THEM

        asks(gateway, "forget", "cat", kind=4)
        assert wait_for(lambda: len(rest.answers) == 2)
        assert rest.answers[1]["type"] == 8
        fact, everything = rest.answers[1]["data"]["choices"]
        assert fact["name"] == "they have a cat"
        asks(gateway, "forget", "PRIVATE")
        assert wait_for(lambda: len(rest.answers) == 4)
        assert "does not know that" in rest.answers[3]["content"]
        asks(gateway, "forget", fact["value"])
        assert wait_for(lambda: len(rest.answers) == 6)
        assert rest.answers[4] == {"type": 5, "data": {"flags": ONLY_THEM}}
        assert rest.answers[5]["content"] == "It is gone."
        assert find(service.life.state.opinions, "anna").known == ()
        assert find(service.life.state.opinions, "Vito").known != ()
        assert everything["value"] == "everything"
        assert "PRIVATE" not in str(rest.answers)


def test_everything_of_somebody_goes_also_without_a_known_fact(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=ToolRest(), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        assert bot._name_of(ANNA, "anna") == "anna"
        knows(service, "Vito", "PRIVATE")
        asks(gateway, "forget", "", kind=4)
        assert wait_for(lambda: len(rest.answers) == 1)
        assert rest.answers[0]["data"]["choices"] == []
        now = service.now()
        jokes = tuple(Joke(who=who, theirs="sushi", about=("sushi",), time=now, last=now, laughs=1) for who in ("anna", "Vito"))
        service.life.state = service.life.state.model_copy(update={"jokes": jokes})
        asks(gateway, "forget", "", kind=4)
        assert wait_for(lambda: len(rest.answers) == 2)
        [everything] = rest.answers[1]["data"]["choices"]
        assert everything["value"] == "everything"
        assert len(everything["name"]) <= 100
        asks(gateway, "forget", everything["value"])
        assert wait_for(lambda: len(rest.answers) == 4)
        assert rest.answers[3]["content"] == "It is gone."
        assert [one.who for one in service.life.state.jokes] == ["Vito"]
        assert find(service.life.state.opinions, "Vito").known != ()


def test_each_person_can_water_it_twice_a_day(tmp_path: Path, gateway: FakeGateway) -> None:
    given: list[bool] = []

    def give() -> None:
        if len(given) == 1:
            given.append(False)
            msg = "the soil is wet enough"
            raise WaterError(msg)
        given.append(True)

    with living(tmp_path, gateway, rest=ToolRest(), model=FakeModel("That is nice."), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        asks(gateway, "water")
        assert wait_for(lambda: len(rest.answers) == 1)
        assert "Nobody can water" in rest.answers[0]["data"]["content"]
        service.water = SimpleNamespace(give=give)
        for number in range(4):
            asks(gateway, "water")
            assert wait_for(lambda number=number: len(rest.answers) == 3 + 2 * number)
        texts = [one["content"] for one in rest.answers[2::2]]
        assert texts[0].startswith("💧 *anna gave Ian some water.*")
        assert texts[1] == "No water now: the soil is wet enough."  # that one does not count
        assert texts[3] == "anna has watered Ian enough for today."
        assert given == [True, False, True]


def test_it_looks_at_a_photo_and_hears_the_words_with_it(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[str] = []
    monkeypatch.setattr(discord, "fetch_photo", lambda url, _: fetched.append(url) or PNG)
    with living(tmp_path, gateway, rest=ToolRest(), **TOGETHER) as (service, bot, rest):
        service.outside = replace(service.outside, eyes=FakeEyes())
        assert wait_for(is_up(bot))
        says(gateway, "Look Ian, my cat", 11, attachments=[PHOTO])
        assert wait_for(lambda: len(rest.sent) == 1)
        event = service.store.moments()[-1].situation.event
        assert (event.message, event.who, bool(event.seen)) == ("Look Ian, my cat", "anna_92", True)
        assert fetched == [PHOTO["url"]]
        says(gateway, "", 12, attachments=[{"content_type": "video/mp4", "size": 5, "url": "https://cdn.discordapp.com/x"}])
        assert wait_for(lambda: len(rest.sent) == 2)
        assert "only photos" in rest.texts[1]


def test_words_are_heard_also_when_the_photo_cannot_be_seen(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> bytes:
        msg = "gone"
        raise DiscordError(msg)

    monkeypatch.setattr(discord, "fetch_photo", fail)
    with living(tmp_path, gateway, rest=ToolRest(), **TOGETHER) as (service, bot, rest):
        service.outside = replace(service.outside, eyes=FakeEyes())
        assert wait_for(is_up(bot))
        says(gateway, "Look, Ian", 11, attachments=[PHOTO])
        assert wait_for(lambda: len(rest.sent) == 1)
        assert heard(service) == ["Look, Ian"]
        says(gateway, "", 12, attachments=[PHOTO])
        assert wait_for(lambda: len(rest.sent) == 2)
        assert "could not look" in rest.texts[1]


@pytest.mark.parametrize(
    "url",
    ["http://cdn.discordapp.com/a", "https://cdn.discordapp.com.evil.example/a", "https://x@cdn.discordapp.com/a", "https://127.0.0.1/a", "file:///etc/passwd"],
)
def test_photos_come_only_from_discord(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discord_wire.requests, "Session", lambda: pytest.fail("it asked"))
    with pytest.raises(DiscordError, match="not at Discord"):
        fetch_photo(url, 100)


def test_the_line_under_its_name_shows_how_it_feels(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discord, "SHOW_EVERY", 0.1)
    with living(tmp_path, gateway, rest=ToolRest(), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, "Hello Ian", 11)
        assert wait_for(lambda: rest.sent != [])
        assert wait_for(lambda: gateway.codes(3) != [])
        shown = gateway.codes(3)[-1]
        assert shown["status"] == "online"
        assert shown["activities"][0]["state"].startswith("🌱 feels ")
        monkeypatch.setattr(service.life, "feels_like_talking", lambda _: {"quiet_until": service.now()})
        assert wait_for(lambda: gateway.codes(3)[-1]["status"] == "idle")
        count = len(gateway.codes(3))
        assert not wait_for(lambda: len(gateway.codes(3)) > count, 0.4)  # only when it changed
