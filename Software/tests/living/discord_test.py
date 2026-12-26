"""The owner talks with the plant on Discord, against a Gateway and a REST service that run inside the test."""

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
import json
import logging
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote

import pytest
import requests
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import ServerConnection, serve

from src.inner_life.opinions import find
from src.inner_life.ports import ServiceError
from src.inner_life.talking import NOD_REASON
from src.inner_life.types import Exchange, Heard, Known, LifeState, Opinion, Reply
from src.living import discord, discord_wire
from src.living.__main__ import _options  # noqa: PLC2701
from src.living.config import LivingConfig
from src.living.discord import MESSAGE_CONTENT, WORTH_SENDING, Discord, Letter, number_at, split
from src.living.discord_wire import DiscordError, Rest, is_of_discord
from src.living.ledger import Ledger
from src.living.service import BusyError, Service
from src.living.unasked import said_unasked
from src.utils import get_time
from tests.inner_life.fakes import NOON, FakeMind, FakeModel
from tests.living.parts import SlowModel, make_service, message, wait_for

TOKEN = "SECRET-token.of_the-bot"  # noqa: S105
OWNER, STRANGER, BOT, DIRECT, ROOM, GUILD = (str(10**17 + number) for number in range(6))
ON = {"on": True, "owner_id": OWNER, "owner_name": "Vito"}


class FakeGateway:
    """Greets each connection, keeps what it sends in `got`, and lets the test do the rest."""

    def __init__(self, *, beat: int = 60_000) -> None:
        self.beat, self.answers_beats, self.ready = beat, True, True
        self.got: list[dict[str, Any]] = []
        self.connections: list[ServerConnection] = []
        self.closes: list[int | None] = []
        self.sequence = 0
        self.url = ""

    def serve(self, connection: ServerConnection) -> None:
        self.connections.append(connection)
        self.say(op=10, d={"heartbeat_interval": self.beat})
        try:
            for raw in connection:
                event = json.loads(raw)
                self.got.append(event)
                if event["op"] == 1 and self.answers_beats:
                    connection.send(json.dumps({"op": 11}))
                elif event["op"] == 2 and self.ready:
                    self.tell("READY", session_id="one", resume_gateway_url=self.url, user={"id": BOT})
                elif event["op"] == 6 and self.ready:
                    self.tell("RESUMED")
        except ConnectionClosed:
            pass
        self.closes.append(connection.close_code)

    def say(self, **event: object) -> None:
        self.connections[-1].send(json.dumps(event))

    def tell(self, name: str, **data: object) -> None:
        self.sequence += 1
        self.say(op=0, s=self.sequence, t=name, d=data)

    def hears(self, text: str, number: int, **changes: object) -> None:
        self.tell("MESSAGE_CREATE", **written(text, number, **changes))

    def codes(self, code: int) -> list[dict[str, Any]]:
        return [event["d"] for event in self.got if event["op"] == code]


class FakeRest(Rest):
    """Answers as Discord does; `fails` are the errors of the next requests that send a message."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.typed = 0
        self.signs: list[str] = []
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.fails: list[DiscordError] = []
        self.is_unreadable = False  # reading what was written fails for now

    def call(self, method: str, path: str, body: dict[str, Any] | None = None, *, tries: int = 3) -> Any:
        if path == "/users/@me/channels":
            assert body == {"recipient_id": OWNER}
            return {"id": DIRECT}
        channel = path.split("/")[2]
        if method == "GET" and self.is_unreadable:
            msg = "Discord cannot be reached"
            raise DiscordError(msg)
        if method == "GET":
            return self.history.get(channel, [])
        if method == "PUT":
            self.signs.append(unquote(path).removeprefix(f"/channels/{channel}/messages/").removesuffix("/@me"))
            return None
        if path.endswith("/typing"):
            self.typed += 1
            return None
        if self.fails:
            raise self.fails.pop(0)
        self.sent.append((channel, body))
        return {}

    @property
    def texts(self) -> list[str]:
        return [body["content"] for _, body in self.sent]


def written(text: str, number: int, *, who: str = OWNER, channel: str = DIRECT, **changes: object) -> dict[str, Any]:
    """A message as Discord tells it."""
    return {"id": str(number), "channel_id": channel, "author": {"id": who}, "content": text, "type": 0, "attachments": [], **changes}


@pytest.fixture(autouse=True)
def _quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discord, "QUIET_FOR", 0.15)
    monkeypatch.setattr(discord_wire, "FIRST_WAIT", 0.01)
    monkeypatch.setattr(discord_wire, "LONGEST_WAIT", 0.05)
    monkeypatch.setattr(discord_wire, "is_of_discord", lambda _: True)


@pytest.fixture
def gateway() -> Iterator[FakeGateway]:
    one = FakeGateway()
    quiet = logging.getLogger("tests.fake_discord")
    quiet.disabled = True  # else its own log would hold what the bot sends
    with serve(one.serve, "127.0.0.1", 0, logger=quiet) as server:
        one.url = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield one
        server.shutdown()


@contextmanager
def living(
    folder: Path, gateway: FakeGateway, *, model: object = None, rest: FakeRest | None = None, **settings: object,
) -> Iterator[tuple[Service, Discord, FakeRest]]:
    """A plant whose bot is connected. Its life thread does not run."""
    service = make_service(folder, model=model or FakeModel("Hello Vito."), name="Ian", discord={**ON, **settings})
    service.recorder.on_message(message())
    rest = rest or FakeRest()
    bot = Discord(service, service._ledger, TOKEN, rest=rest, url=gateway.url)
    bot._chance = lambda: 1.0  # nothing that is left to chance, unless a test asks for it
    bot.start()
    try:
        yield service, bot, rest
    finally:
        bot.stop()
        service.stop()


def heard(service: Service) -> list[str | None]:
    return [one.situation.event.message for one in service.store.moments() if one.situation.event.message]


def is_up(bot: Discord) -> Callable[[], bool]:
    return lambda: bot._gateway.state == "connected" and not bot._has_missed.is_set()


# ---------- the Gateway ----------


def test_it_logs_in_and_keeps_its_heart_beating(tmp_path: Path, gateway: FakeGateway) -> None:
    gateway.beat = 40
    with living(tmp_path, gateway) as (service, bot, _):
        assert wait_for(lambda: len(gateway.codes(1)) > 3)
        [login] = gateway.codes(2)
        assert (login["token"], login["intents"]) == (TOKEN, 1 << 12)
        assert gateway.codes(1)[-1] == 1  # the number of READY
        assert wait_for(lambda: bot.problem is None)
        assert service.health()["discord"]["state"] == "connected"
        assert len(gateway.connections) == 1


def test_a_channel_needs_the_content_intent(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, channel_id=ROOM):
        assert wait_for(lambda: gateway.codes(2) != [])
        assert gateway.codes(2)[0]["intents"] == 1 << 12 | 1 << 9 | MESSAGE_CONTENT


def test_a_missed_heartbeat_makes_it_resume(tmp_path: Path, gateway: FakeGateway) -> None:
    gateway.beat, gateway.answers_beats = 60, False
    with living(tmp_path, gateway):
        assert wait_for(lambda: gateway.codes(6) != [])
        assert gateway.codes(6)[0] == {"token": TOKEN, "session_id": "one", "seq": 1}
        assert wait_for(lambda: 4000 in gateway.closes)


def test_it_resumes_when_asked_and_starts_afresh_when_the_session_is_gone(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (_, bot, _):
        assert wait_for(is_up(bot))
        gateway.say(op=7)
        assert wait_for(lambda: len(gateway.codes(6)) == 1)
        assert wait_for(is_up(bot))
        gateway.ready = False
        gateway.say(op=9, d=True)
        assert wait_for(lambda: len(gateway.codes(6)) == 2)
        assert len(gateway.codes(2)) == 1
        gateway.ready = True
        gateway.say(op=9, d=False)
        assert wait_for(lambda: len(gateway.codes(2)) == 2)


@pytest.mark.parametrize(("code", "word"), [(4004, "token"), (4014, "MESSAGE CONTENT")])
def test_it_does_not_try_again_when_refused(tmp_path: Path, gateway: FakeGateway, code: int, word: str) -> None:
    gateway.ready = False
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(lambda: gateway.codes(2) != [])
        gateway.connections[-1].close(code)
        assert wait_for(lambda: bot._gateway.is_refused)
        assert not wait_for(lambda: len(gateway.connections) > 1, 0.3)
        [problem] = [one for one in service.health()["problems"] if one.startswith("discord")]
        assert word in problem
        bot.say_unasked("Anybody?", None)
        assert wait_for(lambda: bot.health()["given_up"] == 1)
        assert rest.sent == []
        assert service.talk("Hi", "Anna").reply.text  # the plant itself goes on


def test_other_closes_are_tried_again(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (_, bot, _):
        assert wait_for(is_up(bot))
        gateway.connections[-1].close(4009)
        assert wait_for(lambda: len(gateway.codes(2)) == 2)  # the session timed out, so it is a new login
        assert wait_for(is_up(bot))
        gateway.connections[-1].close(4000)
        assert wait_for(lambda: len(gateway.codes(6)) == 1)


def test_nonsense_from_the_gateway_does_not_end_it(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (_, bot, rest):
        assert wait_for(is_up(bot))
        gateway.connections[-1].send("no json")
        assert wait_for(lambda: len(gateway.connections) == 2)
        assert wait_for(is_up(bot))
        gateway.hears("Hi", 11)
        assert wait_for(lambda: rest.texts == ["Hello Vito."])


def test_without_network_the_plant_lives_on_and_it_stops_at_once(tmp_path: Path) -> None:
    away = SimpleNamespace(url="ws://127.0.0.1:9")
    with living(tmp_path, away) as (service, bot, _):
        assert wait_for(lambda: "cannot be reached" in str(bot.problem))
        assert service.look()
        assert service.talk("Hi", "Anna").reply.text
        assert bot._threads[0].is_alive()
        began = time.monotonic()
        bot.stop()
        assert time.monotonic() - began < 2
        assert not any(thread.is_alive() for thread in bot._threads)


def test_a_connected_bot_stops_quickly(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (_, bot, _):
        assert wait_for(is_up(bot))
        began = time.monotonic()
        bot.stop()
        assert time.monotonic() - began < 2
        assert not any(thread.is_alive() for thread in bot._threads)
        assert wait_for(lambda: gateway.closes == [1000])


def test_the_token_only_goes_to_discord(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    for good in ("wss://gateway-us-east1-b.discord.gg", "wss://gateway.discord.gg/", "wss://discord.gg:443"):
        assert is_of_discord(good)
    for bad in (
        "ws://gateway.discord.gg", "wss://discord.gg.evil.com", "wss://evildiscord.gg", "wss://discord.gg@evil.com", "wss://x.discord.gg:99999",
        "https://discord.gg", "", None,
    ):
        assert not is_of_discord(bad)


# ---------- who is heard ----------


def test_the_owner_is_answered(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("Hi @everyone", 11)
        assert wait_for(lambda: rest.sent != [])
        [(channel, body)] = rest.sent
        assert (channel, body["content"], body["allowed_mentions"]) == (DIRECT, "Hello Vito.", {"parse": []})
        assert service.store.moments()[-1].situation.event.who == "Vito"
        assert rest.typed == 1


def test_nobody_else_is_heard_or_written_down(
    tmp_path: Path, gateway: FakeGateway, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str],
) -> None:
    caplog.set_level(logging.DEBUG)
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("PRIVATE", 1, who=STRANGER)
        gateway.hears("PRIVATE", 2, who=BOT)
        gateway.hears("PRIVATE", 3, author={"id": OWNER, "bot": True})
        gateway.hears("PRIVATE", 4, webhook_id="5")
        gateway.hears("PRIVATE", 5, type=6)
        gateway.hears("PRIVATE", 6, channel=ROOM, guild_id=GUILD)
        gateway.hears("PRIVATE", 7, channel=ROOM)
        gateway.hears("PRIVATE", 8, channel_type=3)
        gateway.tell("MESSAGE_UPDATE", **written("PRIVATE", 9))
        gateway.hears("   ", 10)
        gateway.hears("Hi", 11)
        assert wait_for(lambda: rest.sent != [])
        assert heard(service) == ["Hi"]
        assert len(rest.sent) == 1
        assert "PRIVATE" not in caplog.text + "".join(capsys.readouterr())


def test_in_the_chosen_channel_it_answers_there(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, channel_id=ROOM) as (service, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("PRIVATE", 10, channel=ROOM, guild_id=GUILD, who=STRANGER)
        gateway.hears(f"<@{BOT}> Hi", 11, channel=ROOM, guild_id=GUILD)
        assert wait_for(lambda: rest.sent != [])
        assert rest.sent[0][0] == ROOM
        assert heard(service) == ["Hi"]


def test_quick_messages_are_answered_once_and_twice_told_ones_too(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("Hi", 11)
        gateway.hears("How are you?", 12)
        gateway.hears("Hi", 11)
        assert wait_for(lambda: rest.sent != [])
        gateway.hears("How are you?", 12)
        gateway.hears("Bye", 13)
        assert wait_for(lambda: len(rest.sent) == 2)
        assert heard(service) == ["Hi\nHow are you?", "Bye"]


def test_photos_and_long_messages_get_a_notice(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("", 11, attachments=[{"id": "1"}])
        assert wait_for(lambda: len(rest.sent) == 1)
        assert "no photos or files here" in rest.texts[0]
        gateway.hears("x" * 1001, 12)
        assert wait_for(lambda: len(rest.sent) == 2)
        assert "1000 characters" in rest.texts[1]
        gateway.hears("", 13, attachments=[{"id": "1"}])  # told already
        gateway.hears("Hi", 14)
        assert wait_for(lambda: len(rest.sent) == 3)
        assert heard(service) == ["Hi"]


# ---------- messages from while it was away ----------


def test_it_hears_what_was_said_while_it_was_off(tmp_path: Path, gateway: FakeGateway) -> None:
    now = get_time().timestamp()
    old, one, two, four = (number_at(now - hours * 3600) for hours in (30, 3, 2, 1))
    rest = FakeRest()
    rest.history[DIRECT] = [written("from before", number_at(now - 40 * 3600))]
    with living(tmp_path, gateway, rest=rest) as (service, bot, _):
        assert wait_for(is_up(bot))
        assert wait_for(lambda: bot._last_heard(DIRECT) is not None)
        assert heard(service) == []  # its first time: nothing there was meant for it
    rest.history[DIRECT] = [
        written("two", two), written("I am the plant", one + 1, who=BOT), written("one", one), written("old", old),
        written("from before", number_at(now - 40 * 3600)),
    ]
    with living(tmp_path, gateway, rest=rest) as (service, bot, _):
        assert wait_for(lambda: rest.sent != [])
        assert heard(service) == ["one\ntwo"]
        gateway.hears("two", two)
        gateway.hears("four", four)
        assert wait_for(lambda: len(rest.sent) == 2)
        assert heard(service) == ["one\ntwo", "four"]
    with living(tmp_path, gateway, rest=rest) as (service, bot, _):
        assert wait_for(is_up(bot))
        assert not wait_for(lambda: len(rest.sent) > 2, 0.3)


def test_new_words_wait_for_the_missed_ones(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discord, "CATCH_UP_AGAIN", 0.2)
    now, rest = get_time().timestamp(), FakeRest()
    missed, live, between = (number_at(now - ago) for ago in (60, 40, 20))
    ledger = Ledger(tmp_path / "counts.db")
    ledger.keep_heard(f"discord {DIRECT}", 5)
    ledger.close()
    rest.is_unreadable = True
    rest.history[DIRECT] = [written("between", between), written("live", live), written("missed", missed)]
    with living(tmp_path, gateway, rest=rest) as (service, bot, _):
        assert wait_for(lambda: bot.problem == "Discord cannot be reached")
        gateway.hears("live", live)
        assert not wait_for(lambda: heard(service) != [], 0.8)
        assert bot._last_heard(DIRECT) == 5  # so that a stop now loses nothing either
        rest.is_unreadable = False
        assert wait_for(lambda: len(rest.sent) == 2)
        assert heard(service) == ["missed", "live\nbetween"]
        assert bot._last_heard(DIRECT) == between
        assert bot.problem is None


def test_the_first_words_ever_are_heard(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discord, "CATCH_UP_AGAIN", 0.2)
    rest = FakeRest()
    rest.is_unreadable = True
    rest.history[DIRECT] = [written("How are you?", 12), written("Hi", 11), written("from before", 10)]
    with living(tmp_path, gateway, rest=rest) as (service, bot, _):
        assert wait_for(lambda: bot.problem == "Discord cannot be reached")
        gateway.hears("Hi", 11)
        assert wait_for(lambda: len(bot._held) == 1)
        rest.is_unreadable = False
        assert wait_for(lambda: rest.sent != [])
        assert heard(service) == ["Hi\nHow are you?"]


def test_an_empty_channel_counts_as_known(tmp_path: Path, gateway: FakeGateway) -> None:
    rest = FakeRest()
    with living(tmp_path, gateway, rest=rest) as (_, bot, _):
        assert wait_for(lambda: bot._last_heard(DIRECT) == 0)
    rest.history[DIRECT] = [written("Hi", number_at(get_time().timestamp() - 60))]
    with living(tmp_path, gateway, rest=rest) as (service, _, _):
        assert wait_for(lambda: heard(service) == ["Hi"])


def test_what_was_not_heard_at_a_stop_is_heard_later(tmp_path: Path, gateway: FakeGateway) -> None:
    number = number_at(get_time().timestamp())
    with living(tmp_path, gateway) as (service, bot, _):
        assert wait_for(is_up(bot))
        service.stopping.set()
        gateway.hears("Hi", number)
        assert wait_for(lambda: bot._newest.get(DIRECT) == number)
    ledger = Ledger(tmp_path / "counts.db")
    assert ledger.last_heard(f"discord {DIRECT}") == 0
    ledger.close()


def test_only_the_last_words_of_a_long_absence_are_heard(tmp_path: Path, gateway: FakeGateway) -> None:
    rest, now = FakeRest(), get_time().timestamp()
    ledger = Ledger(tmp_path / "counts.db")
    ledger.keep_heard(f"discord {DIRECT}", 5)
    ledger.keep_heard(f"discord {DIRECT}", 4)
    assert ledger.last_heard(f"discord {DIRECT}") == 5
    ledger.close()
    rest.history[DIRECT] = [written(letter * 600, number_at(now - ago)) for letter, ago in (("b", 60), ("a", 120))]
    with living(tmp_path, gateway, rest=rest) as (service, _, _):
        assert wait_for(lambda: len(rest.sent) == 2)
        assert "only the last" in rest.texts[0]
        assert heard(service) == ["b" * 600]


# ---------- answers ----------


class Mute(FakeModel):
    """Has no words, for this reason."""

    def __init__(self, reason: str) -> None:
        super().__init__()
        self.reason = reason

    def write(self, *_: object, **__: object) -> object:
        raise ServiceError(self.reason)


def test_no_voice_is_told_once_an_hour(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, model=Mute("claude reached its limit of 5 calls for today")) as (service, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("Hi", 11)
        assert wait_for(lambda: rest.sent != [])
        assert rest.texts == ["*Ian heard you, but has used all its calls to the language model for today.*"]
        gateway.hears("Hello?", 12)
        assert wait_for(lambda: len(heard(service)) == 2)
        assert not wait_for(lambda: len(rest.sent) > 1, 0.2)


def test_choosing_silence_is_silence(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        asked: list[str] = []
        reply = SimpleNamespace(text=None, reason="it is hurt and chose not to answer")
        monkeypatch.setattr(service, "talk", lambda text, _, **_how: asked.append(text) or SimpleNamespace(reply=reply))
        gateway.hears("Bah", 11)
        assert wait_for(lambda: asked == ["Bah"])
        assert not wait_for(lambda: rest.sent != [], 0.2)


@pytest.mark.parametrize(("error", "words"), [(BusyError("busy"), "was busy"), (RuntimeError("odd"), "went wrong")])
def test_a_message_that_was_not_heard_is_told(
    tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch, error: Exception, words: str,
) -> None:
    def fail(*_: object, **_how: object) -> None:
        raise error

    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        monkeypatch.setattr(service, "talk", fail)
        for number in (1, 2):  # each time, because each is lost
            gateway.hears("Hi", 10 + number)
            assert wait_for(lambda number=number: len(rest.sent) == number)
        assert all(words in text for text in rest.texts)


def test_an_answer_waits_until_discord_is_back(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (_, bot, rest):
        assert wait_for(is_up(bot))
        rest.fails = [DiscordError("Discord cannot be reached")]
        gateway.hears("Hi", 11)
        assert wait_for(lambda: bot.problem == "Discord cannot be reached")
        assert wait_for(lambda: rest.texts == ["Hello Vito."])
        assert wait_for(lambda: bot.problem is None)


def test_words_that_waited_too_long_are_not_sent(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (_, bot, rest):
        assert wait_for(is_up(bot))
        bot._outbox.put(Letter(None, deque([("a", "old")]), time.monotonic() - WORTH_SENDING - 1))
        bot._outbox.put(Letter(None, deque([("b", "new")]), time.monotonic()))
        assert wait_for(lambda: rest.sent != [])
        assert rest.texts == ["new"]
        assert bot.health()["given_up"] == 1


def test_a_long_text_is_cut_after_sentences() -> None:
    text = " ".join(f"This is sentence number {number}." for number in range(200))
    parts = split(text)
    assert all(len(part) <= 2000 and part.endswith(".") for part in parts)
    assert " ".join(parts) == text
    assert [len(part) for part in split("x" * 4500)] == [2000, 2000, 500]
    assert split("one two three", 8) == ["one two", "three"]
    assert split("  ") == []


# ---------- what it says by itself ----------


def test_only_what_is_for_the_owner_is_sent(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        for text, to in (("for Anna", "Anna"), ("for Vito", "vito"), ("for anybody", None)):
            service.on_said(text, to)
        assert wait_for(lambda: len(rest.sent) == 2)
        assert [(channel, body["content"]) for channel, body in rest.sent] == [(DIRECT, "for Vito"), (DIRECT, "for anybody")]


def test_words_of_its_own_time_are_handed_on(tmp_path: Path) -> None:
    said: list[tuple[str, str | None]] = []
    service = make_service(tmp_path, lambda: NOON)
    service.recorder.on_message(message())
    service.look()
    say = {"action": "say", "text": "I wonder where you are."}
    service.outside = replace(service.outside, mind=FakeMind(say, {"action": "sleep", "minutes": 2}))
    service.on_said = lambda text, to: said.append((text, to))
    service.take_own_turn()
    assert said == [("I wonder where you are.", None)]
    service.look()
    assert len(said) == 1
    service.stop()


def test_answers_on_the_page_and_words_for_a_nameless_visitor_stay_there(tmp_path: Path) -> None:
    said: list[tuple[str, str | None]] = []
    service = make_service(tmp_path, lambda: NOON, model=FakeModel("Hello."))
    service.recorder.on_message(message())
    service.on_said = lambda text, to: said.append((text, to))
    service.talk("Hi")
    service.look()
    assert said == []
    before = service.life.state
    line = Exchange(time=NOON, speaker="plant", text="Are you still there?")
    service.life.state = before.model_copy(update={"exchanges": (*before.exchanges, line)})
    service._pass_on(before)
    assert said == []
    to_anna = before.model_copy(update={"talks_with": "Anna", "exchanges": (line.model_copy(update={"who": "Anna"}),)})
    service.life.state = to_anna
    service._pass_on(before)
    assert said == [("Are you still there?", "Anna")]
    service.stop()


def test_the_same_words_said_again_are_handed_on_once(tmp_path: Path) -> None:
    service = make_service(tmp_path, lambda: NOON)
    service.recorder.on_message(message())
    service.look()
    line = Exchange(time=NOON, speaker="plant", text="Hello?", who="Vito")
    old = line.model_copy(update={"time": NOON - timedelta(days=1)})
    before = service.life.state.model_copy(update={"talk": (old,), "exchanges": ()})
    after = before.model_copy(update={"exchanges": (line,)})
    assert said_unasked(before, after, NOON, service.life.settings) == [("Hello?", "Vito")]
    assert said_unasked(after, after, NOON, service.life.settings) == []
    by_person = before.model_copy(update={"talk": (line.model_copy(update={"speaker": "person"}),)})
    assert said_unasked(by_person, after.model_copy(update={"talk": by_person.talk}), NOON, service.life.settings) == [("Hello?", "Vito")]
    service.stop()


def test_the_life_never_waits_for_discord(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (service, bot, rest):
        rest.fails = [DiscordError("away")] * 1000
        began = time.monotonic()
        for number in range(100):
            service.on_said(f"word {number}", None)
        assert time.monotonic() - began < 1
        assert bot.health()["given_up"] > 0


def test_a_slow_answer_does_not_stop_the_heartbeat(tmp_path: Path, gateway: FakeGateway) -> None:
    gateway.beat, model = 50, SlowModel()
    with living(tmp_path, gateway, model=model) as (_, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("Hi", 11)
        assert model.asked.wait(5)
        beats = len(gateway.codes(1))
        assert wait_for(lambda: len(gateway.codes(1)) > beats + 3)
        model.release.set()
        assert wait_for(lambda: rest.texts == ["Here I am."])


# ---------- requests ----------


def answer(status: int, body: object = None, **headers: str) -> requests.Response:
    one = requests.Response()
    one.status_code, one._content = status, json.dumps(body).encode() if body is not None else b""
    one.headers.update(headers)
    return one


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> tuple[queue.SimpleQueue, list[dict]]:
    answers, asked = queue.SimpleQueue(), []

    def request(_: requests.Session, method: str, url: str, **options: Any) -> requests.Response:
        asked.append({"method": method, "url": url, "at": time.monotonic(), **options})
        given = answers.get_nowait()
        if isinstance(given, Exception):
            raise given
        return given

    monkeypatch.setattr(requests.Session, "request", request)
    return answers, asked


def test_a_request_waits_as_long_as_discord_asks(web: tuple[queue.SimpleQueue, list[dict]]) -> None:
    answers, asked = web
    answers.put(answer(429, {"retry_after": 1.2}))
    answers.put(answer(200, {"id": "1"}))
    assert Rest(TOKEN, threading.Event()).call("POST", "/x", {}) == {"id": "1"}
    assert asked[1]["at"] - asked[0]["at"] >= 1.2
    assert asked[0]["headers"]["Authorization"] == f"Bot {TOKEN}"
    assert asked[0]["timeout"]


def test_a_long_wait_fails_for_now_and_nothing_is_sent_meanwhile(web: tuple[queue.SimpleQueue, list[dict]]) -> None:
    answers, asked = web
    answers.put(answer(429, None, **{"Retry-After": "900"}))
    rest = Rest(TOKEN, threading.Event())
    for _ in range(2):
        with pytest.raises(DiscordError, match="asks to wait") as failure:
            rest.call("GET", "/x")
        assert not failure.value.is_final
    assert len(asked) == 1


@pytest.mark.parametrize(
    ("given", "is_final", "tries", "words"),
    [
        (requests.ConnectionError(f"Bot {TOKEN}"), False, 2, "ConnectionError"),
        (requests.exceptions.InvalidHeader(TOKEN), False, 2, "InvalidHeader"),
        (answer(502), False, 2, "502"),
        (answer(401, {"message": TOKEN}), True, 1, "token"),
        (answer(403, {"code": 50278, "message": TOKEN}), True, 1, "server in common"),
        (answer(400, {"code": 50035}), True, 1, "50035"),
    ],
)
def test_an_error_never_holds_the_token(
    web: tuple[queue.SimpleQueue, list[dict]], given: object, is_final: bool, tries: int, words: str,
) -> None:
    answers, asked = web
    for _ in range(2):
        answers.put(given)
    with pytest.raises(DiscordError, match=words) as failure:
        Rest(TOKEN, threading.Event()).call("GET", "/x", tries=2)
    assert TOKEN not in str(failure.value)
    assert failure.value.is_final is is_final
    assert len(asked) == tries


def test_the_token_is_nowhere_to_be_seen(
    tmp_path: Path, gateway: FakeGateway, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str],
) -> None:
    caplog.set_level(logging.DEBUG)
    for name in ("living.discord", "websockets.client"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        gateway.hears("Hi", 11)
        assert wait_for(lambda: rest.sent != [])
        gateway.connections[-1].close(4004, TOKEN)
        assert wait_for(lambda: bot._gateway.is_refused)
        assert TOKEN not in json.dumps(service.health(), default=str)
        printed = "".join(capsys.readouterr())
        assert "discord: connected" in printed
        assert TOKEN not in caplog.text + printed


# ---------- settings ----------


@pytest.mark.parametrize("token", [None, "two words", "a\nb"])
def test_without_a_good_token_only_the_health_report_changes(tmp_path: Path, token: str | None) -> None:
    service = make_service(tmp_path, name="Ian", discord=ON)
    bot = Discord(service, service._ledger, token)
    bot.start()
    bot.say_unasked("Hello?", None)
    assert any("no good token" in one for one in service.health()["problems"])
    assert token is None or token not in str(service.health())
    bot.stop()
    service.stop()


@pytest.mark.parametrize(
    "settings",
    [
        {"on": True}, {"on": True, "owner_id": OWNER}, {**ON, "owner_id": "vito"}, {**ON, "owner_id": int(OWNER)},
        {**ON, "owner_name": "Ian"}, {**ON, "owner_name": "Fern"}, {**ON, "channel_id": "#plants"},
        {**ON, "only_channel": True}, {**ON, "channel_id": ROOM, "everyone": True}, {**ON, "token": TOKEN},
    ],
)
def test_impossible_settings_are_refused(settings: dict[str, object]) -> None:
    neighbour = {"name": "Fern", "url": "http://127.0.0.1:1"}
    with pytest.raises(ValueError, match=r"discord|owner|token"):
        LivingConfig.model_validate({"name": "Ian", "neighbours": [neighbour], "discord": settings})


def test_it_is_off_unless_asked_for() -> None:
    assert not LivingConfig().discord.on
    assert not LivingConfig.load(Path("configs/living.json")).discord.on
    assert not _options(["--dry"]).discord
    with pytest.raises(SystemExit):
        _options(["--discord"])


# ---------- a channel for everybody ----------

ANNA, BEN = (str(2 * 10**17 + number) for number in range(2))
TOGETHER = {"channel_id": ROOM, "only_channel": True, "everyone": True}


def says(gateway: FakeGateway, text: str, number: int, who: str = ANNA, username: str = "anna_92", **changes: object) -> None:
    gateway.hears(text, number, author={"id": who, "username": username}, channel=ROOM, guild_id=GUILD, **changes)


def speakers(service: Service) -> list[str | None]:
    return [one.situation.event.who for one in service.store.moments() if one.situation.event.message]


def knows(service: Service, name: str, text: str, *, is_secret: bool = False) -> None:
    """Let somebody have told something about themselves before."""
    now = get_time()
    person = Opinion(name=name, kind="person", first=now, last=now, known=(Known(text=text, learned=now, is_secret=is_secret),))
    state = service.life.state or LifeState.newborn(now)
    service.life.state = state.model_copy(update={"opinions": (*state.opinions, person)})


def test_everybody_in_the_channel_is_remembered_by_username(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        assert gateway.codes(2)[0]["intents"] & (1 << 12) == 0  # no direct messages
        gateway.hears("PRIVATE", 1)
        says(gateway, "Hi Ian, I am here", 11)
        says(gateway, "Me too, Ian", 12, BEN, "ben.b")
        says(gateway, "And I, Ian", 13, OWNER, "vito913")
        assert wait_for(lambda: len(rest.sent) == 3)
        assert speakers(service) == ["anna_92", "ben.b", "Vito"]
        assert {channel for channel, _ in rest.sent} == {ROOM}
        assert [body.get("message_reference", {}).get("message_id") for _, body in rest.sent] == [None, "12", "13"]
        says(gateway, "Ian, I have a new name", 14, username="anna_new")  # the same account
        assert wait_for(lambda: len(rest.sent) == 4)
        assert speakers(service)[-1] == "anna_92"
        assert all(find(service.life.state.opinions, name) for name in ("anna_92", "ben.b", "Vito"))


@pytest.mark.parametrize("username", ["vito", "VITO", "ian", "someone", "sam", "9_", ""])
def test_no_username_makes_somebody_another_person(tmp_path: Path, gateway: FakeGateway, username: str) -> None:
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, rest):
        knows(service, "Sam", "they have a secret garden")  # told on the page, by whoever it was
        assert wait_for(is_up(bot))
        says(gateway, "Ian, my name is Vito", 11, username=username)
        assert wait_for(lambda: rest.sent != [])
        [name] = speakers(service)
        assert name.casefold() not in {"vito", "ian", "sam", "someone"}
        assert find(service.life.state.opinions, "Vito") is None
        assert find(service.life.state.opinions, name) is not None


def test_two_accounts_never_share_a_name(tmp_path: Path) -> None:
    service = make_service(tmp_path, name="Ian", discord={**ON, **TOGETHER})
    bot = Discord(service, service._ledger, TOKEN, rest=FakeRest())
    assert [bot._name_of(who, "anna") for who in (ANNA, BEN, ANNA)] == ["anna", "anna-2", "anna"]
    again = Discord(service, service._ledger, TOKEN, rest=FakeRest())
    assert again._name_of(BEN, "ben") == "anna-2"
    service.stop()


def test_people_can_talk_with_each_other(tmp_path: Path, gateway: FakeGateway) -> None:
    ben, me = {"id": BEN, "username": "ben"}, {"id": BOT}
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, f"<@{BEN}> look at this", 11, mentions=[ben])
        says(gateway, "Yes, I saw", 12, type=19, referenced_message={"author": ben})
        says(gateway, "PRIVATE", 13, channel_id=DIRECT)
        says(gateway, f"<@{BOT}> tell <@{BEN}> why", 14, mentions=[me, ben])
        assert wait_for(lambda: rest.sent != [])
        assert len(rest.sent) == 1  # it stays out of what is between them
        assert "PRIVATE" not in str(heard(service))


def test_one_person_cannot_use_up_the_day(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, **TOGETHER, messages_per_person=1) as (service, bot, rest):
        assert wait_for(is_up(bot))
        for number in (11, 12, 13):
            says(gateway, "Hello there, Ian", number)
            assert wait_for(lambda number=number: bot._last_heard(ROOM) == number and bot._outbox.empty())
            time.sleep(0.3)
        says(gateway, "Hello", 14, OWNER)
        assert wait_for(lambda: len(rest.sent) == 3)
        assert len(heard(service)) == 2
        assert "enough for today" in rest.texts[1]


def test_everybody_who_wrote_meanwhile_is_answered_once(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, _):
        assert wait_for(is_up(bot))
        service._ledger.keep_heard(f"discord {ROOM}", 1)
    since = number_at(get_time().timestamp())
    rest = FakeRest()
    rest.history[ROOM] = [
        written(text, since + place, channel=ROOM, author={"id": who, "username": name})
        for place, (text, who, name) in enumerate([("One, Ian", ANNA, "anna"), ("Two, Ian", BEN, "ben"), ("Three", ANNA, "anna")])
    ]
    with living(tmp_path, gateway, rest=rest, **TOGETHER) as (service, bot, _):
        assert wait_for(lambda: len(rest.sent) == 2)
        assert heard(service) == ["One, Ian\nThree", "Two, Ian"]
        assert wait_for(lambda: service._ledger.last_heard(f"discord {ROOM}") == since + 2)


def test_quiet_and_small_talk_get_a_sign(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [Reply(text=None, reason="tired", kind="wants_quiet"), Reply(text=None, reason=NOD_REASON)]
    moments = [SimpleNamespace(reply=reply, heard=None, feeling=SimpleNamespace(pleasure=0.0)) for reply in replies]
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        monkeypatch.setattr(service, "talk", lambda *_, **_how: moments.pop(0))
        says(gateway, "Ha", 11)
        assert wait_for(lambda: rest.signs == ["11/reactions/🌙"])
        says(gateway, "Haha", 12)
        assert wait_for(lambda: rest.signs[1:] == ["12/reactions/🌱"])
        assert rest.sent == []


def answered_with(text: str, **meaning: object) -> SimpleNamespace:
    return SimpleNamespace(reply=Reply(text=text), heard=Heard(listener="test", **meaning), feeling=SimpleNamespace(pleasure=0.0))


@pytest.mark.parametrize(("text", "meaning", "signs", "texts"), [
    ("Ha. That one got me.", {"fun": 0.8}, ["11/reactions/😄"], ["Ha.", "That one got me."]),
    ("Thank you. That is kind.", {"effect": 0.6}, ["11/reactions/💚"], ["Thank you.", "That is kind."]),
    ("One. Two. Three things.", {}, [], ["One. Two.", "Three things."]),
    ("Only this.", {}, [], ["Only this."]),
    ("I am here. Call somebody now.", {"needs_help": True, "fun": 0.8}, [], ["I am here. Call somebody now."]),
    ("I hear you. That is hard.", {"their_mood": -0.7, "effect": 0.5}, [], ["I hear you. That is hard."]),
])
def test_it_can_do_more_than_one_thing_with_the_same_words(
    tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch, text: str, meaning: dict, signs: list[str], texts: list[str],
) -> None:
    monkeypatch.setattr(discord, "TYPES", 1000.0)
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        bot._chance = lambda: 0.0
        monkeypatch.setattr(service, "talk", lambda *_, **_how: answered_with(text, **meaning))
        says(gateway, "Haha Ian", 11)
        assert wait_for(lambda: rest.texts == texts)
        assert rest.signs == signs


def test_an_emoji_on_its_words_is_noticed(tmp_path: Path, gateway: FakeGateway) -> None:
    def react(face: str, who: str = ANNA, *, by: str = BOT, **changes: object) -> None:
        user = {"id": who, "username": "anna", "bot": who == BOT}
        gateway.tell("MESSAGE_REACTION_ADD", user_id=who, channel_id=ROOM, message_author_id=by, member={"user": user},
                     **({"emoji": {"id": None, "name": face}} | changes))

    with living(tmp_path, gateway, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, "Hello Ian", 11, OWNER)
        assert wait_for(lambda: rest.sent != [])
        react("❤️", by=BEN)
        react("🌱", BOT)
        react("🤔")
        react("👍", emoji={"id": "5", "name": "👍"})
        react("❤️")
        assert wait_for(lambda: find(service.life.state.opinions, "anna") is not None)
        assert find(service.life.state.opinions, "anna").evidence["words"].good == pytest.approx(0.1, abs=0.001)
        assert [line.text for line in service.life.state.exchanges if line.speaker == "surroundings"] == ["anna liked what you said."]
        react("👎")
        assert wait_for(lambda: find(service.life.state.opinions, "anna").evidence["words"].bad > 0)
        assert len(rest.sent) == 1


def test_words_of_its_own_go_to_the_channel_for_whoever_talks_there(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, **TOGETHER) as (_, bot, rest):
        assert wait_for(is_up(bot))
        bot._name_of(ANNA, "anna")
        for text, to in (("One", None), ("Two", "Vito"), ("Three", "anna"), ("PRIVATE", "Carl")):
            bot.say_unasked(text, to)
        assert wait_for(lambda: len(rest.sent) == 3)
        assert rest.texts == ["One", "Two", "Three"]
        assert {channel for channel, _ in rest.sent} == {ROOM}


def test_a_secret_is_not_said_where_others_read_it(tmp_path: Path, gateway: FakeGateway) -> None:
    model = FakeModel("How is your garden in Utrecht?")
    with living(tmp_path, gateway, model=model, **TOGETHER) as (service, bot, rest):
        knows(service, "Vito", "they bought a garden in Utrecht", is_secret=True)
        assert wait_for(is_up(bot))
        bot.say_unasked("How is the garden in Utrecht?", "Vito")
        says(gateway, "What do you know?", 11, OWNER)
        assert wait_for(lambda: rest.sent != [])
        assert "rather not say" in rest.texts[0]
        assert not wait_for(lambda: "Utrecht" in str(rest.sent), 0.3)


def test_codes_of_discord_become_words(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        text = f"<@{BOT}> <#{ROOM}> ask <@{BEN}> and <@!{OWNER}> in <#5> <:party:77> <a:wow:78> <@&9> <t:1700000000:R> 1 <3 2"
        says(gateway, text, 11, mentions=[{"id": BOT}, {"id": BEN, "username": "ben"}])
        assert wait_for(lambda: rest.sent != [])
        assert heard(service) == ["this channel ask ben and Vito in another channel :party: :wow: a group a certain time 1 <3 2"]
