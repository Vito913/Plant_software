"""What the plant does by itself in its channel: an emoji, a question to everybody, and a line under its name."""
# ruff: noqa: F811 - a fixture is used by its name

from pathlib import Path

import pytest

from src.living import discord
from src.living.service import Service
from tests.inner_life.fakes import FakeMind, FakeModel
from tests.living.discord_test import (  # noqa: F401
    ANNA,
    BOT,
    GUILD,
    ROOM,
    TOGETHER,
    FakeGateway,
    _quick,
    gateway,
    is_up,
    knows,
    living,
    says,
)
from tests.living.discord_tools_test import ToolRest
from tests.living.parts import wait_for

SLEEP = {"action": "sleep", "minutes": 60}
QUESTION = "What does rain sound like to you?"
POLL = {"action": "poll", "text": f"{QUESTION} | drums | whispers | applause"}


class PollRest(ToolRest):
    """Gives each message a number, as Discord does."""

    def call(self, method: str, path: str, body: object = None, *, tries: int = 3) -> object:
        given = super().call(method, path, body, tries=tries)
        return {"id": "500"} if method == "POST" and path.endswith("/messages") else given


def acts(service: Service, *forms: dict[str, object]) -> tuple[list[tuple[bool, str]], FakeMind]:
    """Let it do these things in a time of its own, by day."""
    mind = FakeMind(*forms, SLEEP)
    service.life._is_night = lambda _: False
    turn = service.life.own_turn(service.now(), mind=mind, world=service.world, group=service.group)
    return [(one.is_done, one.result) for one in turn.acts[:-1]], mind


def result(number: int = 500, winner: str | None = "whispers", votes: int = 3, most: int = 2, **changes: object) -> dict[str, object]:
    fields = {"poll_question_text": QUESTION, "victor_answer_votes": str(most), "total_votes": str(votes)}
    fields |= {"victor_answer_text": winner} if winner else {}
    return {
        "id": "900", "type": 46, "channel_id": ROOM, "guild_id": GUILD, "author": {"id": BOT, "bot": True}, "content": "",
        "message_reference": {"message_id": str(number)},
        "embeds": [{"type": "poll_result", "fields": [{"name": name, "value": value} for name, value in fields.items()]}],
    } | changes


def noticed(service: Service) -> list[str]:
    return [line.text for line in service.life.state.exchanges if line.speaker == "surroundings" and "asked everybody" in line.text]


def test_it_gives_an_emoji_to_something_that_was_said(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=PollRest(), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, "Ian, I saw a hedgehog", 11)
        assert wait_for(lambda: rest.sent != [])
        react = {"action": "react", "to": "1"}
        told, mind = acts(service, react | {"text": "😮"}, react | {"text": "😮"}, react | {"to": "7", "text": "😮"})
        assert [is_done for is_done, _ in told] == [True, False, False]
        assert wait_for(lambda: rest.signs == ["11/reactions/😮"])
        system, prompt = mind.prompts[0]
        assert "- react: put an emoji" in system
        assert '1. anna_92, just now: "Ian, I saw a hedgehog"' in prompt
        assert "Said in the channel lately" not in mind.prompts[1][1]  # it has its emoji


def test_only_its_own_emoji_and_no_secrets(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=PollRest(), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, "Ian, don't tell anyone, but I like PRIVATE", 11)
        assert wait_for(lambda: rest.sent != [])
        assert service.group.said() == ()  # it asked to keep that to itself
        says(gateway, "I like tea", 12)
        assert wait_for(lambda: len(rest.sent) == 2)
        react = {"action": "react", "to": "1", "text": "😮"}
        told, _ = acts(service, react | {"to": "2", "text": "🖕"}, react)
        assert [is_done for is_done, _ in told] == [False, False]
        assert rest.signs == []


def test_it_asks_everybody_once_a_day_and_hears_what_they_chose(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=PollRest(), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, "Hello Ian", 11)
        assert wait_for(lambda: len(rest.sent) == 1)
        service.outside.__dict__["mind"] = FakeMind(POLL, SLEEP)
        service.life._is_night = lambda _: False
        turn = service.take_own_turn()
        assert turn.acts[0].is_done, turn.acts[0].result
        assert wait_for(lambda: len(rest.sent) == 2)
        channel, body = rest.sent[1]
        assert channel == ROOM
        assert body["poll"]["question"] == {"text": QUESTION}
        assert [one["poll_media"]["text"] for one in body["poll"]["answers"]] == ["drums", "whispers", "applause"]
        assert "content" not in body
        assert service.group.why_no_question() == "you asked everybody something today already"

        assert wait_for(lambda: service._ledger.last_heard("discord question") == 500)
        gateway.tell("MESSAGE_CREATE", **result(author={"id": ANNA}))
        gateway.tell("MESSAGE_CREATE", **result(499))
        gateway.tell("MESSAGE_CREATE", **result())
        gateway.tell("MESSAGE_CREATE", **result())
        assert wait_for(lambda: noticed(service) != [])
        assert not wait_for(lambda: len(noticed(service)) > 1, 0.4)
        assert noticed(service) == [f'You asked everybody "{QUESTION}". Most who answered chose "whispers".']
        assert service.life.state.unanswered == 0
        assert service.life.state.wakes_at <= service.now()


@pytest.mark.parametrize(("votes", "most", "winner", "words"), [
    (0, 0, None, "Nobody answered, and that is fine."),
    (4, 2, None, "People did not agree"),
    (2, 2, "drums", "Everybody who answered chose"),
])
def test_each_result_is_told(tmp_path: Path, gateway: FakeGateway, votes: int, most: int, winner: str | None, words: str) -> None:
    with living(tmp_path, gateway, rest=PollRest(), **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        says(gateway, "Hello Ian", 11)
        assert wait_for(lambda: rest.sent != [])
        service._ledger.keep_heard("discord question", 500)
        gateway.tell("MESSAGE_CREATE", **result(votes=votes, most=most, winner=winner))
        assert wait_for(lambda: noticed(service) != [])
        assert words in noticed(service)[0]


def test_a_result_that_came_while_it_was_away_is_heard(tmp_path: Path, gateway: FakeGateway) -> None:
    rest = PollRest()
    rest.history[ROOM] = [result()]
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, first):
        assert wait_for(is_up(bot))
        says(gateway, "Hello Ian", 11)
        assert wait_for(lambda: first.sent != [])
        service._ledger.keep_heard("discord question", 500)
    with living(tmp_path, gateway, rest=rest, **TOGETHER) as (service, bot, _):
        assert wait_for(lambda: noticed(service) != [])


@pytest.mark.parametrize("text", [
    "One | two", "Only a question?", "Will you leave me? | yes | please stay with me", "Q? | same | same", f"Q? | {'a' * 51} | b",
    "Does anna still have an exam on Friday? | yes | no", "Do you like 7? | yes | no",
])
def test_some_questions_are_not_asked(tmp_path: Path, gateway: FakeGateway, text: str) -> None:
    with living(tmp_path, gateway, rest=PollRest(), **TOGETHER) as (service, _, rest):
        knows(service, "anna", "they have an exam on Friday")
        told, _ = acts(service, {"action": "poll", "text": text}, {"action": "show", "text": text.replace("One | two", "a" * 61)})
        assert told[0][0] is False
        assert service._ledger.spent("discord question", service.now().date()) == 0
        assert rest.sent == []


def test_it_chooses_the_line_under_its_name(tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discord, "SHOW_EVERY", 0.1)
    with living(tmp_path, gateway, rest=PollRest(), **TOGETHER) as (service, bot, _):
        knows(service, "anna", "they have an exam on Friday")
        assert wait_for(is_up(bot))
        told, _ = acts(service, *({"action": "show", "text": text} for text in ("anna has an exam", "listening to the rain")))
        assert [is_done for is_done, _ in told] == [False, True]
        assert wait_for(lambda: gateway.codes(3) and gateway.codes(3)[-1]["activities"][0]["state"] == "💭 listening to the rain")


def test_without_a_channel_for_everybody_there_is_nothing_of_this(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, rest=PollRest(), model=FakeModel("Hi.")) as (service, _, rest):
        assert service.group is None
        told, mind = acts(service, POLL, {"action": "react", "to": "1"} | {"text": "😮"})
        assert [is_done for is_done, _ in told] == [False, False]
        assert "poll" not in mind.prompts[0][0]
        assert rest.sent == []
