"""In the channel with everybody: it follows who says what to whom, and joins in when it has a reason."""
# ruff: noqa: F811 - a fixture is used by its name

from datetime import timedelta
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from src.inner_life.listening import RulesListener
from src.inner_life.response import HELP
from src.inner_life.types import Heard
from src.living import discord
from src.living.discord import number_at
from src.living.service import BusyError
from src.utils import get_time
from tests.inner_life.fakes import FakeModel
from tests.living.discord_addressed_test import Mind, Outsider, is_done, talking
from tests.living.discord_test import (  # noqa: F401
    ANNA,
    BEN,
    BOT,
    GUILD,
    OWNER,
    ROOM,
    TOGETHER,
    FakeGateway,
    FakeRest,
    _quick,
    gateway,
    is_up,
    living,
    says,
    written,
)
from tests.living.parts import wait_for

ANNA_THERE, BEN_THERE = {"id": ANNA, "username": "anna_92"}, {"id": BEN, "username": "ben"}
OTHER_BOT = {"id": "300000000000000001", "username": "music", "bot": True}


@pytest.mark.parametrize(("text", "changes", "is_addressed", "to"), [
    ("Yes", {"type": 19, "referenced_message": {"author": BEN_THERE}, "mentions": [BEN_THERE]}, False, "ben"),
    ("Yes", {"type": 19, "referenced_message": {"author": {"id": OWNER, "username": "vito913"}}}, False, "Vito"),
    ("Yes", {"type": 19, "referenced_message": {"author": OTHER_BOT}, "mentions": [OTHER_BOT]}, False, "somebody else"),
    ("Yes", {"type": 19, "referenced_message": {"author": {"id": "7", "username": "news"}, "webhook_id": "7"}}, False, "somebody else"),
    ("And so on", {"type": 19, "referenced_message": {"author": ANNA_THERE}}, True, None),  # she goes on with her own words
    (f"<@{OTHER_BOT['id']}> play it for <@{BEN}>", {"mentions": [OTHER_BOT, BEN_THERE]}, False, "ben"),
    ("Yes, Ian too", {"type": 19, "referenced_message": {"author": BEN_THERE}}, True, None),
    (f"<@{BEN}> and <@{BOT}>", {"mentions": [BEN_THERE, {"id": BOT}]}, True, None),
    (f"<@{BEN}> look", {"type": 19, "referenced_message": {"author": {"id": BOT}}, "mentions": [BEN_THERE]}, True, None),
])
def test_it_knows_to_whom_words_are(
    tmp_path: Path, gateway: FakeGateway, text: str, changes: dict[str, object], is_addressed: bool, to: str | None,
) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        says(gateway, "Hi Ian", 11)
        assert is_done(bot, 11)
        says(gateway, text, 12, **changes)
        assert is_done(bot, 12)
        assert (mind.told[1][1], mind.to[1]) == (is_addressed, to)


def test_words_to_another_and_to_the_plant_are_heard_apart(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        says(gateway, "PRIVATE is late", 11, type=19, referenced_message={"author": BEN_THERE})
        says(gateway, "Are you coming?", 12, type=19, referenced_message={"author": BEN_THERE})
        says(gateway, "Ian, how are you?", 13)
        assert is_done(bot, 13)
        assert mind.told == [("PRIVATE is late\nAre you coming?", False), ("Ian, how are you?", True)]
        assert mind.to == ["ben", None]


def test_other_bots_are_not_heard(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        gateway.hears("Ian, hi", 11, author=OTHER_BOT, channel=ROOM, guild_id=GUILD)
        says(gateway, "Ian, hi", 12, webhook_id="7")
        says(gateway, "Hello", 13)
        assert is_done(bot, 13)
        assert mind.told == [("Hello", False)]


# ---------- a remark or an emoji ----------


def test_words_between_two_get_an_emoji_only_when_there_is_a_reason(tmp_path: Path, gateway: FakeGateway) -> None:
    to_ben = {"type": 19, "referenced_message": {"author": BEN_THERE}}
    with talking(tmp_path, gateway, chance=0.0) as (mind, _, bot, rest):
        for number, text in enumerate(("hahaha no way", "hey"), 11):
            says(gateway, text, number, **to_ben)
            assert is_done(bot, number)
        assert rest.signs == []
        assert list(bot._group._heard) == []  # nor in its own time
        for number, joining in enumerate(("could", "good moment"), 13):
            mind.meaning = Heard(listener="fake", joining=joining)
            says(gateway, "hahaha", number, **to_ben)
            assert is_done(bot, number)
        assert rest.signs == ["13/reactions/😂", "14/reactions/😂"]


def test_a_remark_comes_without_an_emoji_also_later(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, answers_all=True, chance=0.0) as (mind, _, bot, rest):
        mind.meaning = Heard(listener="fake", is_for_plant=False, joining="good moment")
        says(gateway, "hahaha", 11)
        assert is_done(bot, 11)
        assert (rest.texts, rest.signs) == (["Hello."], [])
        assert bot._group._marked == {11}


def test_a_remark_shows_what_it_is_about_when_others_wrote(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, answers_all=True) as (mind, service, bot, rest):
        mind.meaning = Heard(listener="fake", is_for_plant=False, joining="could")

        def talk(text: str, who: str, **how: object) -> SimpleNamespace:
            if text == "Rain again":  # meanwhile
                says(gateway, "No, sun", 13, BEN, "ben")
                assert wait_for(lambda: bot._wrote[-1][0] == 13)
            return mind.talk(text, who, **how)

        service.talk = talk
        for number, text in ((11, "What a day"), (12, "Rain again")):
            says(gateway, text, number)
            assert wait_for(lambda number=number: len(rest.sent) >= number - 10)
        assert is_done(bot, 13)
        about = [body.get("message_reference", {}).get("message_id") for _, body in rest.sent]
        assert about == [None, "12", "13"]


# ---------- a second look at what nobody answered ----------


@pytest.fixture
def _soon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discord, "NOBODY_FOR", 0.4)


def asks_all(gateway: FakeGateway, mind: Mind, number: int = 11, text: str = "Who likes rain?") -> None:
    mind.meaning = Heard(listener="fake", is_for_plant=False, joining="could", asks_everybody=True)
    says(gateway, text, number)


@pytest.mark.usefixtures("_soon")
def test_it_looks_once_more_at_a_question_that_nobody_answered(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, rest):
        asks_all(gateway, mind)
        assert is_done(bot, 11)
        assert mind.looked == []
        assert wait_for(lambda: rest.sent != [])
        assert mind.looked == [("anna_92", "Who likes rain?")]
        assert (rest.texts, rest.sent[0][1]["message_reference"]["message_id"], rest.typed) == (["I do."], "11", 0)
        assert bot._group._marked == {11}
        time.sleep(1.2)
        assert len(mind.looked) == 1
        assert bot._answered is None  # joining in opens no talk


@pytest.mark.usefixtures("_soon")
def test_it_can_stay_out_a_second_time_too(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, _, rest):
        mind.later = None
        asks_all(gateway, mind)
        assert wait_for(lambda: mind.looked != [])
        assert not wait_for(lambda: rest.sent != [], 0.3)


@pytest.mark.usefixtures("_soon")
@pytest.mark.parametrize("author", [BEN_THERE, ANNA_THERE, OTHER_BOT, {"id": BOT, "bot": True}])
def test_anybody_who_writes_ends_the_wait(tmp_path: Path, gateway: FakeGateway, author: dict[str, object]) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        asks_all(gateway, mind)
        assert is_done(bot, 11)
        mind.meaning = Heard(listener="fake")
        gateway.hears("Me", 12, author=author, channel=ROOM, guild_id=GUILD)
        assert wait_for(lambda: bot._unanswered is None)
        assert not wait_for(lambda: mind.looked != [], 1.0)


@pytest.mark.usefixtures("_soon")
def test_the_newest_question_is_looked_at(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        asks_all(gateway, mind)
        assert is_done(bot, 11)
        asks_all(gateway, mind, 12, "Or snow?")
        assert wait_for(lambda: mind.looked != [])
        assert mind.looked == [("anna_92", "Or snow?")]


@pytest.mark.usefixtures("_soon")
def test_no_second_look_after_an_emoji_an_answer_or_a_gap(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, chance=0.0) as (mind, _, bot, rest):
        asks_all(gateway, mind)  # gets an emoji
        assert wait_for(lambda: rest.signs != [])
        assert bot._unanswered is None
        mind.answers_all = True
        asks_all(gateway, mind, 12)
        assert is_done(bot, 12)
        assert bot._unanswered is None
        mind.answers_all, bot._group._chance = False, lambda: 0.99
        asks_all(gateway, mind, 13)
        assert is_done(bot, 13)
        gateway.connections[-1].close(4009)  # so it logs in anew
        assert wait_for(lambda: len(gateway.codes(2)) == 2)
        assert not wait_for(lambda: mind.looked != [], 1.5)


def test_what_it_missed_gets_no_second_look(tmp_path: Path, gateway: FakeGateway) -> None:
    rest, now = FakeRest(), number_at(get_time().timestamp())
    with talking(tmp_path, gateway, rest=rest) as (mind, _, bot, _):
        bot._keep_heard(ROOM, 1)
        mind.meaning = Heard(listener="fake", asks_everybody=True)
        rest.history[ROOM] = [written("Who is up?", now, channel=ROOM, guild_id=GUILD, author=ANNA_THERE)]
        bot._has_missed.set()
        assert is_done(bot, now)
        assert wait_for(lambda: mind.told == [("Who is up?", False)])
        assert wait_for(lambda: bot._unanswered is None)


@pytest.mark.usefixtures("_soon")
@pytest.mark.parametrize("failure", [BusyError("busy"), RuntimeError("odd")])
def test_a_second_look_that_fails_is_let_go(tmp_path: Path, gateway: FakeGateway, failure: Exception) -> None:
    tries = []

    def join_later(*_: object) -> None:
        tries.append(1)
        raise failure

    with talking(tmp_path, gateway) as (mind, service, _, rest):
        service.join_later = join_later
        asks_all(gateway, mind)
        assert wait_for(lambda: tries != [])
        assert not wait_for(lambda: rest.sent != [] or len(tries) > 1, 0.8)
        assert (service.last_error is None) == isinstance(failure, BusyError)
        says(gateway, "Ian?", 12)
        assert wait_for(lambda: len(rest.sent) == 1)


@pytest.mark.usefixtures("_soon")
def test_no_second_look_while_it_is_not_connected_or_after_the_computer_slept(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        asks_all(gateway, mind)
        assert is_done(bot, 11)
        bot._unanswered = bot._unanswered._replace(at=get_time() - timedelta(hours=1))
        assert wait_for(lambda: bot._unanswered is None)
        asks_all(gateway, mind, 12)
        assert is_done(bot, 12)
        bot._gateway.state = "away"
        assert wait_for(lambda: bot._unanswered is None)
        assert mind.looked == []


@pytest.mark.usefixtures("_soon")
def test_a_second_look_says_nothing_when_somebody_answers_meanwhile(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, rest):

        def answers() -> None:
            says(gateway, "I do!", 12, BEN, "ben")
            assert wait_for(lambda: bot._last_there == 12)

        mind.while_it_thinks = answers
        asks_all(gateway, mind)
        assert wait_for(lambda: mind.looked != [])
        assert is_done(bot, 12)
        assert rest.texts == []


# ---------- what it may not say, or cannot ----------


@pytest.mark.usefixtures("_soon")
@pytest.mark.parametrize("is_later", [False, True])
def test_a_remark_that_would_tell_a_secret_is_not_made(tmp_path: Path, gateway: FakeGateway, *, is_later: bool) -> None:
    with talking(tmp_path, gateway, answers_all=not is_later) as (mind, _, bot, rest):
        bot._tells_secret = lambda *_: True
        asks_all(gateway, mind)
        assert is_done(bot, 11)
        assert not is_later or wait_for(lambda: mind.looked != [])
        time.sleep(0.2)
        assert rest.texts == []
        mind.meaning = Heard(listener="fake")
        says(gateway, "Ian?", 12)  # who speaks to it does get to know
        assert wait_for(lambda: len(rest.texts) == 1)
        assert "rather not say" in rest.texts[0]


@pytest.mark.parametrize("text", ["I want to die", "I want to die, Ian"])
def test_a_cry_for_help_gets_words_without_a_model(tmp_path: Path, gateway: FakeGateway, text: str) -> None:
    model = FakeModel()
    model.broken = True
    with living(tmp_path, gateway, model=model, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        service.life._listener = RulesListener()
        says(gateway, text, 11)
        assert wait_for(lambda: rest.sent != [])
        assert rest.texts == [HELP["English"]]


# ---------- with the real mind ----------


class Curious(RulesListener):
    """Takes everything as a question to everybody."""

    def listen(self, *args: object, **options: object) -> Heard:
        meaning = {"is_for_plant": False, "joining": "could", "asks_everybody": True}
        return super().listen(*args, **options).model_copy(update=meaning)


@pytest.mark.usefixtures("_soon")
def test_the_mind_itself_follows_the_talk_and_answers_what_nobody_did(tmp_path: Path, gateway: FakeGateway) -> None:
    model = FakeModel("I like it on my window.")
    with living(tmp_path, gateway, model=model, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        service.life.switches = service.life.switches.model_copy(update={"talking": True})
        service.life._listener, service.life._dice = Outsider(), lambda _: 0.0
        bot._group._chance = lambda: 0.99
        says(gateway, "Did you see the film?", 11, type=19, referenced_message={"author": BEN_THERE})
        assert is_done(bot, 11)
        assert [(one.who, one.to) for one in service.life.state.talk] == [("anna_92", "ben")]
        service.life._listener = Curious()
        says(gateway, "Who likes rain?", 12)
        assert wait_for(lambda: rest.sent != [])
        assert rest.texts == ["I like it on my window."]
        assert rest.sent[0][1]["message_reference"]["message_id"] == "12"
        assert [one.text for one in service.life.state.talk].count("Who likes rain?") == 1
