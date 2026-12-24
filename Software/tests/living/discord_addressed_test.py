"""In the channel with everybody: which words are surely for the plant, and what it does with the others."""
# ruff: noqa: F811 - a fixture is used by its name

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from src.inner_life.listening import RulesListener
from src.inner_life.talking import OVERHEARD_REASON
from src.inner_life.types import Heard, Reply
from src.living import discord
from src.living.discord import Discord, number_at
from src.living.discord_group import EMOJI, passing_sign
from src.living.service import BusyError, Service
from src.utils import get_time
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
    living,
    says,
    written,
)
from tests.living.discord_tools_test import PHOTO, PNG
from tests.living.parts import wait_for
from tests.living.seeing_test import FakeEyes

FEELING = SimpleNamespace(pleasure=0.0)


class Mind:
    """Stands in for the mind: answers what is surely for the plant, and stays out of the rest."""

    def __init__(self, *, answers_all: bool = False) -> None:
        self.told: list[tuple[str, bool]] = []
        self.to: list[str | None] = []
        self.looked: list[tuple[str, str]] = []  # a second time
        self.later: str | None = "I do."  # what it says then
        self.while_it_thinks: Callable[[], object] = lambda: None
        self.answers_all = answers_all
        self.meaning = Heard(listener="fake")

    def talk(self, text: str, _: str | None = None, *, is_addressed: bool = True, to: str | None = None, **__: bool) -> SimpleNamespace:
        self.told.append((text, is_addressed))
        self.to.append(to)
        is_answered = is_addressed or self.answers_all
        reply = Reply(text="Hello.", reason="it answers") if is_answered else Reply(text=None, reason=OVERHEARD_REASON)
        return SimpleNamespace(reply=reply, heard=self.meaning, feeling=FEELING)

    def join_later(self, who: str, text: str, is_still_open: Callable[[], bool]) -> SimpleNamespace | None:
        self.looked.append((who, text))
        self.while_it_thinks()
        if not is_still_open():
            return None
        reply = Reply(text=self.later, reason="it joins in")
        return SimpleNamespace(reply=reply, heard=self.meaning, feeling=FEELING) if self.later else None


@contextmanager
def talking(
    folder: Path, gateway: FakeGateway, *, answers_all: bool = False, chance: float = 0.99, **options: object,
) -> Iterator[tuple[Mind, Service, Discord, FakeRest]]:
    mind = Mind(answers_all=answers_all)
    with living(folder, gateway, **(TOGETHER | options)) as (service, bot, rest):
        assert wait_for(is_up(bot))
        service.talk, service.join_later = mind.talk, mind.join_later
        bot._group._chance = lambda: chance
        yield mind, service, bot, rest


def is_done(bot: Discord, number: int) -> bool:
    """Wait until a message counts as heard and what came of it is sent."""
    is_so = wait_for(lambda: (bot._ledger.last_heard(f"discord {ROOM}") or 0) >= number and bot._outbox.empty())
    time.sleep(0.05)
    return is_so


# ---------- surely for the plant ----------


@pytest.mark.parametrize(("text", "changes", "is_addressed"), [
    (f"<@{BOT}> how are you?", {"mentions": [{"id": BOT}]}, True),
    (f"<@!{BOT}> how are you?", {}, True),
    ("Yes, I did", {"type": 19, "referenced_message": {"author": {"id": BOT}}}, True),
    ("what does IAN think?", {}, True),
    ("Ian's soil looks dry", {}, True),
    ("This mfr spitting", {}, False),
    ("Ask Brian or Iana", {}, False),
    ("the guardian_ian_1 server", {}, False),
])
def test_a_tag_a_reply_or_its_name_is_surely_for_it(
    tmp_path: Path, gateway: FakeGateway, text: str, changes: dict[str, object], is_addressed: bool,
) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, rest):
        says(gateway, text, 11, **changes)
        assert is_done(bot, 11)
        assert [one for _, one in mind.told] == [is_addressed]
        assert len(rest.sent) == rest.typed == int(is_addressed)


def test_whoever_was_answered_can_go_on_until_somebody_else_writes(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        for number, (text, who) in enumerate([
            ("Hi Ian", ANNA), ("How was your day?", ANNA), ("lol", BEN), ("And your night?", ANNA), ("Ian?", ANNA), ("Good", ANNA),
        ], 11):
            says(gateway, text, number, who, "anna" if who == ANNA else "ben")
            assert is_done(bot, number)
        assert [one for _, one in mind.told] == [True, True, False, False, True, True]


def test_words_between_others_are_heard_and_end_a_talk(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, rest):
        says(gateway, "Hi Ian", 11)
        assert is_done(bot, 11)
        says(gateway, f"<@{ANNA}> did you sleep?", 12, BEN, "ben", mentions=[{"id": ANNA, "username": "anna_92"}])
        assert is_done(bot, 12)
        says(gateway, "Yes, I did", 13)
        assert is_done(bot, 13)
        assert mind.told == [("Hi Ian", True), ("anna_92 did you sleep?", False), ("Yes, I did", False)]
        assert mind.to == [None, "anna_92", None]
        assert (len(rest.sent), rest.typed) == (1, 1)
        assert bot._ledger.spent(f"discord overheard {BEN}", get_time().date()) == 1
        assert bot._ledger.spent(f"discord {BEN}", get_time().date()) == 0


def test_a_talk_goes_on_for_five_minutes(tmp_path: Path, gateway: FakeGateway) -> None:
    now = get_time().timestamp()
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        for text, after in (("Hi Ian", 0), ("Nice", 200), ("Nobody here", 400)):
            says(gateway, text, number_at(now + after))
            assert is_done(bot, number_at(now + after))
        assert [one for _, one in mind.told] == [True, True, False]


def test_messages_heard_together_are_for_it_when_one_is(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        says(gateway, "What a day", 11)
        says(gateway, "right Ian?", 12)
        assert is_done(bot, 12)
        assert mind.told == [("What a day\nright Ian?", True)]


def test_alone_with_its_owner_everything_is_for_it(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, everyone=False) as (mind, _, bot, _):
        says(gateway, "What a day", 11, OWNER)
        assert is_done(bot, 11)
        assert mind.told == [("What a day", True)]


def test_a_direct_message_is_for_it(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway) as (service, bot, rest):
        assert wait_for(is_up(bot))
        mind = Mind()
        service.talk = mind.talk
        gateway.hears("What a day", 11, channel=DIRECT)
        assert wait_for(lambda: rest.sent != [])
        assert mind.told == [("What a day", True)]


# ---------- what it does with the others ----------


def test_now_and_then_it_gives_an_emoji_and_a_greeting_always_gets_a_wave(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, service, bot, rest):
        says(gateway, "hahaha no way", 11)
        assert is_done(bot, 11)
        says(gateway, "hey all!", 12)
        assert is_done(bot, 12)
        assert rest.signs == ["12/reactions/👋"]
        bot._group._chance = lambda: 0.1
        says(gateway, "hahaha no way again", 13)
        assert is_done(bot, 13)
        mind.meaning = Heard(listener="fake", effect=-0.6)
        says(gateway, "what a bore", 14)
        assert is_done(bot, 14)
        mind.meaning = Heard(listener="fake")
        service.life.feels_like_talking = lambda _: {"quiet_until": get_time() + timedelta(hours=1)}
        says(gateway, "hahaha still", 15)
        assert is_done(bot, 15)
        assert rest.signs == ["12/reactions/👋", "13/reactions/😂"]
        assert (rest.sent, rest.typed) == ([], 0)
        assert [one.number for one in bot._group._heard] == [11, 12, 13, 14, 15]
        assert bot._group._marked == {12, 13}


@pytest.mark.parametrize(("text", "sign"), [
    ("hoi", "👋"), ("Hey all", "👋"), ("good morning everyone ☀️", "👋"), ("goedemorgen!", "👋"), ("hi 😢", None),
    ("hey did you see that", "👀"), ("hoi Ben", "👀"), ("This mfr spitting", "🔥"), ("I need coffee", "☕"),
    ("my grandma died", None), ("you all 💔", None), ("mijn kat is ziek", None), ("he is so useless", None),
])
def test_the_emoji_fits(text: str, sign: str | None) -> None:
    assert passing_sign(text, Heard(listener="fake")) == sign
    assert sign is None or sign in EMOJI


def test_nothing_light_goes_on_what_is_hard_or_not_understood() -> None:
    calm = Heard(listener="fake")
    hard = [calm.model_copy(update=one) for one in ({"needs_help": True}, {"may_need_help": True}, {"offence": 0.4}, {"effect": -0.5})]
    assert [passing_sign("well then", one) for one in (*hard, None)] == [None] * 5


def test_what_it_overhears_has_its_own_count_and_no_notice(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, messages_per_person=2) as (mind, _, bot, rest):
        for number in (11, 12, 13):
            says(gateway, f"word {number}", number)
            assert is_done(bot, number)
        assert mind.told == [("word 11", False), ("word 12", False)]
        assert rest.sent == []
        for number in (14, 15, 16):
            says(gateway, f"Ian, word {number}", number)
            assert is_done(bot, number)
        assert len(mind.told) == 4
        assert rest.texts[:2] == ["Hello.", "Hello."]
        assert "enough for today" in rest.texts[2]


def test_the_owner_is_overheard_without_limit(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, messages_per_person=1) as (mind, _, bot, _):
        for number in (11, 12):
            says(gateway, "well", number, OWNER)
            assert is_done(bot, number)
        assert len(mind.told) == 2


@pytest.mark.parametrize("failure", [BusyError("busy"), RuntimeError("odd"), None])
def test_nothing_is_told_when_words_that_may_not_be_for_it_are_lost(
    tmp_path: Path, gateway: FakeGateway, failure: Exception | None,
) -> None:
    def talk(*_: object, **__: bool) -> SimpleNamespace:
        if failure:
            raise failure
        reply = Reply(text=None, reason="no words: it reached its limit")
        return SimpleNamespace(reply=reply, heard=Heard(listener="fake"), feeling=FEELING)

    with talking(tmp_path, gateway) as (_, service, bot, rest):
        service.talk = talk
        says(gateway, "Well", 11)
        says(gateway, "x" * 1001, 12, BEN)
        says(gateway, "", 13, attachments=[{"id": "1"}])
        assert is_done(bot, 13)
        assert not wait_for(lambda: rest.sent != [], 0.2)
        says(gateway, "Ian?", 14)
        assert wait_for(lambda: len(rest.sent) == 1)


def test_a_photo_is_only_looked_at_when_it_is_for_the_plant(
    tmp_path: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetched: list[str] = []
    monkeypatch.setattr(discord, "fetch_photo", lambda url, _: fetched.append(url) or PNG)
    with talking(tmp_path, gateway) as (mind, service, bot, rest):
        service.outside = replace(service.outside, eyes=FakeEyes())
        says(gateway, "my cat", 11, attachments=[PHOTO])
        assert is_done(bot, 11)
        says(gateway, "", 12, attachments=[PHOTO])
        assert is_done(bot, 12)
        assert mind.told == [("my cat", False)]
        assert bot._ledger.spent(f"discord overheard {ANNA}", get_time().date()) == 1
        assert (fetched, rest.sent) == ([], [])
        service.show = lambda _photo, text, who, **how: mind.talk(text, who, **how)
        says(gateway, "Ian, look", 13)
        says(gateway, "", 14, attachments=[PHOTO])
        assert is_done(bot, 14)
        assert fetched == [PHOTO["url"]]
        assert mind.told[1:] == [("Ian, look", True)]


def test_words_that_the_mind_takes_as_its_own_are_answered_and_open_a_talk(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, answers_all=True) as (mind, _, bot, rest):
        says(gateway, "Are you thirsty?", 11)
        assert is_done(bot, 11)
        says(gateway, "And now?", 12)
        assert is_done(bot, 12)
        assert [one for _, one in mind.told] == [False, True]
        assert rest.texts == ["Hello.", "Hello."]
        assert rest.typed == 1


def test_joining_in_with_others_opens_no_talk(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway, answers_all=True) as (mind, _, bot, rest):
        mind.meaning = Heard(listener="fake", is_for_plant=False)
        for number in (11, 12):
            says(gateway, "He sings so well", number)
            assert is_done(bot, number)
        assert [one for _, one in mind.told] == [False, False]
        assert rest.texts == ["Hello.", "Hello."]


# ---------- after an absence, and with the real mind ----------


def test_after_an_absence_each_is_heard_and_only_what_is_for_it_answered(tmp_path: Path, gateway: FakeGateway) -> None:
    with living(tmp_path, gateway, **TOGETHER) as (service, bot, _):
        assert wait_for(is_up(bot))
        service._ledger.keep_heard(f"discord {ROOM}", 1)
    since, rest = number_at(get_time().timestamp()), FakeRest()
    rest.history[ROOM] = [
        written(text, since + place, channel=ROOM, guild_id=GUILD, author={"id": who, "username": "anna" if who == ANNA else "ben"})
        for place, (text, who) in enumerate([("Ian, you there?", ANNA), ("This mfr spitting", BEN), ("x" * 1001, BEN)])
    ]
    with staying_out(tmp_path, gateway, Outsider(), rest) as (service, bot):
        assert is_done(bot, since + 2)
        assert wait_for(lambda: len(rest.sent) == 1)
        assert heard(service)[0] == "Ian, you there?"
        assert rest.texts == ["Hello Vito."]
        assert service._ledger.last_heard(f"discord {ROOM}") == since + 2


class Outsider(RulesListener):
    """Takes nothing as meant for the plant."""

    def listen(self, *args: object, **options: object) -> Heard:
        return super().listen(*args, **options).model_copy(update={"is_for_plant": False})


@contextmanager
def staying_out(folder: Path, gateway: FakeGateway, listener: RulesListener, rest: FakeRest) -> Iterator[tuple[Service, Discord]]:
    """A whole plant that hears its missed messages at once, so its ears are changed before the bot starts."""
    make = discord.Discord.start
    with pytest.MonkeyPatch.context() as patch:
        def start(bot: Discord) -> None:
            bot._service.life._listener = listener
            make(bot)

        patch.setattr(discord.Discord, "start", start)
        with living(folder, gateway, rest=rest, **TOGETHER) as (service, bot, _):
            yield service, bot


def test_the_mind_itself_stays_out(tmp_path: Path, gateway: FakeGateway) -> None:
    model = FakeModel("Hello.")
    with living(tmp_path, gateway, model=model, **TOGETHER) as (service, bot, rest):
        assert wait_for(is_up(bot))
        service.life._listener = Outsider()
        says(gateway, "hey all", 11)
        assert wait_for(lambda: rest.signs == ["11/reactions/👋"])
        says(gateway, "Ian, are you there?", 12)
        assert wait_for(lambda: rest.texts == ["Hello."])


# ---------- people by the name that the plant knows ----------


@pytest.mark.parametrize(("text", "told"), [
    ("Ian, how do you feel about Vito913?", "Ian, how do you feel about Vito?"),
    ("Ian, @vito913's plant. VITO913.", "Ian, Vito's plant. Vito."),
    ("Ian, vito9134, xvito913, vito913.b, me@vito913.nl, a.nl/vito913", "Ian, vito9134, xvito913, vito913.b, me@vito913.nl, a.nl/vito913"),
    ("Ian, is sun nice? @sun is", "Ian, is sun nice? sun-2 is"),  # an ordinary word, unless it is written with @
    (f"Ian, <@{BEN}> and <@{OWNER}> and Anna_92", "Ian, sun-2 and Vito and Anna_92"),
])
def test_a_username_is_heard_as_the_name_that_the_plant_knows(tmp_path: Path, gateway: FakeGateway, text: str, told: str) -> None:
    with talking(tmp_path, gateway) as (mind, service, bot, _):
        service._ledger.keep_name(BEN, "sun-2", "sun-2")
        says(gateway, "Hi Ian", 11, OWNER, "vito913")
        says(gateway, "Hi Ian", 12, BEN, "sun")
        assert is_done(bot, 12)
        says(gateway, text, 13)
        assert is_done(bot, 13)
        assert mind.told[-1][0] == told


def test_a_username_that_went_to_somebody_else_is_theirs(tmp_path: Path, gateway: FakeGateway) -> None:
    with talking(tmp_path, gateway) as (mind, _, bot, _):
        says(gateway, "Hi Ian", 11, ANNA, "kate_1")
        assert is_done(bot, 11)
        says(gateway, "Hi Ian", 12, ANNA, "kate_new")
        says(gateway, "Hi Ian", 13, BEN, "kate_1")
        assert is_done(bot, 13)
        tagged = [{"id": ANNA, "username": "kate_new"}, {"id": BOT}]
        says(gateway, f"Ian, kate_1, kate_new and <@{ANNA}>", 14, BEN, "kate_1", mentions=tagged)
        assert is_done(bot, 14)
        assert mind.told[-1][0] == "Ian, kate_1-2, kate_1 and kate_1"


# ---------- no plant as a signature ----------


@pytest.mark.parametrize(("said", "posted"), [
    (["ok 🌿", "sure 🌱", "why 🌿🌱"], ["ok 🌿", "sure", "why"]),
    (["ha 😂", "yes", "no", "well 🌿", "fine ❤️"], ["ha 😂", "yes", "no", "well", "fine ❤️"]),
    (["ha 😂", "yes", "no", "hm", "well 🌿"], ["ha 😂", "yes", "no", "hm", "well 🌿"]),
    (["ha 😂", "🌿", "a 🌿 leaf"], ["ha 😂", "🌿", "a 🌿 leaf"]),
])
def test_a_plant_does_not_end_one_line_after_the_other(tmp_path: Path, gateway: FakeGateway, said: list[str], posted: list[str]) -> None:
    with talking(tmp_path, gateway) as (_, _, bot, rest):
        for text in said:
            bot.say_unasked(text, None)
            bot._post(ROOM, "*Ian was busy.*")  # not said by the plant
        assert wait_for(lambda: len(rest.sent) == 2 * len(said))
        assert rest.texts[::2] == posted
