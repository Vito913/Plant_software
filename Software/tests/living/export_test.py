"""The talk on Discord is saved whole, with what the plant felt, and names can become codes."""

import json
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from src.living import export
from src.living.discord_wire import DiscordError

PLANT, VITO, ANNA = "1000000000000000009", "1000000000000000001", "1000000000000000002"
KNOWN = {VITO: "Vito", PLANT: "Ian"}
USERNAMES = {VITO: ("vito913", "V."), ANNA: ("anna.k", "Anna K"), PLANT: ("plantbot", None)}


def person(number: str) -> dict[str, Any]:
    username, shown = USERNAMES[number]
    return {"id": number, "username": username, "global_name": shown}


def wrote(number: int, who: str, text: str, at: str, **changes: object) -> dict[str, Any]:
    return {
        "id": str(number), "type": 0, "author": person(who), "content": text, "timestamp": f"2026-12-26T{at}+00:00",
        "attachments": [], "mentions": [], **changes,
    }


def moment(at: str, message: str | None, reply: str | None, *, who: str | None = "Vito", **changes: object) -> dict[str, Any]:
    return {
        "time": f"2026-12-26T{at}Z", "situation": {"event": {"message": message, "who": who}},
        "feeling": {"pleasure": -0.4, "arousal": 0.3, "dominance": 0.1}, "impulses": ["push back"], "reasons": ["Vito was rude."],
        "reply": {"text": reply, "reason": "it is hurt and chose not to answer"}, **changes,
    }


def told(messages: list[dict[str, Any]], moments: list[dict[str, Any]] = [], turns: list[dict[str, Any]] = []) -> list[dict[str, Any]]:  # noqa: B006
    return export.lines(messages, moments, turns, export.names_of(messages, KNOWN, PLANT))


class Pages:
    """A channel with this many messages, which gives a hundred at a time, newest first."""

    def __init__(self, count: int) -> None:
        self.all = [wrote(number, VITO, str(number), "10:00:00") for number in range(1, count + 1)]
        self.asked: list[str] = []

    def call(self, method: str, path: str) -> list[dict[str, Any]]:
        assert method == "GET"
        self.asked.append(path)
        before = int(path.partition("before=")[2] or 10**9)
        return [one for one in reversed(self.all) if int(one["id"]) < before][:100]


@pytest.mark.parametrize(("count", "asks"), [(0, 1), (99, 1), (100, 2), (250, 3)])
def test_the_whole_channel_is_read_oldest_first(count: int, asks: int) -> None:
    pages = Pages(count)
    assert [int(one["id"]) for one in export.read_channel(pages, "5")] == list(range(1, count + 1))
    assert len(pages.asked) == asks


def test_each_answer_gets_what_it_felt_then_also_when_it_was_sent_in_parts() -> None:
    messages = [
        wrote(1, VITO, "what's your problem", "10:00:00"),
        wrote(2, PLANT, "Nothing.", "10:00:05"),
        wrote(3, PLANT, "Your question just landed badly", "10:00:08"),
        wrote(4, PLANT, "Nothing.", "15:00:00"),
    ]
    first, second, third, last = told(messages, [moment("10:00:02", "what's your problem", "Nothing. Your question just landed badly.")])
    assert second["inside"]["felt"]["pleasure"] == -0.4
    assert second["inside"]["wanted_to"] == ["push back"]
    assert third["inside"] == second["inside"]
    assert "unpleasant" in second["inside"]["felt_in_words"]
    assert "inside" not in last  # hours later, so not that answer
    assert "silent_because" not in first


def test_it_tells_why_there_was_no_answer_only_beside_the_words_of_that_person() -> None:
    messages = [wrote(1, VITO, "hello?", "10:00:00"), wrote(2, ANNA, "hello?", "10:00:01")]
    vito, anna = told(messages, [moment("10:00:03", "hello?", None)])
    assert vito["silent_because"] == "it is hurt and chose not to answer"
    assert "silent_because" not in anna


def test_words_that_nobody_asked_for_are_marked() -> None:
    turn = {"time": "2026-12-26T12:00:00Z", "acts": [{"text": "anyone awake?", "thought": "It is quiet.", "is_done": True}]}
    assert told([wrote(1, PLANT, "anyone awake?", "12:00:20")], turns=[turn])[0]["by_itself"] == "It is quiet."


def test_notices_of_discord_are_left_out_and_answers_point_to_the_right_line() -> None:
    messages = [
        wrote(1, VITO, "", "10:00:00", type=7),
        wrote(2, VITO, "hi", "10:00:01"),
        wrote(3, ANNA, f"<@{PLANT}> ask <@{VITO}>", "10:00:02", type=19, message_reference={"message_id": "2"}, mentions=[person(VITO)]),
    ]
    first, second = told(messages)
    assert (first["number"], second["answers"]) == (1, 1)
    assert second["text"] == "ask Vito"


def test_codes_leave_no_name_behind() -> None:
    messages = [
        wrote(1, ANNA, "vito913 is Vito", "10:00:00"),
        wrote(2, PLANT, "Hi ANNA.K", "10:00:05"),
        wrote(3, VITO, "Anna K, Vitos mug", "10:00:09"),
    ]
    names = export.names_of(messages, KNOWN, PLANT)
    found = export.lines(messages, [moment("10:00:02", "vito913 is Vito", "Hi anna.k", who="anna.k")], [], names)
    coded, key = export.with_codes(found, names)
    assert [line["who"] for line in coded] == ["P1", "Ian", "P2"]
    assert [line["text"] for line in coded] == ["P2 is P2", "Hi P1", "P1, Vitos mug"]
    assert coded[1]["inside"]["because"] == ["P2 was rude."]
    assert key == {"P1": ["Anna K", "anna.k"], "P2": ["V.", "Vito", "vito913"]}


def test_the_files_can_be_read_back(tmp_path: Path) -> None:
    messages = [wrote(1, VITO, "héy", "10:00:00", reactions=[{"emoji": {"name": "👋"}, "count": 1}])]
    export.save(tmp_path / "new", told(messages))
    assert json.loads((tmp_path / "new" / "chat.jsonl").read_text("utf-8"))["text"] == "héy"
    assert "**Vito**: héy _(👋 1)_" in (tmp_path / "new" / "chat.md").read_text("utf-8")
    assert not (tmp_path / "new" / "who-is-who.json").exists()


class Account:
    """Discord with one short talk."""

    def __init__(self, token: str, stopping: object) -> None:
        assert token == "a-token"  # noqa: S105

    def call(self, method: str, path: str) -> Any:  # noqa: PLR6301
        assert method == "GET"
        if path == "/users/@me":
            return person(PLANT)
        return [wrote(2, PLANT, "Hey", "10:00:05"), wrote(1, VITO, "hi", "10:00:00")]


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DISCORD_TOKEN", "a-token")
    monkeypatch.setattr(export, "Rest", Account)
    with sqlite3.connect(tmp_path / "plant.db") as life:
        for table in ("moments", "turns"):
            life.execute(f"CREATE TABLE {table} (id TEXT, time INTEGER, data TEXT)")
        life.execute("INSERT INTO moments VALUES ('a', 1, ?)", (json.dumps(moment("10:00:02", "hi", "Hey")),))
    with sqlite3.connect(tmp_path / "plant-counts.db") as counts:
        counts.execute("CREATE TABLE people (account TEXT, key TEXT, name TEXT)")
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "name": "Ian", "folder": str(tmp_path),
        "discord": {"on": True, "owner_id": VITO, "owner_name": "Vito", "channel_id": "1000000000000000005"},
    }), "utf-8")
    return path


def test_it_saves_the_talk_and_leaves_the_life_as_it_was(settings: Path, tmp_path: Path) -> None:
    before = (tmp_path / "plant.db").read_bytes()
    assert export.main(["--config", str(settings), "--out", str(tmp_path / "out"), "--codes"]) == 0
    rows = [json.loads(line) for line in (tmp_path / "out" / "chat.jsonl").read_text("utf-8").splitlines()]
    assert [(row["who"], "inside" in row) for row in rows] == [("P1", False), ("Ian", True)]
    assert (tmp_path / "out" / "who-is-who.json").stat().st_mode & 0o077 == 0
    assert (tmp_path / "plant.db").read_bytes() == before


def test_it_saves_nothing_when_discord_refuses(settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object) -> None:
        msg = "Discord refused a request (403)"
        raise DiscordError(msg)

    monkeypatch.setattr(Account, "call", refuse)
    assert export.main(["--config", str(settings), "--out", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()
