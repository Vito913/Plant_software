"""Saves the whole talk of the channel on Discord, with what the plant felt at each answer: `python -m src.living.export`.

It only reads: the channel as Discord has it, and the life, also while the plant is awake. It opens the life as plain data, so that it can
read a life of an older version without changing it.
"""

import argparse
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
from typing import Any, Final, NamedTuple

from src.inner_life.response import feeling_in_words
from src.inner_life.types import Pad
from src.utils.logging_config import get_component_logger

from .config import ConfigError, LivingConfig, load_secret
from .discord_wire import DiscordError, Rest

PAGE: Final = 100  # the most messages that Discord gives at once
CLOCKS_DIFFER: Final = timedelta(minutes=1)
SENT_WITHIN: Final = timedelta(minutes=65)  # an answer waits an hour at most when Discord cannot be reached
HEARD_WITHIN: Final = timedelta(hours=25)  # what was written while the plant was off is heard up to a day later
SHOWN_KINDS: Final = frozenset({0, 19})  # an ordinary message and a reply; the others tell of pins, joins and the like


class Names(NamedTuple):
    """Who is who.

    Attributes:
        plant: The account of the bot
        called: What the plant calls each account
        others: More names of each account, which are hidden too when names become codes
    """

    plant: str
    called: dict[str, str]
    others: dict[str, set[str]]


def read_channel(rest: Rest, channel: str) -> list[dict[str, Any]]:
    """Return all messages that stand in the channel now, oldest first.

    Raises:
        DiscordError: Discord refused, or could not be reached
    """
    found: dict[int, dict[str, Any]] = {}
    before = ""
    while True:
        page = rest.call("GET", f"/channels/{channel}/messages?limit={PAGE}{before}") or []
        new = {int(one["id"]): one for one in page if int(one["id"]) not in found}
        found |= new
        if len(page) < PAGE or not new:
            return [found[number] for number in sorted(found)]
        before = f"&before={min(new)}"


def read_rows(path: Path, query: str) -> list[tuple]:
    """Return rows of a file of the plant without changing it."""
    with closing(sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True, timeout=10)) as file:
        return file.execute(query).fetchall()


def names_of(messages: Iterable[dict[str, Any]], known: Mapping[str, str], plant: str) -> Names:
    """Work out what everybody in the channel is called. `known` is what the plant calls an account."""
    called, others = dict(known), {account: {name} for account, name in known.items()}
    for one in messages:
        for account in (one["author"], *one.get("mentions", ())):
            number = str(account["id"])
            given = {name for key in ("username", "global_name") if (name := account.get(key))}
            others.setdefault(number, set()).update(given)
            called.setdefault(number, account.get("username") or "somebody")
    called[plant] = known.get(plant) or called.get(plant, "plant")
    others.pop(plant, None)
    return Names(plant, called, others)


def lines(
    messages: Sequence[dict[str, Any]], moments: Sequence[dict[str, Any]], turns: Sequence[dict[str, Any]], names: Names,
) -> list[dict[str, Any]]:
    """Put what the plant felt beside each message that it wrote, and why it stayed silent beside each that it left without an answer."""
    shown = [one for one in messages if one.get("type", 0) in SHOWN_KINDS]
    numbers = {str(one["id"]): number for number, one in enumerate(shown, 1)}
    answers = [(_time(one), _bare(text), one) for one in moments if (text := (one.get("reply") or {}).get("text"))]
    heard = [(_time(one), _bare(text), one) for one in moments if (text := one["situation"]["event"].get("message"))]
    acts = [(turn, act) for turn in turns for act in turn["acts"] if act.get("is_done", True)]
    unasked = [(_time(turn), _bare(text), act) for turn, act in acts if (text := act.get("text"))]
    found = []
    for one in shown:
        account, time = str(one["author"]["id"]), datetime.fromisoformat(one["timestamp"])
        text = _with_names(one.get("content", ""), names)
        line: dict[str, Any] = {
            "number": numbers[str(one["id"])],
            "time": time.isoformat(timespec="seconds"),
            "who": names.called[account],
            "is_plant": account == names.plant,
            "text": text,
            "answers": numbers.get(str((one.get("message_reference") or {}).get("message_id"))),
            "photos": len(one.get("attachments", ())),
            "reactions": {sign["emoji"].get("name") or "?": sign["count"] for sign in one.get("reactions", ())},
        }
        if account == names.plant:
            if moment := _closest(answers, _bare(text), time - SENT_WITHIN, time + CLOCKS_DIFFER, time):
                line["inside"] = _inside(moment)
            elif act := _closest(unasked, _bare(text), time - SENT_WITHIN, time + CLOCKS_DIFFER, time):
                line["by_itself"] = act.get("thought", "")
        else:
            said = [row for row in heard if row[2]["situation"]["event"].get("who") in {None, names.called[account]}]
            moment = _closest(said, _bare(text), time - CLOCKS_DIFFER, time + HEARD_WITHIN, time)
            if moment and not (moment.get("reply") or {}).get("text"):
                line["silent_because"] = (moment.get("reply") or {}).get("reason") or "not told"
        found.append(line)
    return found


def with_codes(found: Sequence[dict[str, Any]], names: Names) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Replace the names of people by P1, P2 and so on, in order of their first message.

    Returns:
        The lines, and the key that tells who is who
    """
    order = list(dict.fromkeys(line["who"] for line in found if not line["is_plant"]))
    accounts = sorted(names.others, key=lambda one: (order.index(name) if (name := names.called[one]) in order else len(order), one))
    codes = {account: f"P{number}" for number, account in enumerate(accounts, 1)}
    code_of = {name.casefold(): codes[account] for account in accounts for name in names.others[account]}
    code_of |= {names.called[account].casefold(): codes[account] for account in accounts}  # these win: two people can show the same name
    pattern = re.compile(
        rf"(?<!\w)(?:{'|'.join(re.escape(name) for name in sorted(code_of, key=len, reverse=True)) or '(?!)'})(?!\w)", re.IGNORECASE,
    )

    def hidden(value: Any) -> Any:  # noqa: ANN401
        if isinstance(value, str):
            return pattern.sub(lambda match: code_of[match[0].casefold()], value)
        if isinstance(value, list):
            return [hidden(one) for one in value]
        return {key: hidden(one) for key, one in value.items()} if isinstance(value, dict) else value

    coded = [
        {**{key: hidden(value) for key, value in line.items()}, "who": line["who"] if line["is_plant"] else code_of[line["who"].casefold()]}
        for line in found
    ]
    return coded, {codes[account]: sorted({names.called[account], *names.others[account]}) for account in accounts}


def as_text(found: Sequence[dict[str, Any]]) -> str:
    """Write the talk so that a person can read it."""
    parts, day = ["# The talk on Discord\n"], ""
    for line in found:
        if line["time"][:10] != day:
            day = line["time"][:10]
            parts.append(f"\n## {day} (UTC)\n")
        marks = [f"answers {line['answers']}"] if line["answers"] else []
        marks += [f"{line['photos']} attached"] if line["photos"] else []
        marks += [f"{sign} {count}" for sign, count in line["reactions"].items()]
        beside = f" _({', '.join(marks)})_" if marks else ""
        parts.append(f"{line['number']}. {line['time'][11:16]} **{line['who']}**: {line['text']}{beside}")
        if inside := line.get("inside"):
            parts.append(f"   - felt: {inside['felt_in_words']}; wanted to: {', '.join(inside['wanted_to']) or 'nothing in particular'}")
        if "by_itself" in line:
            parts.append(f"   - by itself: {line['by_itself']}")
        if "silent_because" in line:
            parts.append(f"   - no answer: {line['silent_because']}")
    return "\n".join(parts) + "\n"


def save(folder: Path, found: Sequence[dict[str, Any]], key: Mapping[str, list[str]] | None = None) -> None:
    """Write `chat.md` to read and `chat.jsonl` to count with, and `who-is-who.json` when names became codes."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chat.md").write_text(as_text(found), encoding="utf-8")
    (folder / "chat.jsonl").write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in found), encoding="utf-8")
    if key is not None:
        (folder / "who-is-who.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _inside(moment: Mapping[str, Any]) -> dict[str, Any]:
    felt = Pad.model_validate(moment["feeling"])
    return {
        "felt": felt.model_dump(),
        "felt_in_words": feeling_in_words(felt),
        "wanted_to": list(moment.get("impulses", ())),
        "because": list(moment.get("reasons", ())),
    }


def _closest(
    rows: Iterable[tuple[datetime, str, dict[str, Any]]], text: str, start: datetime, end: datetime, time: datetime,
) -> dict[str, Any] | None:
    """Return the one that holds these words and is nearest in time. An answer can be sent in parts, and several messages heard as one."""
    fits = [row for row in rows if text and text in row[1] and start <= row[0] <= end]
    return min(fits, key=lambda row: abs(row[0] - time))[2] if fits else None


def _time(record: Mapping[str, Any]) -> datetime:
    return datetime.fromisoformat(record["time"])


def _bare(text: str) -> str:
    """Return only letters, digits and signs such as emoji, because spaces and marks can change on the way."""
    return re.sub(r"[\s_*~`>\\.,!?'\"\u2018\u2019\u201c\u201d-]+", "", text).casefold()


def _with_names(text: str, names: Names) -> str:
    text = re.sub(rf"<@!?{names.plant}>", "", text).strip()
    return re.sub(r"<@!?(\d+)>", lambda match: names.called.get(match[1], "somebody"), text)


def main(arguments: list[str] | None = None) -> int:
    """Save the talk, and return 0, or 1 when that was not possible."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/living.json"), help="the settings of the plant")
    parser.add_argument("--out", type=Path, required=True, help="the folder to write to")
    parser.add_argument("--codes", action="store_true", help="P1, P2 instead of names; who-is-who.json tells who they are")
    options = parser.parse_args(arguments)
    logger = get_component_logger(component="living", name="export")
    os.umask(0o077)  # what people wrote is not for other users of this computer
    try:
        config = LivingConfig.load(options.config)
        token = load_secret("DISCORD_TOKEN")
        if not (config.discord.channel_id and token):
            msg = "this needs `channel_id` under `discord` in the settings, and .secrets/discord_token"
            raise ConfigError(msg)
        rest = Rest(token, threading.Event())
        plant = str(rest.call("GET", "/users/@me")["id"])
        messages = read_channel(rest, config.discord.channel_id)
        known = dict(read_rows(config.home / f"{config.life_id}-counts.db", "SELECT account, name FROM people"))
        known |= {config.discord.owner_id: config.discord.owner_name} if config.discord.owner_id and config.discord.owner_name else {}
        known |= {plant: config.name} if config.name else {}
        names = names_of(messages, known, plant)
        moments, turns = (
            [json.loads(row[0]) for row in read_rows(config.life_file, f"SELECT data FROM {table} ORDER BY time")]
            for table in ("moments", "turns")
        )
        found, key = lines(messages, moments, turns, names), None
        if options.codes:
            found, key = with_codes(found, names)
        save(options.out, found, key)
    except (ConfigError, DiscordError, OSError, sqlite3.Error) as error:
        logger.error("nothing is saved: %s", error)  # noqa: TRY400 - the reason is enough
        return 1
    mine = [line for line in found if line["is_plant"]]
    logger.info(
        "%d messages, %d of the plant, %d of those with what it felt", len(found), len(mine), sum("inside" in line for line in mine),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
