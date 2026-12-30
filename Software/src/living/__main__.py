"""Starts the living service: `python -m src.living`.

`--home` lives the same life in a simulated room while there is no board; `--dry` tries out a life that is thrown away.
"""

import argparse
from collections.abc import Callable
import contextlib
from dataclasses import replace
from datetime import date
import logging
import os
from pathlib import Path
import signal
import sqlite3
import sys
import tempfile
import threading
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from src.inner_life.config import EASYGOING, Comfort, Switches
from src.inner_life.moment import Life
from src.inner_life.store import LocalEmbedder, SqliteStore, StoreError
from src.utils import get_time
from src.utils.logging_config import get_component_logger

from .board import Board, Source
from .config import ConfigError, LivingConfig, load_secret, load_token
from .discord import Discord
from .ledger import Ledger
from .neighbours import load_neighbours
from .outside import TEXT_MODEL, connect, downloaded_embedder, has_voice
from .recorder import Recorder
from .service import LifeLock, Service
from .web import Website, make_app
from .world import Home, SimulatedRoom

if TYPE_CHECKING:
    from .dry import FastClock
    from .home import HomeRoom


def run(config: LivingConfig, *, stop: threading.Event, dry: argparse.Namespace | None = None, is_home: bool = False) -> None:
    """Live until `stop` is set; `is_home` is for a real life in a simulated room.

    Raises:
        ConfigError: Something in the settings makes a start impossible
        StoreError: The life cannot be opened
    """
    logger = get_component_logger(component="living", name="main", level=logging.INFO)
    token = load_token(config.http)
    comfort = Comfort.from_plant_config(config.plant_config)
    zone, stopping = ZoneInfo(comfort.timezone), threading.Event()
    with LifeLock(config.life_file):
        store = SqliteStore(config.life_file, config.life_id)
        ledger = Ledger(config.home / f"{config.life_id}-counts.db")
        clock, source_for, room = _dry_parts(dry) if dry else (get_time, None, None)
        # A simulated life pays from the same purse as the real one, by the real date
        purse = _purse_of_the_real_life(dry.real_counts) if dry and has_voice(config.paid.claude) else ledger

        def today() -> date:
            return get_time().astimezone(zone).date()

        outside = connect(config, ledger=purse, today=today, stopping=stopping)
        if dry:
            outside = replace(outside, embedder=downloaded_embedder(dry.text_model), judge_reason="the dry mode does not ask Jev")
            if outside.model_reason is None:
                from .dry import KeptForTalks  # noqa: PLC0415 - the real plant needs no simulator

                outside = replace(outside, model=KeptForTalks(outside.model, clock))
        if outside.model_reason is None:
            logger.warning("what people say to the plant is sent to Claude, at Anthropic (%s)", outside.model.name)
        recorder = Recorder(store, ledger, plant_id=config.plant_id, clock=clock)
        house = _home_of(config, store, comfort) if is_home else None
        if house:
            from .home import HomeBoard  # noqa: PLC0415

            source: Source = HomeBoard(house, recorder)
        else:
            source = source_for(recorder) if source_for else Board(recorder, config.mqtt, plant_id=config.plant_id, login=_mqtt_login())
        life = Life(
            store,
            judge=outside.judge,
            model=outside.model,
            embedder=outside.embedder,
            listener=outside.listener,
            comfort=comfort,
            switches=Switches(judge="rules" if outside.judge_reason else "jev", talking=True, impulses=True, own_mind=True, hides=True),
            settings=EASYGOING,
            name=config.name,
            neighbours=tuple(one.name for one in config.neighbours),
            has_caretaker=is_home,
            gets_bored=True,
        )
        world = house or room or Home(config.things, ledger, clock, today)
        service = Service(
            life, store, recorder, source, outside, ledger, config=config, clock=clock, stopping=stopping, world=world,
            pace=clock if dry else None,
            neighbours=load_neighbours(config, ledger=ledger, today=today), water=house, simulation=house,
        )
        website = Website(make_app(service, token), config.http.host, config.http.port)
        bot = Discord(service, ledger, load_secret("DISCORD_TOKEN")) if config.discord.on else None
        if isinstance(outside.embedder, LocalEmbedder):
            outside.embedder.load_ahead()
        service.start()
        website.start()
        if bot:
            bot.start()
        logger.info("open http://%s:%d%s", config.http.host, website.port, " and give the token" if token else "")
        stop.wait()
        logger.info("stopping")
        website.stop()
        if bot:
            bot.stop()
        service.stop()
        if purse is not ledger:
            purse.close()


def _home_of(config: LivingConfig, store: SqliteStore, comfort: Comfort) -> "HomeRoom":
    from .home import HomeRoom  # noqa: PLC0415 - the real plant needs no simulator

    path = config.home / f"{config.life_id}-room.json"
    return HomeRoom(path, get_time, comfort=comfort, plant_id=config.plant_id, last=store.latest(get_time()))


type SourceMaker = Callable[[Recorder], Source]


def _dry_parts(options: argparse.Namespace) -> tuple["FastClock", SourceMaker, SimulatedRoom]:
    from src.lab.simulator import Hands  # noqa: PLC0415

    from .dry import FastClock, SimulatedBoard, load_scenario  # noqa: PLC0415 - the real plant needs no simulator

    scenario = load_scenario(options.scenario, options.step)
    clock = FastClock(scenario.starts_at, scenario.ends_at, options.speed, real=get_time)
    hands = Hands()

    def make_board(recorder: Recorder) -> Source:
        return SimulatedBoard(scenario, options.seed, clock=clock, recorder=recorder, hands=hands)

    return clock, make_board, SimulatedRoom(hands, clock)


def _purse_of_the_real_life(path: Path) -> Ledger:
    path.parent.mkdir(parents=True, exist_ok=True)
    return Ledger(path)


def _mqtt_login() -> tuple[str, str] | None:
    user, password = load_secret("MQTT_USERNAME"), load_secret("MQTT_PASSWORD")
    return (user, password or "") if user else None


def _options(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src.living", description="Keeps one plant's inner life going.")
    parser.add_argument("--config", type=Path, default=Path("configs/living.json"))
    parser.add_argument("--folder", type=Path, help="where the life is kept, instead of the folder in the settings")
    parser.add_argument("--host", help="address to serve the page on, instead of the one in the settings")
    parser.add_argument("--port", type=int, help="port of the page, instead of the one in the settings")
    parser.add_argument("--dry", action="store_true", help="try it with a simulated plant, without board and broker")
    parser.add_argument("--home", action="store_true", help="live the real life in a simulated room, without board and broker")
    dry = parser.add_argument_group("only with --dry")
    dry.add_argument("--scenario", default="bad_week", help="a file in configs/scenarios")
    dry.add_argument("--speed", type=float, default=600.0, help="simulated seconds in a real second")
    dry.add_argument("--step", type=float, default=60.0, help="simulated seconds between two messages")
    dry.add_argument("--seed", type=int, default=1)
    dry.add_argument("--name", help="what the plant is called")
    dry.add_argument(
        "--neighbour", action="append", default=[], metavar="NAME=URL", help="another plant to talk with, such as Fern=http://127.0.0.1:8081",
    )
    dry.add_argument("--discord", action="store_true", help="also talk with the owner on Discord, as the settings say")
    options = parser.parse_args(arguments)
    if not options.dry and (options.name or options.neighbour or options.discord):
        parser.error("--name, --neighbour and --discord are for --dry; the real plant has them in its settings")
    if options.dry and options.home:
        parser.error("--home lives the real life and --dry throws one away; choose one")
    if options.dry and not (1 <= options.speed <= 10_000 and 10 <= options.step <= 3600):
        parser.error("--speed must be 1 to 10000, --step 10 to 3600")
    return options


def main(arguments: list[str] | None = None) -> int:
    """Start, and return 0 after a clean end or 1 when it could not start."""
    options = _options(arguments)
    stop = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stop.set())
    os.umask(0o077)  # what people tell the plant is not for other users of this computer
    with contextlib.ExitStack() as after:
        try:
            config = LivingConfig.load(options.config)
            http = {name: value for name in ("host", "port") if (value := getattr(options, name)) is not None}
            changes: dict[str, object] = {"http": {**config.http.model_dump(), **http}}
            if options.dry:
                options.text_model = config.home / TEXT_MODEL  # used when the real plant already fetched it
                options.real_counts = config.home / f"{config.life_id}-counts.db"
                changes["paid"] = {"claude": config.paid.claude.model_dump()}
                changes |= {"life_id": "dry", "backup_folder": None, "tick_seconds": options.step / options.speed}
                pairs = [one.partition("=") for one in options.neighbour]  # never those of the real plant
                changes |= {"name": options.name or config.name, "neighbours": [{"name": name, "url": url} for name, _, url in pairs]}
                changes["discord"] = {**config.discord.model_dump(), "on": True} if options.discord else {}
                changes |= {"plant_id": 1, "folder": options.folder or after.enter_context(tempfile.TemporaryDirectory(prefix="plant-"))}
            elif options.folder:
                changes["folder"] = options.folder
            config = LivingConfig.model_validate({**config.model_dump(), **changes})
            run(config, stop=stop, dry=options if options.dry else None, is_home=options.home)
        except (ConfigError, StoreError, ValueError, OSError, sqlite3.Error) as error:
            get_component_logger(component="living", name="main").error("cannot start: %s", error)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
