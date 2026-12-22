"""The real program in a process of its own: it starts, refuses a twin, ends on SIGTERM and continues the same life."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess  # noqa: S404
import sys
import time

import requests

from src.inner_life.store import SqliteStore

from .parts import TinyBroker, broker, message, wait_for


def settings(folder: Path, port: int) -> Path:
    path = folder / "living.json"
    path.write_text(json.dumps({"folder": str(folder), "mqtt": {"port": port}, "http": {"port": 0}, "text_model": False}), encoding="utf-8")
    return path


@contextmanager
def program(*arguments: str) -> Iterator[tuple[subprocess.Popen[str], Path]]:
    log = Path(arguments[1]).with_name(f"{time.monotonic_ns()}.log")
    environment = {key: value for key, value in os.environ.items() if key not in {"LIVING_TOKEN", "ANTHROPIC_API_KEY", "TYPESAFE_API_KEY"}}
    with log.open("w", encoding="utf-8") as out:
        command = [sys.executable, "-m", "src.living", *arguments]
        process = subprocess.Popen(command, stdout=out, stderr=out, text=True, env=environment)  # noqa: S603
    try:
        yield process, log
    finally:
        process.kill()
        process.wait()


def address(log: Path) -> str:
    assert wait_for(lambda: "open http" in log.read_text(encoding="utf-8"), 20), log.read_text(encoding="utf-8")
    return re.search(r"open (http://\S+)", log.read_text(encoding="utf-8"))[1]


def live_once(config: Path, hub: TinyBroker, text: str, how: signal.Signals) -> int:
    with program("--config", str(config)) as (process, log):
        url = address(log)
        assert hub.subscribed.wait(10)
        hub.send(b"sensors", message())
        hub.send(b"shock", b"shock")
        assert wait_for(lambda: requests.get(f"{url}/health", timeout=5).json()["readings"]["waiting_taps"] == 1)
        answer = requests.post(f"{url}/api/talk", json={"message": text}, timeout=10).json()
        assert answer["said"] is None
        assert "claude is off" in answer["why_silent"]
        process.send_signal(how)
        return process.wait(15)


def test_a_life_goes_on_over_a_clean_end_and_a_crash(tmp_path: Path) -> None:
    with broker() as hub:
        config = settings(tmp_path, hub.port)
        assert live_once(config, hub, "One", signal.SIGTERM) == 0
        assert wait_for(lambda: not hub.subscribed.is_set())
        assert live_once(config, hub, "Two", signal.SIGKILL) == -signal.SIGKILL
        with program("--config", str(config)) as (process, log), SqliteStore(tmp_path / "plant.db", "plant") as store:
            url = address(log)
            heard = [one.situation.event.message for one in store.moments()]
            assert [text for text in heard if text] == ["One", "Two"]
            assert requests.get(f"{url}/health", timeout=5).json()["readings"]["waiting_taps"] == 1
            twin = subprocess.run(  # noqa: S603
                [sys.executable, "-m", "src.living", "--config", str(config)], capture_output=True, text=True, timeout=20, check=False,
            )
            assert twin.returncode == 1
            assert "already being lived" in twin.stdout
            process.terminate()
            assert process.wait(15) == 0


def test_the_dry_mode_lives_fast_and_leaves_nothing(tmp_path: Path) -> None:
    config = settings(tmp_path, 1)
    names = ("--name", "Ivy", "--neighbour", "Fern=http://127.0.0.1:1")
    with program("--config", str(config), "--dry", "--speed", "6000", *names) as (process, log):
        url = address(log)
        assert wait_for(lambda: requests.get(f"{url}/health", timeout=5).json()["readings"]["stored"] > 100, 20)
        answer = requests.post(f"{url}/api/talk", json={"message": "Hello"}, timeout=5).json()
        assert answer["said"] is None  # it does not pretend
        assert answer["because"]
        assert '"on": true' in answer["no_voice"]
        health = requests.get(f"{url}/health", timeout=5).json()
        assert (health["pace"]["speed"], health["pace"]["usual_speed"]) == (1, 6000)
        assert (health["life"], health["last_error"], health["broker"]) == ("dry", None, "connected")
        assert (health["name"], health["neighbours"]["names"]) == ("Ivy", ["Fern"])
        heard = requests.post(f"{url}/api/talk", json={"message": "Hello", "name": "Fern", "plant": True}, timeout=5)
        assert heard.status_code == 503  # a person spoke a moment ago
        process.terminate()
        assert process.wait(15) == 0
    assert not (tmp_path / "plant.db").exists()
    assert not (tmp_path / "dry.db").exists()
    assert not (tmp_path / "plant-counts.db").exists()


def test_it_does_not_start_open_to_others_without_a_token(tmp_path: Path) -> None:
    with program("--config", str(settings(tmp_path, 1)), "--host", "0.0.0.0") as (process, log):
        assert process.wait(20) == 1
        assert "LIVING_TOKEN" in log.read_text(encoding="utf-8")


def test_a_life_at_home_goes_on_with_the_real_board(tmp_path: Path) -> None:
    with broker() as hub:
        config = settings(tmp_path, hub.port)
        with program("--config", str(config), "--home") as (process, log):
            url = address(log)
            assert wait_for(lambda: requests.get(f"{url}/health", timeout=5).json()["readings"]["stored"] == 1)
            health = requests.get(f"{url}/health", timeout=5).json()
            assert (health["life"], health["pace"], health["can_water"], health["broker"]) == ("plant", None, True, "connected")
            assert requests.post(f"{url}/api/water", json={"name": "Anna"}, timeout=10).json()["happened"] == ["Anna watered you."]
            twin = subprocess.run(  # noqa: S603
                [sys.executable, "-m", "src.living", "--config", str(config)], capture_output=True, text=True, timeout=20, check=False,
            )
            assert "already being lived" in twin.stdout
            assert not hub.connections
            process.terminate()
            assert process.wait(15) == 0
        assert (tmp_path / "plant-room.json").is_file()
        assert (tmp_path / "plant-counts.db").is_file()
        assert list((tmp_path / "backups").glob("plant-*.db"))
        assert live_once(config, hub, "Two", signal.SIGTERM) == 0
    with SqliteStore(tmp_path / "plant.db", "plant") as store:
        told = [one.situation.event.message or one.situation.event.facts[0].text for one in store.moments()]
    assert told.index("Anna watered you.") < told.index("Two")
