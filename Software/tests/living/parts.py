"""Stand-ins for the living service: a clock that is set by hand, a source without a board, a small broker."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta
import json
from pathlib import Path
import socket
import threading
import time

import anthropic
import httpx2
import pytest

from src.inner_life.config import Comfort, Switches
from src.inner_life.judges import RulesJudge
from src.inner_life.moment import Life
from src.inner_life.store import SqliteStore
from src.living.config import LivingConfig
from src.living.ledger import Ledger
from src.living.outside import Outside
from src.living.recorder import Recorder
from src.living.service import Service
from tests.inner_life.fakes import NOON, FakeModel, WordEmbedder

MESSAGE = {
    "light_lux": 1000,
    "light_rgb": {"red": 300, "green": 300, "blue": 300, "clear": 900},
    "color_temperature": 5000,
    "dominant_color": "White",
    "light_status": "Low Light",
    "soil_moisture": 35,
    "temperature": 22,
    "humidity": 55,
    "plant_id": 1,
}


def message(**changes: object) -> bytes:
    """What the real board sends, changed by key."""
    return json.dumps({**MESSAGE, **changes}).encode()


class HandClock:
    """Stands still until it is moved."""

    def __init__(self, now: datetime = NOON) -> None:
        self.time = now

    def __call__(self) -> datetime:
        return self.time

    def pass_(self, **span: float) -> None:
        self.time += timedelta(**span)


class NoBoard:
    """A source that sends nothing by itself."""

    state = "connected"

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class SlowModel(FakeModel):
    """Thinks until it is released."""

    def __init__(self) -> None:
        super().__init__("Here I am.")
        self.asked = threading.Event()
        self.release = threading.Event()

    def write(self, *args: object, **options: object) -> object:
        self.asked.set()
        self.release.wait(20)
        return super().write(*args, **options)


def make_service(folder: Path, clock: Callable[[], datetime] | None = None, *, model: object = None, **changes: object) -> Service:
    """A whole service on fakes, not started."""
    config = LivingConfig.model_validate({"folder": folder, "tick_seconds": 0.02, **changes})
    clock = clock or HandClock()
    store = SqliteStore(config.life_file, config.life_id)
    ledger = Ledger(folder / "counts.db")
    outside = Outside(RulesJudge(), model or FakeModel(), WordEmbedder(), "rules only", None, {})
    life = Life(
        store,
        judge=outside.judge,
        model=outside.model,
        embedder=outside.embedder,
        comfort=Comfort.from_plant_config(),
        switches=Switches(judge="rules"),
        name=config.name,
        neighbours=tuple(one.name for one in config.neighbours),
    )
    recorder = Recorder(store, ledger, plant_id=1, clock=clock)
    return Service(life, store, recorder, NoBoard(), outside, ledger, config=config, clock=clock, stopping=threading.Event())


def wait_for(is_so: Callable[[], bool], seconds: float = 8.0) -> bool:
    """Wait until something is so; False when that takes too long."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if is_so():
            return True
        time.sleep(0.01)
    return is_so()


class TinyBroker:
    """Speaks just enough MQTT 3.1.1 to one client: accepts it, notes what it does, and sends it messages."""

    def __init__(self, port: int = 0) -> None:
        self._listener = socket.create_server(("127.0.0.1", port))
        self.port = self._listener.getsockname()[1]
        self.connections = 0
        self.subscribed = threading.Event()
        self.pings = 0
        self.published: list[tuple[str, bytes]] = []
        self._client: socket.socket | None = None
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                self._client, _ = self._listener.accept()
            except OSError:
                return
            self.connections += 1
            with suppress(OSError):
                self._talk(self._client)
            self.subscribed.clear()

    def _talk(self, client: socket.socket) -> None:
        stream = client.makefile("rb")
        while head := stream.read(1):
            size, shift = 0, 0
            while True:
                byte = stream.read(1)[0]
                size |= (byte & 127) << shift
                shift += 7
                if byte < 128:
                    break
            body, kind = stream.read(size), head[0] >> 4
            if kind == 1:
                client.sendall(b"\x20\x02\x00\x00")
            elif kind == 8:
                client.sendall(b"\x90\x05" + body[:2] + b"\x00\x00\x00")
                self.subscribed.set()
            elif kind == 12:
                self.pings += 1
                client.sendall(b"\xd0\x00")
            elif kind == 3:
                end = 2 + int.from_bytes(body[:2])
                self.published.append((body[2:end].decode(), body[end + 2 :]))
                client.sendall(b"\x40\x02" + body[end : end + 2])
            elif kind == 14:
                return

    def send(self, topic: bytes, payload: bytes, *, retained: bool = False) -> None:
        body, size = len(topic).to_bytes(2) + topic + payload, b""
        left = len(body)
        while True:
            left, byte = left >> 7, left & 127
            size += bytes([byte | (128 if left else 0)])
            if not left:
                break
        assert self._client
        self._client.sendall(bytes([0x31 if retained else 0x30]) + size + body)

    def drop(self) -> None:
        """Lose the connection."""
        assert self._client
        self._client.shutdown(socket.SHUT_RDWR)
        self._client.close()

    def close(self) -> None:
        self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        if self._client:
            with suppress(OSError):
                self.drop()


@contextmanager
def broker(port: int = 0) -> Iterator[TinyBroker]:
    """A broker for the time of a test."""
    one = TinyBroker(port)
    try:
        yield one
    finally:
        one.close()


def answer_as_claude(monkeypatch: pytest.MonkeyPatch, text: str | None) -> list[httpx2.Request]:
    """Catch every request to Claude before it leaves this computer; answer with this text, or with an error when it is None."""
    sent: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if text is None:
            return httpx2.Response(500, headers={"retry-after-ms": "1"})
        words = {"type": "text", "text": json.dumps({"words": text})}
        body = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": [words]}
        return httpx2.Response(200, json=body | {"stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}})

    make = anthropic.DefaultHttpxClient
    monkeypatch.setattr(anthropic, "DefaultHttpxClient", lambda **options: make(**options, transport=httpx2.MockTransport(handle)))
    return sent
