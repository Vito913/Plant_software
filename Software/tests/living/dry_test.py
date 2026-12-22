"""The dry mode: time that slows down for a talk, and a paid voice that only answers people."""

from datetime import timedelta
import json
from pathlib import Path
import socket
import threading
from zoneinfo import ZoneInfo

import pytest
import requests

from src.inner_life.config import Comfort
from src.inner_life.ports import ServiceError
from src.living import __main__ as program, service as service_module
from src.living.config import LivingConfig
from src.living.dry import TALK_REST, FastClock, KeptForTalks
from src.living.ledger import Ledger
from tests.inner_life.fakes import NOON, FakeModel

from .parts import HandClock, SlowModel, answer_as_claude, make_service, wait_for

END = NOON + timedelta(days=30)


def make_clock(end: object = END) -> tuple[HandClock, FastClock]:
    real = HandClock()
    return real, FastClock(NOON, end, 600, real=real)


def test_time_runs_at_real_speed_while_somebody_talks_and_then_fast_again() -> None:
    real, clock = make_clock()
    real.pass_(seconds=10)
    assert clock() == NOON + timedelta(minutes=100)
    clock.slow_down()
    assert (clock.speed, clock.seconds_slow) == (1, TALK_REST)
    real.pass_(seconds=60)
    clock.slow_down()  # another word
    real.pass_(seconds=60)
    assert clock() == NOON + timedelta(minutes=102)
    real.pass_(seconds=TALK_REST - 60 + 1)  # one second beyond the pause
    assert clock() == NOON + timedelta(minutes=102, seconds=TALK_REST - 60 + 600)
    assert clock.speed == 600


def test_time_never_goes_back_nor_beyond_the_end() -> None:
    real, clock = make_clock(NOON + timedelta(minutes=5))
    seen = [clock()]
    for seconds in (0.1, -3, 2, 1, 50):
        real.pass_(seconds=seconds)
        clock.slow_down()
        seen.append(clock())
    assert seen == sorted(seen)
    assert seen[-1] <= NOON + timedelta(minutes=5)


def test_ten_seconds_of_typing_are_ten_seconds_for_the_plant(tmp_path: Path) -> None:
    real, clock = make_clock()
    service = make_service(tmp_path, clock, model=FakeModel("Well."))
    service.pace = clock
    service.listen()
    for words in ("heya, how we feling?", "what do you mean by that", "why"):
        real.pass_(seconds=10)
        service.talk(words)
    first, *_, last = service.store.moments()
    assert last.time - first.time == timedelta(seconds=20)
    assert '- The person: "what do you mean by that"' in service.outside.model.prompts[-1][1]
    assert service.health()["pace"] == {"speed": 1, "usual_speed": 600, "seconds_slow": round(TALK_REST)}
    service.stop()


def test_a_slow_answer_does_not_use_up_the_pause(tmp_path: Path) -> None:
    real, clock = make_clock()

    class Thinking(SlowModel):
        def write(self, *args: object, **options: object) -> object:
            real.pass_(seconds=TALK_REST - 1)
            self.release.set()
            return super().write(*args, **options)

    service = make_service(tmp_path, clock, model=Thinking())
    service.pace = clock
    service.talk("hello")
    assert clock.seconds_slow == TALK_REST
    service.stop()


def test_the_paid_voice_of_a_simulated_life_only_answers_people(tmp_path: Path) -> None:
    _, clock = make_clock()
    model = FakeModel("Here.")
    voice = KeptForTalks(model, clock)
    clock.slow_down()  # somebody types, but has said nothing
    with pytest.raises(ServiceError):
        voice.write("system", "prompt")
    assert not model.prompts
    service = make_service(tmp_path, clock, model=voice)
    service.pace = clock
    assert service.talk("hello").reply.text == "Here."
    assert service_module.KEPT_FOR_TALKS not in str(service.health()["problems"])
    service.stop()


def test_a_simulated_life_with_a_key_pays_from_the_purse_of_the_real_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = answer_as_claude(monkeypatch, "I am here.")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("LIVING_TOKEN", raising=False)
    counts = tmp_path / "real" / "plant-counts.db"
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    options = program._options(["--dry"])
    options.text_model, options.real_counts = tmp_path / "no-model", counts
    paid = {"claude": {"on": True, "calls_per_day": 5}}
    settings = {"life_id": "dry", "folder": tmp_path / "dry", "http": {"port": port}, "tick_seconds": 0.1, "paid": paid}
    config = LivingConfig.model_validate(settings)
    stop, url = threading.Event(), f"http://127.0.0.1:{port}"
    running = threading.Thread(target=program.run, args=(config,), kwargs={"stop": stop, "dry": options})
    running.start()

    def is_up() -> bool:
        try:
            return requests.get(f"{url}/health", timeout=5).json()["readings"]["stored"] > 20
        except requests.ConnectionError:
            return False

    try:
        assert wait_for(is_up, 20)
        assert not asked  # nothing is paid while nobody talks
        said = [requests.post(f"{url}/api/talk", json={"message": word}, timeout=20).json() for word in ("hello", "why", "and?")]
        health = requests.get(f"{url}/health", timeout=5).json()
    finally:
        stop.set()
        running.join(20)
    assert [one["said"] for one in said] == ["I am here.", "I am here.", None]
    told = [json.loads(one.content)["messages"][0]["content"] for one in asked]
    answers = [one for one in told if "What happened:" in one]
    assert len(answers) == 1  # the first moment of a night also writes down the day
    assert sum("Nothing was said before it." in one for one in told) == 1  # each message is first listened to
    assert "limit of 5 calls" in said[2]["why_silent"]
    assert said[2]["no_voice"] is None  # it has one, but not today
    assert health["paid_calls_today"] == {"claude": {"used": 5, "limit": 5}}
    zone = ZoneInfo(Comfort.from_plant_config(config.plant_config).timezone)  # the day of the plant, not of this computer
    assert Ledger(counts).spent("claude", program.get_time().astimezone(zone).date()) == 5


def test_the_real_plant_has_no_pace(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    service.listen()
    assert service.health()["pace"] is None
    service.stop()
