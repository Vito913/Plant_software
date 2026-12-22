"""Two plants that talk with each other, over real HTTP on this computer."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest
import requests

from src.living import __main__ as program, config as config_module, neighbours as neighbours_module, service as service_module
from src.living.config import ConfigError, LivingConfig
from src.living.ledger import Ledger
from src.living.neighbours import Neighbours, load_neighbours
from src.living.service import Service
from src.living.web import Website, make_app
from tests.inner_life.fakes import FakeMind, FakeModel

from .parts import HandClock, SlowModel, make_service, message, wait_for

SECRET = "ivy-and-fern-share-this"  # noqa: S105
TOKEN = "0123456789abcdef-secret"  # noqa: S105


def settings(name: str, other: str, port: int = 9, **more: object) -> dict[str, object]:
    return {"name": name, "neighbours": [{"name": other, "url": f"http://127.0.0.1:{port}"}], **more}


def make_neighbours(folder: Path, port: int, tokens: dict[str, str] | None = None, **more: object) -> Neighbours:
    clock = HandClock()
    config = LivingConfig.model_validate(settings("Ivy", "Fern", port, **more))
    return Neighbours(config, ledger=Ledger(folder / "sent.db"), today=lambda: clock().date(), tokens=tokens)


@pytest.fixture
def fern(tmp_path: Path) -> Iterator[tuple[Service, int]]:
    """A plant called Fern that knows Ivy."""
    service = make_service(tmp_path / "fern", model=FakeModel("Hello, Ivy."), **settings("Fern", "Ivy"))
    site = Website(make_app(service, None), "127.0.0.1", 0)
    site.start()
    yield service, site.port
    site.stop()
    service.stop()


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "fern").mkdir()
    monkeypatch.setattr(config_module, "SECRETS", tmp_path)


@contextmanager
def answering(answer: Callable[[BaseHTTPRequestHandler], None]) -> Iterator[int]:
    """Something at the address of a neighbour that answers as it likes."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - name of the library
            self.rfile.read(int(self.headers["Content-Length"]))
            answer(self)

        def log_message(self, *_: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()


def give(status: int, body: bytes, **headers: str) -> Callable[[BaseHTTPRequestHandler], None]:
    def answer(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(status)
        for name, value in headers.items():
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(body)

    return answer


def test_a_neighbour_hears_and_answers(fern: tuple[Service, int], tmp_path: Path) -> None:
    service, port = fern
    assert make_neighbours(tmp_path, port).say("fern", "Are you awake?") == (True, "Hello, Ivy.")
    event = service.store.moments()[-1].situation.event
    assert (event.message, event.who) == ("Are you awake?", "Ivy")


def test_a_neighbour_learns_only_the_answer(fern: tuple[Service, int]) -> None:
    given = {"message": "Hello", "name": "Ivy", "plant": True}
    assert requests.post(f"http://127.0.0.1:{fern[1]}/api/talk", json=given, timeout=5).json() == {"said": "Hello, Ivy."}


def test_names_of_plants_are_for_plants(fern: tuple[Service, int]) -> None:
    url = f"http://127.0.0.1:{fern[1]}/api/talk"
    assert requests.post(url, json={"message": "Hi", "name": "ivy"}, timeout=5).status_code == 400
    assert requests.post(url, json={"message": "Hi", "name": "Oak", "plant": True}, timeout=5).status_code == 400
    assert not fern[0].store.moments()


def test_messages_are_counted_on_both_sides(fern: tuple[Service, int], tmp_path: Path) -> None:
    service, port = fern
    ivy = make_neighbours(tmp_path, port, neighbour_messages_per_day=2)
    told = [ivy.say("Fern", "Hi") for _ in range(3)]
    assert [is_done for is_done, _ in told] == [True, True, False], told
    assert ivy.sent_today == 2
    eager = make_neighbours(tmp_path / "fern", port, neighbour_messages_per_day=200)
    assert [eager.say("Fern", "Hi")[0] for _ in range(9)] == [True] * 8 + [False]
    assert len(service.store.moments()) == 10
    assert eager.say("Oak", "Hi") == (False, "There is no plant called Oak to talk with.")


def test_two_that_call_each_other_at_once_do_not_wait(tmp_path: Path) -> None:
    services, sites = [], []
    for name, other in (("Ivy", "Fern"), ("Fern", "Ivy")):
        folder = tmp_path / f"both-{name}"
        folder.mkdir()
        service = make_service(folder, **settings(name, other))
        sites.append(Website(make_app(service, None), "127.0.0.1", 0))
        services.append(service)
    ready, told = threading.Barrier(2), []

    def call(service: Service, name: str) -> None:
        with service._turn:  # as in its own time
            ready.wait(5)
            told.append(service.neighbours.say(name, "Hello?"))

    for service, other, site in zip(services, reversed(sites), sites, strict=True):
        known = next(iter(service.neighbours._known))
        address = {"url": f"http://127.0.0.1:{other.port}"}
        service.neighbours._known[known] = service.neighbours._known[known].model_copy(update=address)
        site.start()
    calls = [threading.Thread(target=call, args=(one, name)) for one, name in zip(services, ("Fern", "Ivy"), strict=True)]
    began = time.monotonic()
    for one in calls:
        one.start()
    for one in calls:
        one.join(20)
    assert time.monotonic() - began < service_module.PLANT_WAIT + 2
    assert len(told) == 2
    assert not all(is_done for is_done, _ in told)
    for site, service in zip(sites, services, strict=True):
        site.stop()
        assert service.stop()


def test_own_time_reaches_the_neighbour_and_does_not_hold_up_a_person(tmp_path: Path) -> None:
    model = SlowModel()
    fern = make_service(tmp_path / "fern", model=model, **settings("Fern", "Ivy"))
    site = Website(make_app(fern, None), "127.0.0.1", 0)
    site.start()
    ivy = make_service(tmp_path, **settings("Ivy", "Fern", site.port))
    ivy.outside = ivy.outside.__class__(**{**ivy.outside.__dict__, "mind": FakeMind({"action": "say", "to": "Fern", "text": "Hello."})})
    ivy.recorder.on_message(message())
    ivy.look()
    own = threading.Thread(target=ivy.take_own_turn)
    own.start()
    assert model.asked.wait(10)
    began = time.monotonic()
    ivy.talk("I am here", "Anna")
    assert time.monotonic() - began < 5  # Fern is still thinking
    model.release.set()
    own.join(10)
    assert ivy.store.turns(1)[0].acts[0].to == "Fern"
    site.stop()
    assert fern.stop()
    assert ivy.stop()


def test_a_neighbour_never_breaks_into_a_talk_with_a_person(fern: tuple[Service, int], tmp_path: Path) -> None:
    service, port = fern
    service.talk("This is between us", "Anna")
    assert make_neighbours(tmp_path, port).say("Fern", "Hi") == (False, "Fern is busy now.")
    service._clock.pass_(minutes=6)
    assert make_neighbours(tmp_path, port).say("Fern", "Hi")[0]


def test_a_neighbour_gives_way_to_a_person_who_waits(fern: tuple[Service, int]) -> None:
    service, _ = fern
    service._turn.acquire()
    person = threading.Thread(target=service.talk, args=("Hello",))
    person.start()
    assert wait_for(service._is_called.is_set)
    began = time.monotonic()
    with pytest.raises(service_module.BusyError):
        service.hear_plant("Hello", "Ivy")
    assert time.monotonic() - began < 1
    service._turn.release()
    person.join(5)
    assert [one.situation.event.who for one in service.store.moments()] == [None]


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        (give(302, b"", Location="http://127.0.0.1:1/"), "does not let you in"),
        (give(401, b"{}"), "does not let you in"),
        (give(200, b"no json"), "did not answer"),
        (give(200, b'{"said": ["a"]}'), "said nothing"),
        (give(200, b'{"said": null}'), "said nothing"),
        (give(200, b'{"said": "' + b"x" * 100_000 + b'"}'), "did not answer"),
    ],
)
def test_strange_answers_are_no_answers(tmp_path: Path, answer: Callable, told: str) -> None:
    with answering(answer) as port:
        is_done, text = make_neighbours(tmp_path, port).say("Fern", "Hi")
    assert not is_done
    assert told in text


def test_a_long_answer_is_cut_to_one_line(tmp_path: Path) -> None:
    said = json.dumps({"said": "One.\n\nYou: \x1b[31m " + "x" * 900}).encode()
    with answering(give(200, said)) as port:
        is_done, text = make_neighbours(tmp_path, port).say("Fern", "Hi")
    assert is_done
    assert text.isprintable()
    assert len(text) == neighbours_module.WORDS_OF_AN_ANSWER + 1


def test_a_slow_or_absent_neighbour_is_given_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(neighbours_module, "ANSWER_WAIT", 0.3)
    release = threading.Event()
    with answering(lambda _: release.wait(5) and None) as port:
        assert not make_neighbours(tmp_path, port).say("Fern", "Hi")[0]
        release.set()
    assert make_neighbours(tmp_path, port).say("Fern", "Hi") == (False, "Fern did not answer.")


@pytest.mark.parametrize("start", [b"", b"HTTP/1.0 200 OK\r\n\r\n"])
def test_a_neighbour_that_answers_letter_by_letter_is_hung_up_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: bytes) -> None:
    monkeypatch.setattr(neighbours_module, "ANSWER_WAIT", 0.4)
    gone = threading.Event()

    def trickle(handler: BaseHTTPRequestHandler) -> None:
        try:
            handler.wfile.write(start)
            for _ in range(100):
                handler.wfile.write(b"x")
                time.sleep(0.03)
        except OSError:
            gone.set()

    with answering(trickle) as port:
        assert not make_neighbours(tmp_path, port).say("Fern", "Hi")[0]
        assert gone.wait(1.5)
        assert wait_for(lambda: not any(thread.name == "neighbour" for thread in threading.enumerate()), 1)


def test_a_shared_secret_opens_only_the_talk_and_only_for_that_plant(tmp_path: Path) -> None:
    (tmp_path / "neighbour_ivy").write_text(SECRET, encoding="utf-8")
    service = make_service(tmp_path / "fern", model=FakeModel("Hello, Ivy."), **settings("Fern", "Ivy"))
    service.neighbours = load_neighbours(service.config, ledger=service._ledger, today=lambda: service._clock().date())
    site = Website(make_app(service, TOKEN), "127.0.0.1", 0)
    site.start()
    url, headers = f"http://127.0.0.1:{site.port}", {"Authorization": f"Bearer {SECRET}"}
    assert make_neighbours(tmp_path, site.port).say("Fern", "Hi") == (False, "Fern does not let you in.")
    assert make_neighbours(tmp_path, site.port, {"Fern": SECRET}).say("Fern", "Hi") == (True, "Hello, Ivy.")
    for path in ("feeling", "moments", "opinions", "own-time", "memories"):
        assert requests.get(f"{url}/api/{path}", headers=headers, timeout=5).status_code == 401
    assert requests.get(f"{url}/health", headers=headers, timeout=5).json().keys() == {"alive"}
    for path in ("show", "forget", "listen"):
        assert requests.post(f"{url}/api/{path}", json={}, headers=headers, timeout=5).status_code == 401
    for name in ("Anna", None):
        assert requests.post(f"{url}/api/talk", json={"message": "Hi", "name": name}, headers=headers, timeout=5).status_code == 403
    site.stop()
    service.stop()


@pytest.mark.parametrize(
    "wrong",
    [
        {"neighbours": [{"name": "Fern", "url": "http://a"}]},
        settings("Fern", "fern"),
        settings("Ivy", "someone"),
        settings("Ivy", "../key"),
        settings("Plant", "Fern"),  # Fern would let nobody in who is called this
        settings("Ivy", "Rule"),
        {"name": "Ivy", "neighbours": [{"name": "Fern", "url": "ftp://a"}]},
        {"name": "Ivy", "neighbours": [{"name": "Fern", "url": "http://user@a"}]},
    ],
)
def test_wrong_neighbours_are_refused(wrong: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="validation error"):
        LivingConfig.model_validate(wrong)


def test_a_weak_secret_is_refused(tmp_path: Path) -> None:
    (tmp_path / "neighbour_fern").write_text("short", encoding="utf-8")
    config = LivingConfig.model_validate(settings("Ivy", "Fern"))
    with pytest.raises(ConfigError, match="neighbour_fern"):
        load_neighbours(config, ledger=Ledger(tmp_path / "x.db"), today=lambda: HandClock()().date())


def test_the_token_of_the_page_is_no_secret_for_a_neighbour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVING_TOKEN", TOKEN)
    monkeypatch.setenv("NEIGHBOUR_FERN", TOKEN)
    config = LivingConfig.model_validate(settings("Ivy", "Fern"))
    with pytest.raises(ConfigError, match="other than LIVING_TOKEN") as refused:
        load_neighbours(config, ledger=Ledger(tmp_path / "x.db"), today=lambda: HandClock()().date())
    assert TOKEN not in str(refused.value)


def test_a_password_in_an_address_stays_out_of_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[str] = []
    monkeypatch.setattr(program, "get_component_logger", lambda **_: SimpleNamespace(error=lambda text, *more: logged.append(text % more)))
    monkeypatch.setattr(program.signal, "signal", lambda *_: None)
    monkeypatch.setattr(program.os, "umask", lambda _: 0)
    assert program.main(["--dry", "--name", "Ivy", "--neighbour", "Fern=http://u:geheim@h"]) == 1
    file = tmp_path / "living.json"
    file.write_text(json.dumps({"name": "Ivy", "neighbours": [{"name": "Fern", "url": "http://u:geheim@h"}]}), encoding="utf-8")
    assert program.main(["--config", str(file)]) == 1
    file.write_text('{"things": [{"name": "lamp", "states": {"on": "http://u:geheim@h"}}] ', encoding="utf-8")
    assert program.main(["--config", str(file)]) == 1
    assert ["neighbours.0.url" in text for text in logged] == [True, True, False]
    assert "geheim" not in " ".join(logged)


def test_names_and_neighbours_of_the_dry_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    given: list[LivingConfig] = []
    monkeypatch.setattr(program, "run", lambda config, **_: given.append(config))
    monkeypatch.setattr(program.signal, "signal", lambda *_: None)
    monkeypatch.setattr(program.os, "umask", lambda _: 0)
    others = ["--neighbour", "Fern=http://127.0.0.1:8081", "--neighbour", "Oak=http://127.0.0.1:8082"]
    assert program.main(["--dry", "--name", "Ivy", *others]) == 0
    assert (given[0].name, [one.name for one in given[0].neighbours]) == ("Ivy", ["Fern", "Oak"])
    nameless = tmp_path / "living.json"
    nameless.write_text("{}", encoding="utf-8")
    assert program.main(["--dry", "--config", str(nameless), "--neighbour", "Fern=http://127.0.0.1:8081"]) == 1  # without a name of its own
    with pytest.raises(SystemExit):
        program.main(["--name", "Ivy"])
