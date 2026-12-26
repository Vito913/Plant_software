"""The page and its JSON, over real HTTP."""

from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
import threading
from typing import Any

import pytest
import requests

from src.inner_life.opinions import trust_in
from src.inner_life.types import Character, Influence, Known, LifeState, Need, Opinion
from src.living import service as service_module, views
from src.living.config import LivingConfig
from src.living.outside import connect
from src.living.service import Service
from src.living.web import Website, make_app, make_trials_app
from src.trials import show
from src.trials.record import Writer
from tests.trials.record_test import make_about, make_said

from .parts import SlowModel, make_service, message

TOKEN = "0123456789abcdef-secret"  # noqa: S105
EVIL = "<script>alert(1)</script>"


class Site:
    def __init__(self, service: Service, token: str | None = None) -> None:
        self.service = service
        self.site = Website(make_app(service, token), "127.0.0.1", 0)
        self.site.start()
        self.url = f"http://127.0.0.1:{self.site.port}"

    def get(self, path: str, **options: object) -> requests.Response:
        return requests.get(self.url + path, timeout=5, **options)

    def talk(self, text: object, **options: object) -> requests.Response:
        return requests.post(f"{self.url}/api/talk", json={"message": text}, timeout=5, **options)


@pytest.fixture
def site(tmp_path: Path) -> Iterator[Site]:
    service = make_service(tmp_path)
    service.start()
    one = Site(service)
    yield one
    one.site.stop()
    service.stop()


def test_everything_answers_before_the_first_reading(site: Site) -> None:
    pages = ("/", "/page/page.js", "/page/page.css", "/health")
    for path in (*pages, "/api/feeling", "/api/character", "/api/body", "/api/moments", "/api/memories", "/api/overview"):
        answer = site.get(path)
        assert answer.status_code == 200, path
        assert "default-src 'none'" in answer.headers["Content-Security-Policy"]
        assert answer.headers["Cache-Control"] == "no-store"


def test_talking_feeling_and_why(site: Site) -> None:
    site.service.recorder.on_message(message(soil_moisture=3))
    assert site.service.look()
    said = site.talk(f"Are you thirsty? {EVIL}")
    assert said.status_code == 200
    assert said.headers["Content-Type"] == "application/json"
    moment = said.json()
    assert moment["said"] == "I notice it."
    assert moment["heard"].endswith(EVIL)
    feeling = site.get("/api/feeling").json()
    assert feeling["feeling"]["pleasure"] < 0
    assert "the need for water is hardly met: too little" in feeling["because"]
    assert next(need for need in site.get("/api/body").json()["needs"] if need["name"] == "water")["is_unmet"]
    recent = site.get("/api/moments?limit=1").json()["moments"]
    assert [one["id"] for one in recent] == [moment["id"]]
    why = site.get("/api/why", params={"moment": moment["id"]}).json()
    assert [step["title"] for step in why["steps"]][:3] == ["What happened", "What the body told", "Gut feeling"]
    assert site.get("/health").json()["readings"]["stored"] == 1
    assert site.get("/health").json()["message_limit"] == 1000


def test_a_plant_without_a_voice_says_so_and_shows_its_reasons(site: Site) -> None:
    outside = connect(LivingConfig(), ledger=site.service._ledger, today=date.today, stopping=threading.Event())
    site.service.outside, site.service.life._model = outside, outside.model
    site.service.recorder.on_message(message(soil_moisture=3))
    answer = site.talk("why?").json()
    assert answer["said"] is None
    assert answer["no_voice"].startswith("It has no voice yet")
    assert "The soil is too dry." in answer["because"]
    assert site.get("/health").json()["model"]["how_to_speak"] == answer["no_voice"]


def test_typing_is_told_as_json_only(site: Site) -> None:
    assert requests.post(f"{site.url}/api/listen", json={}, timeout=5).json() == {"ok": True}
    assert requests.post(f"{site.url}/api/listen", data={"a": "b"}, timeout=5).status_code == 415


@pytest.mark.parametrize("text", ["", "   ", "x" * 1001, None, 5, ["a"]])
def test_messages_that_are_no_words_are_refused(site: Site, text: object) -> None:
    assert site.talk(text).status_code == 400
    assert not [one for one in site.service.store.moments() if one.situation.event.message]


def test_wrong_requests_get_an_error_and_never_a_trace(site: Site) -> None:
    assert site.get("/api/why?moment=../../etc/passwd").status_code == 404
    assert site.get("/api/why", params={"moment": "9999-99-99T00:00+00:00-chat"}).status_code == 404
    assert site.get("/api/why").status_code == 404
    assert site.get("/page/..%2f..%2fconfig.py").status_code == 404
    assert site.get("/api/moments?limit=-1").status_code == 400
    assert site.get("/api/talk").status_code == 405
    assert requests.post(f"{site.url}/api/talk", data={"message": "hello"}, timeout=5).status_code == 415  # as a form of another site
    assert requests.post(f"{site.url}/api/talk", data="{", headers={"Content-Type": "application/json"}, timeout=5).status_code == 400
    assert site.talk("x" * 70_000).status_code == 413


def test_half_a_character_is_refused_before_anything_is_paid(site: Site) -> None:
    assert site.talk("a broken \ud83d smile").status_code == 400
    assert not site.service.outside.model.prompts
    assert site.talk("a whole \U0001f600 smile").status_code == 200


def test_a_request_nested_too_deeply_is_the_senders_mistake(site: Site) -> None:
    headers = {"Content-Type": "application/json"}
    for path in ("talk", "listen", "forget", "show"):
        assert requests.post(f"{site.url}/api/{path}", data="[" * 60_000, headers=headers, timeout=5).status_code == 400, path
    assert site.service.last_error is None


def test_another_name_for_this_computer_is_refused(site: Site) -> None:
    for host in ("evil.example", "evil.example:80", "[", ""):
        assert site.get("/api/feeling", headers={"Host": host}).status_code in {400, 403}, host
    assert site.get("/api/feeling", headers={"Host": "localhost:9"}).status_code == 200
    for host in ("127.0.0.2:8080", "[::1]:8080"):
        assert site.get("/api/feeling", headers={"Host": host}).status_code == 200, host
    for host in ("192.168.1.20", "127.0.0.2.evil.example"):
        assert site.get("/api/feeling", headers={"Host": host}).status_code == 403, host


def test_a_token_protects_all_but_the_empty_page(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    service = make_service(tmp_path)
    service.start()
    site = Site(service, TOKEN)
    good = {"Authorization": f"Bearer {TOKEN}"}
    for path in ("/api/feeling", "/api/character", "/api/body", "/api/moments", "/api/memories", "/api/overview", "/api/why?moment=x"):
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}, {"Authorization": "Bearer \xe9"}):
            assert site.get(path, headers=headers).status_code == 401
        assert site.get(path, headers=good).status_code != 401
    assert site.talk("Hello").status_code == 401
    assert site.talk("Hello", headers={**good, "Host": "plant.local"}).status_code == 200
    assert site.get("/").status_code == 200
    assert site.get("/health").json() == {"alive": True}
    assert "problems" in site.get("/health", headers=good).json()
    site.site.stop()
    service.stop()
    printed = capfd.readouterr()
    assert TOKEN not in printed.out + printed.err
    assert "Hello" not in printed.out + printed.err


def test_reading_goes_on_while_the_plant_thinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "TALK_WAIT", 0.1)
    model = SlowModel()
    service = make_service(tmp_path, model=model)
    service.start()
    site = Site(service)
    with pytest.raises(requests.Timeout):
        requests.post(f"{site.url}/api/talk", json={"message": "Hello"}, timeout=0.5)
    assert model.asked.is_set()
    for path in ("/health", "/api/feeling", "/api/body", "/api/moments", "/api/memories"):
        assert site.get(path).status_code == 200
    assert site.talk("And I?").status_code == 503
    model.release.set()
    site.site.stop()
    assert service.stop()


def test_an_unexpected_error_is_told_without_details(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        msg = "inner secret"
        raise RuntimeError(msg)

    monkeypatch.setattr(site.service.store, "memories", broken)
    answer = site.get("/api/memories")
    assert answer.status_code == 500
    assert "secret" not in answer.text
    assert "inner secret" in site.get("/health").json()["last_error"]["text"]


def test_the_page_never_writes_html() -> None:
    script = Path("src/living/page/page.js").read_text(encoding="utf-8")
    assert not [word for word in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(") if word in script]


def test_character_is_shown_with_its_reasons(site: Site) -> None:
    assert site.get("/api/character").json()["changes"] == []
    time = site.service.now()
    reason = "days that ended while water was not right"
    influence = Influence(part="trust", need=Need.WATER, reason=reason, shift=-0.3, nights=40, first=time - timedelta(days=60), last=time)
    state = LifeState.newborn(time - timedelta(days=1)).model_copy(
        update={"character": Character(influences=(influence,)), "last_night_memory": time - timedelta(days=1)},
    )
    site.service.life.state = state
    told = site.get("/api/character").json()
    assert told["changes"] == [
        "Trust that trouble with water passes is clearly smaller than at the start, through days that ended while water was not right "
        "(40 of 61 days).",
    ]
    assert told["trust"] == {"water": 0.2}
    assert told["last_steps"] == []


def test_what_life_made_of_it_counts_once_on_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = make_service(tmp_path)
    now, life = service.now(), service.life
    influence = Influence(part="openness", reason="days with kind strangers", shift=0.1, first=now, last=now)
    anna = Opinion(name="Anna", kind="person", first=now, last=now)
    life.state = LifeState.newborn(now).model_copy(update={"character": Character(influences=(influence,)), "opinions": (anna,)})
    used: list[Any] = []
    monkeypatch.setattr(views, "trust_in", lambda one, when, settings: used.append(settings) or trust_in(one, when, settings))
    monkeypatch.setattr(views, "wants_in_words", lambda *given: used.append(given[-1]) or ())
    views.opinions_now(life, now)
    views.own_time_now(life, service.store, now, 1)
    assert [one.openness for one in used] == [pytest.approx(life._born.openness + 0.1)] * 2
    service.stop()


def test_a_fact_can_be_forgotten_once(site: Site) -> None:
    site.talk("Hello")
    now, state = site.service.now(), site.service.life.state
    anna = Opinion(name="Anna", kind="person", first=now, last=now, known=(Known(text="They have a cat.", learned=now),))
    site.service.life.state = state.model_copy(update={"opinions": (*state.opinions, anna)})

    def known() -> list[str]:
        opinions = site.get("/api/opinions").json()["opinions"]
        return [fact["text"] for one in opinions if one["name"] == "Anna" for fact in one["knows"]]

    def forget(**given: object) -> int:
        return requests.post(f"{site.url}/api/forget", json=given, timeout=5).status_code

    assert known() == ["They have a cat."]
    assert forget(name="Anna") == 400
    assert forget(name="Ben", text="They have a cat.") == 404
    assert forget(name="Anna", text="They have a cat.") == 200
    assert forget(name="Anna", text="They have a cat.") == 404
    assert known() == []
    assert requests.post(f"{site.url}/api/forget", data={"name": "Anna"}, timeout=5).status_code == 415


def test_what_somebody_without_a_name_told_can_be_forgotten_too(site: Site) -> None:
    site.talk("Hello")
    now, state = site.service.now(), site.service.life.state
    nameless = Opinion(name="someone", kind="person", first=now, last=now, known=(Known(text="They have a cat.", learned=now),))
    others = [one for one in state.opinions if one.name != "someone"]
    site.service.life.state = state.model_copy(update={"opinions": (*others, nameless)})
    shown = next(one for one in site.get("/api/opinions").json()["opinions"] if one["knows"])
    given = {"name": shown["name"], "text": "They have a cat."}
    assert requests.post(f"{site.url}/api/forget", json=given, timeout=5).status_code == 200
    assert not any(one["knows"] for one in site.get("/api/opinions").json()["opinions"])


def test_the_name_that_was_used_is_told(site: Site) -> None:
    assert site.talk("Hello").json()["who"] is None
    assert site.talk("My name is Cleo.").json()["who"] == "Cleo"
    assert site.talk("Hello again").json()["who"] is None  # a name belongs to the browser


def test_wants_are_told_in_words(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(site.service, "_wake_up", lambda: None)  # or a look just after the jump takes it for days without power
    assert site.get("/api/own-time").json()["wants"] == []
    site.talk("Hello")
    site.service._clock.pass_(days=9)
    assert any("company" in want for want in site.get("/api/own-time").json()["wants"])


def test_the_page_may_use_the_microphone_and_nothing_else(site: Site) -> None:
    allowed = site.get("/").headers["Permissions-Policy"]
    assert "microphone=(self)" in allowed
    assert "camera=()" in allowed
    assert "img-src" not in site.get("/").headers["Content-Security-Policy"]


def test_another_site_cannot_speak_through_the_browser(site: Site) -> None:
    for origin in ("cross-site", "same-site"):
        assert site.talk("Hello", headers={"Sec-Fetch-Site": origin}).status_code == 403
    assert site.talk("Hello", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_the_overview_counts_what_was_done_and_shows_each_prompt(site: Site) -> None:
    site.service.recorder.on_message(message())
    site.talk("My cat is called PRIVATE")
    told = site.get("/api/overview").json()
    counts = {one["what"]: one["count"] for one in told["done"]["counts"]}
    assert counts["message heard"] == 1
    assert counts["of them answered in words"] == 1
    assert told["done"]["days"] == 1
    assert "PRIVATE" not in str(told)
    can = {one["what"]: one for one in told["can"]}
    assert can["Remember, and let old memories fade or come back"]["is_on"]
    assert can["Talk with other plants"]["why_not"] == "no other plant is set up"
    assert all(one["is_on"] != bool(one["why_not"]) for one in told["can"])
    assert [len(one["parts"]) > 0 for one in told["prompts"]] == [True] * 6
    assert "You are body and reasoning together." in told["prompts"][0]["parts"][0]["text"]


# ---------- trials ----------


@pytest.fixture
def trials(tmp_path: Path) -> Path:
    for name in ("one", "two"):
        with Writer(tmp_path / "trials" / name, make_about(name)) as writer:
            writer.add(make_said(answer=EVIL))
    with Writer(tmp_path / "secret", make_about("secret")):
        pass
    return tmp_path / "trials"


def test_the_page_lists_and_opens_trials(tmp_path: Path, trials: Path) -> None:
    one = Site(make_service(tmp_path, trials_folder=trials))
    try:
        listed = one.get("/api/trials").json()["trials"]
        assert {trial["name"]: trial["state"] for trial in listed} == {"one": "stopped", "two": "stopped"}
        assert "events" not in listed[0]
        opened = one.get("/api/trials/one").json()
        assert (opened["title"], opened["events"][0]["kind"], opened["events"][0]["answer"]) == ("Trial one", "said", EVIL)
        assert opened["events"][0]["time"].startswith("2027-01-04T17:00")
    finally:
        one.site.stop()


def test_trials_need_the_token(tmp_path: Path, trials: Path) -> None:
    one = Site(make_service(tmp_path, trials_folder=trials), TOKEN)
    try:
        for path in ("/api/trials", "/api/trials/one"):
            assert one.get(path).status_code == 401
            assert one.get(path, headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    finally:
        one.site.stop()


@pytest.mark.parametrize("name", ["unknown", "..%2Fsecret", "%2E%2E%2Fsecret", ".."])
def test_a_name_cannot_leave_the_folder(trials: Path, name: str) -> None:
    client = make_trials_app(trials).test_client()
    assert client.get(f"/api/trials/{name}").status_code == 404


def test_only_trials_can_be_shown_without_a_life(trials: Path) -> None:
    client = make_trials_app(trials).test_client()
    assert client.get("/health").json == {"alive": True, "only_trials": True}
    assert client.get("/").status_code == 200
    assert client.get("/page/page.js").status_code == 200
    answer = client.get("/api/trials")
    assert len(answer.json["trials"]) == 2
    assert "default-src 'none'" in answer.headers["Content-Security-Policy"]
    assert client.post("/api/talk", json={"message": "hello"}).status_code == 404
    assert client.get("/api/trials", headers={"Host": "evil.example"}).status_code == 403


def test_the_command_that_shows_trials_serves_until_it_is_stopped(trials: Path) -> None:
    ports: list[int] = []
    stop = threading.Event()

    def seen(port: int) -> None:
        ports.append(port)
        assert requests.get(f"http://127.0.0.1:{port}/api/trials", timeout=5).status_code == 200
        stop.set()

    assert show.main(["--folder", str(trials), "--port", "0"], stop=stop, tell=seen) == 0
    assert ports


def test_a_taken_port_is_told(trials: Path) -> None:
    taken = Website(make_trials_app(trials), "127.0.0.1", 0)
    try:
        assert show.main(["--folder", str(trials), "--port", str(taken.port)], stop=threading.Event()) == 1
    finally:
        taken._server.server_close()
