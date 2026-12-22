"""Paid services stay off until they are turned on, and stop at their limit."""

from datetime import date, timedelta
import json
from pathlib import Path
import threading

import pytest
import requests

from src.inner_life.claude_model import HAIKU, ClaudeModel
from src.inner_life.config import Comfort, Switches
from src.inner_life.judges import RulesJudge
from src.inner_life.moment import Life
from src.inner_life.ports import JudgeInput, ServiceError
from src.living import config as config_module
from src.living.config import ConfigError, Http, LivingConfig, load_token
from src.living.ledger import Ledger
from src.living.outside import Outside, connect
from tests.inner_life.fakes import NOON, FakeStore, WordEmbedder

from .parts import answer_as_claude

GIVEN = JudgeInput(facts=("Soil moisture is 3%.",))
TOKEN = "0123456789abcdef-secret"  # noqa: S105


@pytest.fixture(autouse=True)
def no_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("ANTHROPIC_API_KEY", "TYPESAFE_API_KEY", "LIVING_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("src.inner_life.claude_model.KEY_FILE", tmp_path / "none")
    monkeypatch.setattr("src.inner_life.judges.jev.JEV_KEY_FILE", tmp_path / "none")
    monkeypatch.setattr(config_module, "SECRETS", tmp_path)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every request that would have left this computer; none does, and each is answered with an error."""
    urls: list[str] = []

    def post(_: object, url: str, **options: object) -> requests.Response:
        assert options
        urls.append(url)
        answer = requests.Response()
        answer.status_code = 500
        return answer

    monkeypatch.setattr(requests.Session, "post", post)
    monkeypatch.setattr("time.sleep", lambda _: None)
    return urls


def make(tmp_path: Path, *, on: bool, limit: int = 3, stopping: threading.Event | None = None) -> Outside:
    paid = {name: {"on": on, "calls_per_day": limit} for name in ("jev", "claude")}
    config = LivingConfig.model_validate({"folder": tmp_path, "paid": paid})
    return connect(config, ledger=Ledger(tmp_path / "c.db"), today=lambda: date(2025, 6, 1), stopping=stopping or threading.Event())


def give_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("TYPESAFE_API_KEY", "jev-test")


def test_the_shipped_settings_pay_only_for_a_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    give_keys(monkeypatch)
    config = LivingConfig.load(Path("configs/living.json"))
    assert config.http.is_local
    config = config.model_copy(update={"folder": tmp_path})
    outside = connect(config, ledger=Ledger(tmp_path / "c.db"), today=lambda: date(2025, 6, 1), stopping=threading.Event())
    assert isinstance(outside.judge, RulesJudge)
    assert outside.model.name == HAIKU
    assert outside.limits == {"claude": 700, "claude, own time": 450}


def test_nothing_is_paid_until_it_is_turned_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sent: list[str]) -> None:
    give_keys(monkeypatch)
    asked = answer_as_claude(monkeypatch, "Hello.")
    config = LivingConfig(folder=tmp_path)
    outside = connect(config, ledger=Ledger(tmp_path / "c.db"), today=lambda: date(2025, 6, 1), stopping=threading.Event())
    outside.judge.judge_situation(GIVEN)
    with pytest.raises(ServiceError, match="claude is off"):
        outside.model.write("a", "b")
    assert not sent + asked


def test_without_a_key_it_says_so(tmp_path: Path) -> None:
    outside = make(tmp_path, on=True)
    assert isinstance(outside.judge, RulesJudge)
    assert outside.judge_reason == "jev is on, but there is no key"
    assert outside.model_reason == "claude is on, but there is no key"


def test_a_key_and_a_setting_are_all_that_a_voice_needs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked = answer_as_claude(monkeypatch, "Because nobody watered me.")
    settings = json.loads(Path("configs/living.json").read_text(encoding="utf-8")) | {"folder": str(tmp_path)}

    def look() -> Outside:
        config = LivingConfig.model_validate(settings)
        return connect(config, ledger=Ledger(tmp_path / "c.db"), today=lambda: date(2025, 6, 1), stopping=threading.Event())

    settings["paid"]["claude"]["on"] = False
    outside = look()
    assert '.secrets/claude_key and set "on": true' in outside.how_to_speak
    assert "sent to Claude" in outside.how_to_speak
    settings["paid"]["claude"]["on"] = True
    assert ".secrets/claude_key. Then" in look().how_to_speak
    (tmp_path / "none").write_text("sk-test\n", encoding="utf-8")  # the key file, see `no_keys`

    outside = look()
    assert (outside.how_to_speak, outside.model_reason) == (None, None)
    life = Life(
        FakeStore(), judge=RulesJudge(), model=outside.model, embedder=WordEmbedder(), comfort=Comfort.from_plant_config(),
        switches=Switches(judge="rules"),
    )
    life.hear("heya, how we feling?", NOON)
    assert life.hear("why", NOON + timedelta(minutes=1)).reply.text == "Because nobody watered me."
    _, request = asked
    body = json.loads(request.content)
    prompt = body["messages"][0]["content"]
    assert request.url == "https://api.anthropic.com/v1/messages"
    assert body["model"] == settings["paid"]["claude"]["model"] == HAIKU
    assert '- The person: "heya, how we feling?"\n- You: "Because nobody watered me."' in prompt
    assert 'right after your last words: "why"' in prompt
    assert outside.used("claude") == 2


def test_every_request_counts_and_none_goes_beyond_the_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sent: list[str]) -> None:
    give_keys(monkeypatch)
    asked = answer_as_claude(monkeypatch, None)
    for _ in range(2):  # the second time after a restart
        outside = make(tmp_path, on=True)
        assert isinstance(outside.model, ClaudeModel)
        for _ in range(3):
            assert outside.judge.judge_situation(GIVEN).judge == RulesJudge.name
            with pytest.raises(ServiceError):
                outside.model.write("a", "b")
    assert len(asked) == 3
    assert len(sent) == 3
    assert "limit of 3 calls" in outside.judge.last_problem


def test_a_stopping_service_pays_no_more(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sent: list[str]) -> None:
    give_keys(monkeypatch)
    asked = answer_as_claude(monkeypatch, "Hello.")
    stopping = threading.Event()
    outside = make(tmp_path, on=True, stopping=stopping)
    stopping.set()
    with pytest.raises(ServiceError, match="stopping"):
        outside.model.write("a", "b")
    assert not sent + asked


def test_others_are_only_let_in_with_a_good_token(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_token(Http()) is None
    with pytest.raises(ConfigError, match="LIVING_TOKEN"):
        load_token(Http(host="0.0.0.0"))
    monkeypatch.setenv("LIVING_TOKEN", "short")
    with pytest.raises(ConfigError, match="at least"):
        load_token(Http())
    monkeypatch.setenv("LIVING_TOKEN", TOKEN)
    assert load_token(Http(host="0.0.0.0")) == TOKEN


@pytest.mark.parametrize("text", ["{", '{"unknown": 1}', '{"life_id": "../x"}', '{"http": {"message_limit": 0}}'])
def test_wrong_settings_are_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "living.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        LivingConfig.load(path)
