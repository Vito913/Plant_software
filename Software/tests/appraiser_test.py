from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import requests

from src.emotionality import appraiser as module
from src.emotionality.appraiser import (
    JEV_MODEL,
    JEV_QUESTIONS,
    Appraisal,
    AppraisalContext,
    ClassicAppraiser,
    FallbackAppraiser,
    JevAppraiser,
    build_appraiser,
    checks_to_pad,
    load_jev_key,
)

JOY = [[{"label": "joy", "score": 0.9}, {"label": "neutral", "score": 0.1}]]
CHECKS_JSON = (
    '{"novelty": 0.2, "pleasantness": -0.5, "goal_conduciveness": -0.6, "coping_potential": 0.3, '
    '"norm_compatibility": -0.4, "intensity": 0.7, "importance": 0.8, "emotional_description": "hurt"}'
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    """Make every request a failure and hide any real key."""
    post = Mock(side_effect=AssertionError("network used"))
    monkeypatch.setattr(module.requests, "post", post)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(module, "JEV_KEY_FILE", tmp_path / "jev_key")
    return post


def jev_response(**fractions: float) -> Mock:
    """Build a response in the documented shape, each score a fraction of its top level."""
    answers = {
        name: {"type": "score", "score": fractions.get(name, 0.5) * (len(question["criteria"]) - 1), "confidence": 0.9}
        for name, question in JEV_QUESTIONS.items()
    }
    return Mock(json=Mock(return_value={"model": JEV_MODEL, "answers": answers, "usage": {}}), raise_for_status=Mock())


def classic(llm_text: str = CHECKS_JSON, scores: Any = JOY) -> ClassicAppraiser:
    return ClassicAppraiser(llm=Mock(invoke=Mock(return_value=Mock(content=llm_text))), classifier=Mock(return_value=scores))


def test_jev_request_has_the_documented_shape(no_network: Mock) -> None:
    no_network.side_effect = None
    no_network.return_value = jev_response()
    JevAppraiser("secret").appraise("You are ugly.", AppraisalContext(body="soil moisture 5 % is low", recent_occurrence="rain"))

    assert no_network.call_args.args == ("https://api.typesafe.ai/v1/systemone",)
    sent = no_network.call_args.kwargs
    assert sent["headers"]["Authorization"] == "Bearer secret"
    assert sent["timeout"]
    assert sent["json"]["model"] == JEV_MODEL
    assert sent["json"]["state"]["event"] == "You are ugly."
    assert "soil moisture" in sent["json"]["state"]["condition_of_the_plant"]
    for question in sent["json"]["questions"].values():
        assert question["type"] == "score"
        assert 2 <= len(question["criteria"]) <= 10
        assert not any(char.isdigit() for level in question["criteria"] for char in level)


def test_jev_answers_become_scaled_checks(no_network: Mock) -> None:
    no_network.side_effect = None
    no_network.return_value = jev_response(novelty=1, pleasantness=0, goal_conduciveness=0, coping_potential=0, importance=1)
    result = JevAppraiser("k").appraise("x", AppraisalContext())
    assert (result.novelty, result.pleasantness, result.goal_conduciveness, result.coping_potential) == (1, -1, -1, 0)
    assert result.norm_compatibility == 0
    assert result.importance == 1
    assert result.source == f"jev:{JEV_MODEL}"
    assert result.pad["pleasure"] < -0.5
    assert result.pad["arousal"] > 0
    assert result.pad["dominance"] < 0
    assert result.intensity > 0.8


@pytest.mark.parametrize("payload", [{}, {"answers": {}}, {"answers": None}, []])
def test_jev_rejects_an_unexpected_answer(no_network: Mock, payload: object) -> None:
    no_network.side_effect = None
    no_network.return_value = Mock(json=Mock(return_value=payload))
    with pytest.raises(ValueError, match="Jev"):
        JevAppraiser("k").appraise("x", AppraisalContext())


def test_checks_to_pad_distinguishes_anger_from_fear() -> None:
    bad = {"novelty": 0.8, "pleasantness": -0.8, "goal_conduciveness": -0.8, "norm_compatibility": -0.5, "importance": 1.0}
    anger = checks_to_pad(**bad, coping_potential=0.9)
    fear = checks_to_pad(**bad, coping_potential=0.1)
    assert anger["pleasure"] == fear["pleasure"] < 0
    assert anger["dominance"] > 0 > fear["dominance"]


def test_classic_asks_for_every_check_and_uses_them() -> None:
    appraiser = classic()
    result = appraiser.appraise("hello", AppraisalContext(body="air is dry"))
    prompt = appraiser.llm.invoke.call_args.args[0]
    for name in ("novelty", "pleasantness", "goal_conduciveness", "coping_potential", "norm_compatibility", "importance"):
        assert name in prompt
    assert "air is dry" in prompt
    assert result.source == "classic"
    assert (result.intensity, result.importance, result.novelty) == (0.7, 0.8, 0.2)
    assert result.pad["pleasure"] < 0.4


@pytest.mark.parametrize("text", ["no json", '{"intensity": "a lot", "importance": 1}', '{"intensity": NaN, "importance": 1}', "{}"])
def test_classic_bad_llm_answer_leaves_the_classifier(text: str) -> None:
    result = classic(text).appraise("hello", AppraisalContext())
    assert (result.intensity, result.importance) == (0.2, 0.2)
    assert result.pad["pleasure"] == pytest.approx(0.46 * 0.9)


def test_classic_clamps_values() -> None:
    result = classic('{"intensity": 7, "importance": -2}').appraise("hello", AppraisalContext())
    assert (result.intensity, result.importance) == (1, 0)


@pytest.mark.parametrize(("scores", "error"), [([], ValueError), ("text", TypeError)])
def test_classic_rejects_bad_classifier_output(scores: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        classic(scores=scores).appraise("hello", AppraisalContext())


@pytest.mark.parametrize("failure", [requests.Timeout("slow"), requests.ConnectionError("down"), ValueError("not JSON")])
def test_falls_back_when_the_request_fails(no_network: Mock, failure: Exception) -> None:
    no_network.side_effect = failure
    result = FallbackAppraiser(JevAppraiser("k"), classic()).appraise("x", AppraisalContext())
    assert result.source == "classic"


def test_key_comes_from_environment_then_file(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_jev_key() is None
    module.JEV_KEY_FILE.write_text("from-file\n", encoding="utf-8")
    assert load_jev_key() == "from-file"
    monkeypatch.setenv("TYPESAFE_API_KEY", " from-env ")
    assert load_jev_key() == "from-env"


def test_build_appraiser_depends_on_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(build_appraiser(None, None), ClassicAppraiser)
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    assert isinstance(build_appraiser(None, None), FallbackAppraiser)


def test_appraisal_is_typed() -> None:
    assert isinstance(classic().appraise("x", AppraisalContext()), Appraisal)
