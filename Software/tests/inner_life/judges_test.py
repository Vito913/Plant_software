"""One shared test set for every judge, then what is special about each."""

from collections.abc import Callable
import json
import logging
from pathlib import Path
import subprocess  # noqa: S404
import sys
from typing import TYPE_CHECKING, Any

import pytest
import requests

from src.inner_life.emotions import EMOTIONS
from src.inner_life.judges import (
    FallbackJudge,
    JevJudge,
    RecordedJudge,
    RecordingJudge,
    RulesJudge,
    WordingJudge,
    jev,
    judge_input,
    load_jev_key,
)
from src.inner_life.judges.questions import REPLY_QUESTIONS, SITUATION_QUESTIONS, TONE_QUESTIONS, TWO_SIDED
from src.inner_life.ports import JudgeInput, ServiceError
from src.inner_life.types import EventKind, Judgement, Need, NeedState, Pad, RecalledMemory, ReplyJudgement, Tone

from .fakes import FakeJudge, make_body, make_memory, make_situation

if TYPE_CHECKING:
    from src.inner_life.ports import Judge

KEY = "ts-very-secret"
ALL_QUESTIONS = {**SITUATION_QUESTIONS, **REPLY_QUESTIONS, **TONE_QUESTIONS}

DRY = JudgeInput(
    facts=("Soil moisture is 3%. The usual range is 10 to 60%.",),
    needs=("water: not met at all for 2 days, too little, worsening", "warmth: met, steady"),
    reply="I am thirsty and I worry that nobody will come.",
)
WELL = JudgeInput(facts=("Soil moisture is 35%.",), needs=("water: met, steady",), reply="A calm day.")


# ---------- stand-ins ----------


def answers_for(questions: dict[str, dict[str, Any]], **given: float | str) -> dict[str, Any]:
    """Answers in the documented form. A number is a fraction of the top level, a text is an option."""
    answers: dict[str, Any] = {}
    for name, question in questions.items():
        if question["type"] == "score":
            top = len(question["criteria"]) - 1
            answers[name] = {"type": "score", "score": float(given.get(name, 0.5)) * top, "confidence": 0.9, "probabilities": {"0": 1.0}}
        else:
            choice = given.get(name, next(iter(question["criteria"])))
            answers[name] = {"type": "choice", "choice": choice, "confidence": 0.9, "probabilities": {choice: 1.0}}
    return answers


def reply_with(status: int = 200, body: object = None, **headers: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    response.headers.update({name.replace("_", "-"): value for name, value in headers.items()})
    return response


class FakeSession:
    """Answers every request, or first what it was given: responses or exceptions, in order."""

    def __init__(self, *steps: requests.Response | Exception, **given: float | str) -> None:
        self.steps = list(steps)
        self.given = given
        self.sent: list[dict[str, Any]] = []

    def post(self, url: str, **sent: Any) -> requests.Response:
        self.sent.append({"url": url, **sent})
        if self.steps:
            step = self.steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return step
        answers = answers_for(sent["json"]["questions"], **self.given)
        return reply_with(body={"model": jev.JEV_MODEL, "answers": answers, "usage": {"input_tokens": 9, "output_tokens": 9}})


def classifier(**scores: float) -> Callable[[str], list[list[dict[str, Any]]]]:
    return lambda _text: [[{"label": label, "score": score} for label, score in scores.items()]]


@pytest.fixture(autouse=True)
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """No waiting; keeps how long it would have waited."""
    waited: list[float] = []
    monkeypatch.setattr(jev.time, "sleep", waited.append)
    return waited


# ---------- every judge ----------


def ask_all(judge: "Judge", given: JudgeInput) -> tuple[Judgement, ReplyJudgement, Tone]:
    return judge.judge_situation(given), judge.judge_reply(given), judge.judge_tone(given.reply or "")


def make_recorded(folder: Path) -> RecordedJudge:
    path = folder / "answers.jsonl"
    recording = RecordingJudge(RulesJudge(), path)
    for given in (DRY, WELL):
        ask_all(recording, given)
    return RecordedJudge(path)


JUDGES: dict[str, Callable[[Path], "Judge"]] = {
    "jev": lambda _: JevJudge(KEY, session=FakeSession()),  # type: ignore[arg-type]
    "rules": lambda _: RulesJudge(),
    "wording": lambda _: WordingJudge(classifier(fear=0.7, neutral=0.3)),
    "recording": lambda folder: RecordingJudge(RulesJudge(), folder / "new" / "answers.jsonl"),
    "recorded": make_recorded,
    "fallback": lambda _: FallbackJudge(FakeJudge(), RulesJudge()),
}


@pytest.fixture(params=JUDGES)
def judge(request: pytest.FixtureRequest, tmp_path: Path) -> "Judge":
    return JUDGES[request.param](tmp_path)


@pytest.mark.parametrize("given", [DRY, WELL])
def test_every_judge_answers_in_the_agreed_shapes(judge: "Judge", given: JudgeInput) -> None:
    situation, reply, tone = ask_all(judge, given)
    assert isinstance(situation, Judgement)
    assert isinstance(reply, ReplyJudgement)
    assert isinstance(tone, Tone)
    assert situation.emotion in EMOTIONS
    assert judge.name
    assert judge.reads in {"situation", "reply"}
    for answer in (situation, reply, tone):
        assert answer.judge
        assert type(answer).model_validate_json(answer.model_dump_json()) == answer


def test_every_judge_gives_the_same_answer_again(judge: "Judge") -> None:
    assert ask_all(judge, DRY) == ask_all(judge, DRY)


def test_every_real_judge_refuses_a_missing_reply(judge: "Judge") -> None:
    if isinstance(judge, FallbackJudge):
        judge = FallbackJudge(RulesJudge(), RulesJudge())
    with pytest.raises(ServiceError):
        judge.judge_reply(JudgeInput(facts=("Soil moisture is 3%.",)))
    with pytest.raises(ServiceError):
        judge.judge_tone("  ")


# ---------- what a judge sees ----------


def test_only_reliable_needs_are_shown_in_words() -> None:
    needs = (
        NeedState(need=Need.WATER, comfort=0.2, side="too_little", trend="worsening", unmet_hours=5),
        NeedState(need=Need.WARMTH, comfort=0.1, side="too_much", reliable=False),
        NeedState(need=Need.REST, comfort=None),
        NeedState(need=Need.AIR_MOISTURE, comfort=1.0),
        NeedState(need=Need.LIGHT, comfort=0.5, side="too_much", trend="improving", unmet_hours=72),
    )
    body = make_body().model_copy(update={"needs": needs})
    assert judge_input(make_situation(body=body), ()).needs == (
        "water: not met for 5 hours, too little, worsening",
        "air moisture: met, steady",
        "light: partly met for 3 days, too much, improving",
    )


def test_memories_are_shown_without_story_or_feeling() -> None:
    memory = make_memory(facts=("Soil moisture is 3%.", "It is 30 °C."), story="SECRET STORY", emotion="frightened")
    recalled = RecalledMemory(memory=memory, score=1, likeness=1, strength=1, reasons=("same need",))
    given = judge_input(make_situation(kind=EventKind.CHAT, message="Hello"), (recalled,), ["It rained."])
    assert given.memories == ("Soil moisture is 3%. It is 30 °C.",)
    assert given.message == "Hello"
    assert given.recent == ("It rained.",)
    assert given.reply is None
    assert "SECRET" not in given.model_dump_json()
    assert "frightened" not in given.model_dump_json()


# ---------- questions ----------


def test_questions_follow_the_rules_for_jev() -> None:
    assert list(SITUATION_QUESTIONS) == ["unexpected", "helps", "relief", "matters", "cause", "emotion"]
    assert list(REPLY_QUESTIONS) == ["acceptance", "worry", "hope", "blame"]
    assert set(SITUATION_QUESTIONS["emotion"]["criteria"]) == set(EMOTIONS)
    assert set(SITUATION_QUESTIONS["cause"]["criteria"]) == {"nature", "person", "unknown"}
    for name, question in ALL_QUESTIONS.items():
        criteria = question["criteria"]
        if question["type"] == "score":
            assert 2 <= len(criteria) <= 10
            assert len(criteria) % 2 or name not in TWO_SIDED
        assert not {"yes", "no", "true", "false"} & {str(option).lower() for option in criteria}


# ---------- Jev ----------


def jev_judge(session: FakeSession) -> JevJudge:
    return JevJudge(KEY, session=session)  # type: ignore[arg-type]


def test_jev_request_has_the_documented_shape() -> None:
    session = FakeSession()
    jev_judge(session).judge_situation(DRY.model_copy(update={"message": "Hello", "memories": ("It was dry.",), "recent": ("Sunny.",)}))
    (sent,) = session.sent
    assert sent["url"] == "https://api.typesafe.ai/v1/systemone"
    assert sent["headers"]["Authorization"] == f"Bearer {KEY}"
    assert sent["timeout"]
    assert sent["allow_redirects"] is False
    assert set(sent["json"]) == {"model", "state", "questions"}
    assert sent["json"]["model"] == "jev-1.16.0"
    assert sent["json"]["questions"] == SITUATION_QUESTIONS
    assert sent["json"]["state"] == {
        "facts": list(DRY.facts),
        "needs_of_the_plant": list(DRY.needs),
        "words_of_a_person": "Hello",
        "similar_past_moments": ["It was dry."],
        "recent_days": ["Sunny."],
    }


def test_jev_asks_about_reply_and_tone_separately() -> None:
    session = FakeSession()
    jev_judge(session).judge_reply(WELL)
    jev_judge(session).judge_tone("Lovely.")
    reply, tone = (sent["json"] for sent in session.sent)
    assert reply["state"]["reply_of_the_plant"] == WELL.reply
    assert reply["questions"] == REPLY_QUESTIONS
    assert tone["state"] == {"text": "Lovely."}
    assert tone["questions"] == TONE_QUESTIONS


def test_jev_answers_are_scaled() -> None:
    judge = jev_judge(FakeSession(unexpected=1, helps=0, relief=0.25, matters=1, cause="person", emotion="frightened", tone=0))
    answer = judge.judge_situation(DRY)
    assert (answer.unexpected, answer.helps, answer.relief, answer.matters) == (1, -1, 0.25, 1)
    assert (answer.cause, answer.emotion, answer.judge) == ("person", "frightened", "jev-1.16.0")
    assert answer.raw["answers"]["cause"]["choice"] == "person"
    assert judge.judge_tone("Awful.").pleasure == -1
    assert jev_judge(FakeSession(helps=0.5)).judge_situation(DRY).helps == 0


def test_jev_does_not_judge_without_evidence() -> None:
    session = FakeSession()
    with pytest.raises(ServiceError, match="nothing"):
        jev_judge(session).judge_situation(JudgeInput(facts=()))
    assert not session.sent


@pytest.mark.parametrize(
    "failure",
    [requests.ConnectionError("x"), requests.ReadTimeout("x"), reply_with(429), reply_with(500), reply_with(529)],
)
def test_jev_tries_once_more(failure: requests.Response | Exception, pauses: list[float]) -> None:
    session = FakeSession(failure)
    assert jev_judge(session).judge_situation(DRY).judge == "jev-1.16.0"
    assert len(session.sent) == 2
    assert len(pauses) == 1

    session = FakeSession(failure, failure)
    with pytest.raises(ServiceError):
        jev_judge(session).judge_situation(DRY)
    assert len(session.sent) == 2


@pytest.mark.parametrize(
    ("header", "pause"),
    [("2", 2), ("9000", jev.LONGEST_PAUSE), ("-3", 0), ("Wed, 21 Oct", jev.PAUSE), ("nan", jev.PAUSE)],
)
def test_jev_waits_as_asked_within_limits(header: str, pause: float, pauses: list[float]) -> None:
    jev_judge(FakeSession(reply_with(429, retry_after=header))).judge_tone("Fine.")
    assert pauses == [pause]


@pytest.mark.parametrize("status", [302, 400, 401, 413, 422])
def test_jev_does_not_repeat_a_refused_request(status: int) -> None:
    session = FakeSession(reply_with(status))
    with pytest.raises(ServiceError, match=str(status)):
        jev_judge(session).judge_situation(DRY)
    assert len(session.sent) == 1


def broken_answers() -> dict[str, object]:
    good = answers_for(SITUATION_QUESTIONS)

    def with_answer(name: str, answer: object) -> dict[str, object]:
        return {"model": "jev-1.16.0", "answers": {**good, name: answer}}

    return {
        "not json": b"<html>",
        "not utf-8": b"\xff",
        "a list": [],
        "no answers": {"model": "jev-1.16.0"},
        "null answers": {"model": "jev-1.16.0", "answers": None},
        "no model": {"answers": good},
        "one missing": {"model": "jev-1.16.0", "answers": {name: answer for name, answer in good.items() if name != "matters"}},
        "wrong type": with_answer("matters", {"type": "noul", "noul": 1}),
        "too high": with_answer("matters", {"type": "score", "score": 99}),
        "negative": with_answer("matters", {"type": "score", "score": -1}),
        "text score": with_answer("matters", {"type": "score", "score": "2"}),
        "true score": with_answer("matters", {"type": "score", "score": True}),
        "not a number": with_answer("matters", {"type": "score", "score": float("nan")}),
        "unknown option": with_answer("cause", {"type": "choice", "choice": "magic"}),
        "list option": with_answer("cause", {"type": "choice", "choice": ["nature"]}),
    }


@pytest.mark.parametrize("name", broken_answers())
def test_jev_never_guesses_an_unusable_answer(name: str) -> None:
    with pytest.raises(ServiceError):
        jev_judge(FakeSession(reply_with(body=broken_answers()[name]))).judge_situation(DRY)


def test_the_key_never_leaks(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    leaky = requests.exceptions.InvalidHeader(f"bad header Bearer {KEY}")
    for step in (leaky, requests.ConnectionError(KEY), reply_with(401, {"detail": KEY})):
        with pytest.raises(ServiceError) as caught:
            jev_judge(FakeSession(step, step)).judge_situation(DRY)
        assert KEY not in str(caught.value)
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None
    body = {"model": "jev-1.16.0", "answers": answers_for(SITUATION_QUESTIONS), "echo": KEY}
    judge = jev_judge(FakeSession(reply_with(body=body)))
    assert KEY not in judge.judge_situation(DRY).model_dump_json()
    assert KEY not in repr(judge)
    assert KEY not in caplog.text


def test_an_empty_key_is_refused() -> None:
    with pytest.raises(ValueError, match="key"):
        JevJudge("  ")


def test_the_key_comes_from_the_environment_then_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(jev, "JEV_KEY_FILE", tmp_path / "jev_key")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert load_jev_key() is None
    (tmp_path / "jev_key").write_text(" from-file\n", encoding="utf-8")
    assert load_jev_key() == "from-file"
    monkeypatch.setenv("TYPESAFE_API_KEY", "from-env")
    assert load_jev_key() == "from-env"


# ---------- rules ----------


def rules(*needs: str, facts: tuple[str, ...] = ("Soil moisture is 9%.",), message: str | None = None) -> Judgement:
    return RulesJudge().judge_situation(JudgeInput(facts=facts, needs=needs, message=message))


def test_rules_follow_the_needs() -> None:
    dry = rules("water: not met at all for 2 days, too little, worsening", "light: met, steady")
    partly = rules("water: partly met for 1 hour, too little, steady")
    better = rules("water: partly met for 2 days, too little, improving")
    well = rules("water: met, steady")
    assert dry.helps < partly.helps < 0 <= well.helps < better.helps
    assert dry.relief < partly.relief < better.relief < well.relief
    assert well.matters < partly.matters < dry.matters
    assert dry.cause == "nature"
    assert EMOTIONS[dry.emotion].pleasure < 0
    assert well.emotion == "neutral"


def test_rules_read_the_words_that_the_input_uses() -> None:
    given = judge_input(make_situation(body=make_body(water=0.05)), ())
    assert RulesJudge().judge_situation(given).helps < -0.5


@pytest.mark.parametrize(
    ("message", "words"),
    [
        ("are you still thirsty?", 0),
        ("so why are you afraid", 0),
        ("Are you happy? Do you feel alone?", 0),
        ("why are you so stupid", -1),  # a question can still be an insult
        ("do you want me to hurt you", -1),
        ("Are you well? I hate you.", -1),
    ],
)
def test_asking_how_it_feels_does_it_neither_good_nor_harm(message: str, words: int) -> None:
    felt = rules(message=message).raw["words"]
    assert (felt > 0) - (felt < 0) == words


def test_rules_notice_what_is_new() -> None:
    fact = "The pot was moved suddenly."
    new = rules(facts=(fact,))
    assert new.unexpected > rules().unexpected
    assert new.cause == "unknown"
    again = RulesJudge().judge_situation(JudgeInput(facts=(fact,), recent=(fact,)))
    assert again.unexpected < new.unexpected
    assert rules(facts=("The plant was watered.",)).cause == "person"
    assert rules(facts=("The plant was not watered.",)).cause != "person"


def test_rules_are_not_absurd_about_words() -> None:
    kind = rules(message="You are beautiful, I love you!")
    cruel = rules(message="I hate you, you ugly plant.")
    plain = rules(message="It is Tuesday.")
    assert cruel.helps < plain.helps < kind.helps
    assert plain.helps == 0
    assert cruel.relief < 0.5 < plain.relief
    assert kind.cause == cruel.cause == "person"
    assert rules(message="You are not ugly.").helps > 0
    assert rules(message="I will not water you.").helps < 0 < rules(message="I will water you now.").helps
    assert rules(message="I won't help you.").helps < 0
    thirsty = "water: not met at all for 2 days, too little, worsening"
    assert rules(thirsty, message="I will water you now.").relief > rules(thirsty).relief


def test_relief_of_one_need_does_not_outweigh_the_harm_of_another() -> None:
    water = "water: not met at all for 2 days, too little, steady"
    alone = rules(water, "warmth: not met, too much, steady")
    cooling = rules(water, "warmth: partly met, too much, improving")
    assert alone.helps <= cooling.helps < -0.8
    assert rules("water: not met, too little, improving").helps < 0  # better, but still not well
    assert rules("water: not met, too little, improving").helps > rules("water: not met, too little, steady").helps


def test_rules_know_an_event_again_although_its_numbers_differ() -> None:
    def light(*recent: str) -> float:
        fact = "Light changed suddenly, from 500 lux to 9 lux in 30 minutes."
        return RulesJudge().judge_situation(JudgeInput(facts=(fact, "Soil moisture is 30%."), recent=recent)).unexpected

    assert light("Light changed suddenly, from 480 lux to 12.5 lux in 20 minutes.") < light("The night began at 21:00.") == 0.8


@pytest.mark.parametrize(
    ("ill", "well"),
    [
        ("Soil moisture is 1%. The usual range is 10 to 60%.", "Soil moisture is 35%. The usual range is 10 to 60%."),
        ("Soil moisture is 95%. The usual range is 10 to 60%.", "Soil moisture was 10%. The usual range is 10 to 60%."),
        ("Temperature is -2.5 °C. The usual range is 14 to 31 °C.", "Temperature is 31 °C. The usual range is 14 to 31 °C."),
        ("Air humidity was 3%. The usual range is 30 to 80%.", "Air humidity is 30.5%. The usual range is 30 to 80%."),
        ("Light is 2 lux. By day 400 lux or more is usual.", "Light is 2500 lux. By day 400 lux or more is usual."),
        ("Light is 9000 lux. At night up to 150 lux is usual.", "Light is 0 lux. At night up to 150 lux is usual."),
    ],
)
def test_without_needs_rules_compare_values_with_what_is_usual(ill: str, well: str) -> None:
    assert rules(facts=(ill,)).helps < -0.4
    assert rules(facts=(ill,)).cause == "nature"
    assert rules(facts=(well,)).helps == 0
    assert rules("water: met, steady", facts=(ill,)).helps == 0  # needs already say it, so it is not counted twice


def test_rules_read_from_the_facts_how_it_was_before() -> None:
    dry = "Soil moisture is 4%. The usual range is 10 to 60%."
    rising, falling = (rules(facts=(f"{dry} It was {before}% 3 hours before.",)) for before in (0, 9))
    assert falling.helps < rising.helps < 0
    assert rising.relief > falling.relief > rules(facts=(f"{dry} It was 3% at this time yesterday.",)).relief


def test_rules_without_any_evidence_are_neutral() -> None:
    answer = RulesJudge().judge_situation(JudgeInput(facts=()))
    assert (answer.helps, answer.cause, answer.emotion) == (0, "unknown", "neutral")


def test_rules_read_a_reply() -> None:
    def read(reply: str) -> ReplyJudgement:
        return RulesJudge().judge_reply(JudgeInput(facts=(), reply=reply))

    assert read("I accept it and wait patiently.").acceptance > 0
    assert read("I am worried and afraid.").worry > read("I am not worried.").worry == 0
    assert read("I hope for rain soon.").hope > 0
    assert read("You forgot me again.").blame > 0
    assert read("You never water me.").blame > 0
    assert RulesJudge().judge_tone("A lovely, warm day.").pleasure > 0 > RulesJudge().judge_tone("A terrible day.").pleasure


# ---------- wording ----------


def test_wording_keeps_the_feeling_of_the_thesis() -> None:
    judge = WordingJudge(classifier(fear=0.5, joy=0.25, neutral=0.25))
    assert judge.reads == "reply"
    answer = judge.judge_situation(DRY)
    assert answer.raw["pad"] == pytest.approx({"pleasure": -0.205, "arousal": 0.35, "dominance": -0.1725})
    assert answer.raw["scores"] == {"fear": 0.5, "joy": 0.25, "neutral": 0.25}
    assert answer.helps == pytest.approx(-0.205)
    assert 2 * answer.relief - 1 == pytest.approx(-0.1725)
    assert answer.unexpected == pytest.approx(0.35)
    assert answer.emotion == "frightened"
    assert answer.cause == "unknown"


def test_wording_needs_the_reply() -> None:
    with pytest.raises(ServiceError, match="reply"):
        WordingJudge(classifier(joy=1.0)).judge_situation(DRY.model_copy(update={"reply": None}))


def test_wording_ranks_how_much_it_matters() -> None:
    matters = [WordingJudge(classifier(**{label: 1.0})).judge_situation(DRY).matters for label in ("neutral", "joy", "fear")]
    assert matters == sorted(matters)
    assert (matters[0], matters[-1]) == pytest.approx((0, 1))


@pytest.mark.parametrize(
    "result",
    [
        None,
        [],
        [[]],
        [{"label": "joy", "score": 1.0}],
        [[{"label": "joy"}]],
        [[{"label": "LABEL_3", "score": 1.0}]],
        [[{"label": "joy", "score": 0.4}]],
        [[{"label": "joy", "score": float("nan")}]],
        [[{"label": "joy", "score": 0.5}, {"label": "joy", "score": 0.5}]],
    ],
)
def test_wording_never_guesses(result: object) -> None:
    with pytest.raises(ServiceError):
        WordingJudge(lambda _text: result).judge_tone("Fine.")  # type: ignore[arg-type,return-value]


def test_wording_reports_a_broken_classifier() -> None:
    def broken(_text: str) -> list[list[dict[str, Any]]]:
        msg = "text too long"
        raise RuntimeError(msg)

    with pytest.raises(ServiceError, match="too long"):
        WordingJudge(broken).judge_tone("Fine.")


# ---------- recording ----------


def test_repeated_questions_get_their_answers_in_order(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    inner = FakeJudge()
    recording = RecordingJudge(inner, path)
    first, inner.broken = recording.judge_situation(DRY), True
    with pytest.raises(ServiceError, match="unreachable"):
        recording.judge_situation(DRY)
    inner.broken, inner.answers = False, {"matters": 0.9}
    third = recording.judge_situation(DRY)

    recorded = RecordedJudge(path)
    assert recorded.judge_situation(DRY) == first
    with pytest.raises(ServiceError, match="unreachable"):
        recorded.judge_situation(DRY)
    assert recorded.judge_situation(DRY) == third
    assert recorded.judge_situation(DRY) == third  # the last answer stays


def test_a_recording_keeps_the_side_and_questions_of_its_judge(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    RecordingJudge(WordingJudge(classifier(joy=1.0)), path).judge_situation(DRY)
    assert RecordedJudge(path).reads == "reply"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["kind"] for line in lines] == ["questions", "situation"]
    assert lines[0]["questions"]["situation"] == SITUATION_QUESTIONS
    assert lines[1]["given"]["facts"] == list(DRY.facts)


def test_an_older_recording_still_answers_a_question_that_now_tells_who_is_to_blame(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    RecordingJudge(RulesJudge(), path).judge_situation(DRY)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        for field in ("caused_by", "intent", "blame"):
            line.get("given", {}).pop(field, None)
    path.write_text("".join(f"{json.dumps(line)}\n" for line in lines), encoding="utf-8")
    assert RecordedJudge(path).judge_situation(DRY)
    blamed = DRY.model_copy(update={"caused_by": "person", "intent": "deliberate", "blame": 1.0})
    assert RecordedJudge(path).judge_situation(blamed)


def test_rules_blame_only_as_far_as_the_body_can_stand_it() -> None:
    insult = JudgeInput(facts=(), message="you weed", words=-0.6, caused_by="person", intent="deliberate", blame=1.0)
    assert RulesJudge().judge_situation(insult).blame == 1
    assert RulesJudge().judge_situation(insult.model_copy(update={"needs": DRY.needs})).blame < 0.5
    assert RulesJudge().judge_situation(insult.model_copy(update={"blame": None})).blame is None
    assert RulesJudge().judge_situation(DRY.model_copy(update={"caused_by": "nature"})).cause == "nature"


def test_unknown_questions_are_not_guessed(tmp_path: Path) -> None:
    recorded = make_recorded(tmp_path)
    with pytest.raises(ServiceError, match="recorded"):
        recorded.judge_situation(JudgeInput(facts=("Something else.",)))
    with pytest.raises(ServiceError, match="recorded"):
        recorded.judge_tone("Something else.")


def test_a_recording_survives_a_power_cut(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    RecordingJudge(RulesJudge(), path).judge_situation(DRY)
    with path.open("a", encoding="utf-8") as file:
        file.write('{"kind": "situ')
    RecordingJudge(RulesJudge(), path).judge_situation(WELL)
    recorded = RecordedJudge(path)
    assert recorded.judge_situation(DRY) == RulesJudge().judge_situation(DRY)
    assert recorded.judge_situation(WELL) == RulesJudge().judge_situation(WELL)


# ---------- fallback ----------


def test_the_second_judge_steps_in_and_says_so() -> None:
    first = FakeJudge()
    judge = FallbackJudge(first, RulesJudge())
    assert judge.judge_situation(DRY).judge == "fake-judge"
    assert judge.last_problem is None
    first.broken = True
    for answer in ask_all(judge, DRY):
        assert answer.judge == RulesJudge().name
        assert judge.last_problem
        assert "judge unreachable" in judge.last_problem
    first.broken = False
    judge.judge_situation(DRY)
    assert judge.last_problem is None


def test_both_judges_can_fail() -> None:
    first, second = FakeJudge(), FakeJudge()
    first.broken = second.broken = True
    judge = FallbackJudge(first, second)
    with pytest.raises(ServiceError, match=r"unreachable.*unreachable"):
        judge.judge_situation(DRY)
    assert judge.last_problem


def test_a_fallback_may_not_need_a_reply_that_is_not_there_yet() -> None:
    with pytest.raises(ValueError, match="reply"):
        FallbackJudge(FakeJudge(), FakeJudge(reads="reply"))
    assert FallbackJudge(FakeJudge(reads="reply"), FakeJudge()).reads == "reply"


def test_judges_do_not_load_the_old_agent() -> None:
    code = (
        "import sys, src.inner_life.judges;"
        "bad = {'transformers', 'torch', 'langchain', 'chromadb', 'mysql', 'src.emotionality', 'src.helpers', 'src.agent'};"
        "sys.exit(str(bad & set(sys.modules)) if bad & set(sys.modules) else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert done.returncode == 0, done.stderr


def test_pads_of_the_wording_judge_fit_the_shared_shape() -> None:
    answer = WordingJudge(classifier(anger=1.0)).judge_situation(DRY)
    assert Pad(**answer.raw["pad"]) == EMOTIONS["angry"]
