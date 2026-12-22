"""Living lives for the lab: the identical day, resuming, failures and money. Only stand-ins, no network."""

from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import re
import sqlite3

import pytest

from src.inner_life.config import Settings
from src.inner_life.judges import RulesJudge, WordingJudge
from src.inner_life.store import LocalEmbedder, SqliteStore
from src.inner_life.types import Moment, Sensor
from src.lab.arms import CHANGES, FULL, WORDING, switches_of
import src.lab.run as lab
from src.lab.run import LabError, Parts, Plan, Study, Tools, load_record, load_truths, plan_study, run_life, run_study, to_do
from src.lab.same_day import SameDayStore
from src.lab.stand_ins import StandInEmbedder, StandInModel
from tests.inner_life.fakes import FakeStore, make_reading

from .small import write_scenarios

GOOD, BAD = "two_pasts_good", "two_pasts_bad"


@pytest.fixture
def tools(tmp_path: Path) -> Tools:
    return Tools(scenarios=write_scenarios(tmp_path / "scenarios"))


def same_day(plan: Plan, tools: Tools, out: Path) -> list[Moment]:
    record = run_life(plan, tools, out)
    assert record.same_day_from
    with SqliteStore(plan.path(out), plan.name) as store:
        return store.moments(record.same_day_from)


# ---------- arms ----------


def test_there_are_twelve_arms_and_each_can_be_made():
    assert len(CHANGES) == 12
    made = {arm: switches_of(arm, "rules") for arm in CHANGES}
    assert len({switches.model_dump_json() for switches in made.values()}) == 12
    assert made[WORDING].judge == "wording"
    with pytest.raises(ValueError, match="unknown arm"):
        switches_of("no_such_arm", "rules")


# ---------- two pasts, same day ----------


@pytest.mark.parametrize("arm", ["no_memory", "no_feelings"])
def test_without_memory_the_twins_live_exactly_the_same_day(arm: str, tools: Tools, tmp_path: Path):
    good, bad = (same_day(Plan(scenario=name, arm=arm, seed=3), tools, tmp_path) for name in (GOOD, BAD))
    assert len(good) > 5
    assert good == bad  # every fact, feeling, word and judgement


def test_without_memory_the_real_twins_live_exactly_the_same_day(tmp_path: Path):
    good, bad = (same_day(Plan(scenario=name, arm="no_memory", seed=1), Tools(), tmp_path) for name in (GOOD, BAD))
    assert len(good) > 5
    assert good == bad


def test_with_memory_only_the_past_makes_the_difference(tools: Tools, tmp_path: Path):
    good, bad = (same_day(Plan(scenario=name, arm=FULL, seed=3), tools, tmp_path) for name in (GOOD, BAD))
    assert good != bad
    assert [one.situation for one in good] == [one.situation for one in bad]  # facts, trends, unmet hours and events
    first = next(place for place, pair in enumerate(zip(good, bad, strict=True)) if pair[0] != pair[1])
    assert good[first].recalled != bad[first].recalled


def test_the_test_would_notice_a_past_that_leaks(tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(lab, "SameDayStore", lambda store, *_: store)
    good, bad = (same_day(Plan(scenario=name, arm="no_memory", seed=3), tools, tmp_path) for name in (GOOD, BAD))
    assert good != bad


def test_a_same_day_store_hides_everything_before_midnight():
    midnight = datetime(2026, 4, 20, 22, tzinfo=UTC)
    before, after = midnight - timedelta(minutes=5), midnight + timedelta(minutes=10)
    whole = FakeStore([make_reading(before, soil_moisture=1), make_reading(after, soil_moisture=30)])
    day = SameDayStore(whole, midnight, Settings())
    assert day.latest(midnight) is None
    assert day.latest(after).time == after
    assert [reading.time for reading in day.between(before, after)] == [after]
    assert whole.value_at(Sensor.SOIL_MOISTURE, midnight) == 1
    assert day.value_at(Sensor.SOIL_MOISTURE, midnight) == 30
    assert day.value_at(Sensor.SOIL_MOISTURE, midnight, within_minutes=5) is None
    assert day.load_state().mood.updated == midnight
    assert not day.load_state().event_times


# ---------- one life ----------


def test_a_run_saves_its_record_and_the_truth_in_one_file(tools: Tools, tmp_path: Path):
    plan = Plan(scenario=BAD, arm=FULL, seed=3)
    record = run_life(plan, tools, tmp_path / "out")
    assert [file.name for file in (tmp_path / "out").rglob("*") if file.is_file()] == ["seed-3.db"]
    assert load_record(plan.path(tmp_path / "out")) == record
    assert len(load_truths(plan.path(tmp_path / "out"))) == 3 * 72
    assert record.memory_writes > 0
    assert set(record.setup.stand_ins) == {StandInModel.name, StandInEmbedder.name, "simple rules as the judge"}


def test_the_wording_arm_uses_the_classifier_it_gets(tools: Tools, tmp_path: Path):
    def classifier(_: str) -> list[list[dict[str, object]]]:
        return [[{"label": "sadness", "score": 0.75}, {"label": "joy", "score": 0.25}]]

    plan = Plan(scenario=BAD, arm=WORDING, seed=3)
    parts = Parts(WordingJudge(classifier), StandInModel(), StandInEmbedder())
    moments = same_day_with(plan, tools, tmp_path, parts)
    assert all(moment.judgement.emotion == "sad" for moment in moments)
    with pytest.raises(LabError, match="classifier"):
        run_life(plan, tools, tmp_path)


def same_day_with(plan: Plan, tools: Tools, out: Path, parts: Parts) -> list[Moment]:
    run_life(plan, tools, out, parts=parts)
    with SqliteStore(plan.path(out), plan.name) as store:
        return store.moments()


# ---------- many lives ----------


def test_a_study_skips_what_is_finished_and_redoes_the_rest(tools: Tools, tmp_path: Path):
    out = tmp_path / "out"
    study = plan_study([GOOD, BAD], ["no_memory"], [3], tools=tools)
    assert run_study(study, tools, out, processes=2) == {}
    finished, half = (plan.path(out) for plan in study.plans)
    content = finished.read_bytes()
    with sqlite3.connect(half) as file:  # as if the computer stopped just before the end
        file.execute("DROP TABLE lab_record")
    file.close()
    assert to_do(study.plans, tools, out) == [study.plans[1]]
    assert run_study(study, tools, out) == {}
    assert finished.read_bytes() == content
    assert load_record(half)


def test_a_finished_run_of_another_setup_is_not_mixed_in(tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan = Plan(scenario=GOOD, arm="no_memory", seed=3)
    run_life(plan, tools, tmp_path / "out")
    monkeypatch.setattr(lab, "code_digest", lambda: "changed")
    with pytest.raises(LabError, match="different code"):
        to_do([plan], tools, tmp_path / "out")


def test_a_study_is_not_extended_beside_finished_runs_of_another_setup(tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out, old, new = tmp_path / "out", Plan(scenario=GOOD, arm="no_memory", seed=3), Plan(scenario=BAD, arm="no_memory", seed=4)
    run_life(old, tools, out)
    Study(plans=(old,)).save(out)
    assert to_do([new], tools, out) == [new]
    monkeypatch.setattr(lab, "code_digest", lambda: "changed")
    with pytest.raises(LabError, match="different code"):
        run_study(Study(plans=(new,)), tools, out)
    assert Study.load(out).plans == (old,)


def test_a_study_with_the_wording_arm_can_grow_without_its_classifier(tools: Tools, tmp_path: Path):
    old, new = Plan(scenario=GOOD, arm=WORDING, seed=3), Plan(scenario=GOOD, arm=FULL, seed=4)
    with_classifier = tools.model_copy(update={"classifier": "some-folder"})
    run_life(old, with_classifier, tmp_path, parts=Parts(RulesJudge(), StandInModel(), StandInEmbedder()))
    Study(plans=(old,)).save(tmp_path)
    assert to_do([new], tools, tmp_path) == [new]


def test_a_text_model_that_is_not_whole_is_refused_and_never_downloaded(tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.inner_life.store._download_model", lambda _: pytest.fail("the lab downloads"))
    folder = tmp_path / "models" / LocalEmbedder.name
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"half a model")
    given = ["--out", str(tmp_path / "out"), "--text-model", str(tmp_path / "models")]
    with pytest.raises(SystemExit):
        lab.main(given, runner=lambda *_, **__: {})
    with pytest.raises(LabError, match="never downloads"):
        run_life(Plan(scenario=GOOD, arm=FULL, seed=1), tools.model_copy(update={"text_model": str(tmp_path / "models")}), tmp_path / "out")


def test_a_run_that_stops_leaves_its_reason_and_the_others_go_on(tools: Tools, tmp_path: Path):
    out = tmp_path / "out"
    plans = (Plan(scenario=GOOD, arm=WORDING, seed=3), Plan(scenario=GOOD, arm="no_memory", seed=3))
    problems = run_study(Study(plans=plans), tools, out)
    assert list(problems) == [plans[0].name]
    assert "classifier" in lab.problem_of(plans[0].path(out))
    assert load_record(plans[1].path(out))


def test_the_grid_names_what_it_skips_and_refuses_what_it_does_not_know(tools: Tools, tmp_path: Path):
    study = plan_study([GOOD], list(CHANGES), [1, 2], repeats=1, tools=tools)
    assert len(study.plans) == 2 * (10 + 1)
    assert "classifier" in study.skipped[WORDING]
    assert sum(plan.repeat for plan in study.plans if plan.arm == FULL) == 2
    with pytest.raises(LabError, match="no scenario nowhere; known are two_pasts_bad, two_pasts_good"):
        plan_study(["nowhere"], [FULL], [1], tools=tools)
    study.save(tmp_path)
    with_classifier = Study(plans=(Plan(scenario=GOOD, arm=WORDING, seed=1),))
    assert Study.load(tmp_path).joined(with_classifier).skipped == {}


# ---------- money ----------


def test_paid_runs_need_an_estimate_and_a_yes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    asked, told = [], []

    def runner(study: Study, tools: Tools, out: Path, *, processes: int) -> dict[str, str]:
        asked.append((len(study.plans), tools.model, out, processes))
        return {}

    count = lab.estimate
    monkeypatch.setattr(lab, "estimate", lambda plans, tools: asked.append("estimate") or count(plans, tools))
    monkeypatch.setattr(lab.logger, "info", lambda text, *values: told.append(text % values))
    given = ["--out", str(tmp_path), "--scenarios", "good_week", "--arms", FULL, "--seeds", "1", "2", "--paid", "--model", "some-model"]
    assert lab.main(given, runner=runner) == 2
    assert asked == ["estimate"]
    assert re.search(r"Estimate for 2 runs.* model gets [1-9]\d* calls with [1-9][\d,]* tokens in.* judge gets [1-9]\d* calls", told[0])
    assert lab.main([*given, "--yes"], runner=runner) == 0
    assert asked[1:] == ["estimate", (2, "some-model", tmp_path, 3)]
    with pytest.raises(SystemExit):
        lab.main(["--model", "some-model"], runner=runner)


def test_without_paid_nothing_real_is_made(tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def refuse(*_: object, **__: object) -> None:
        pytest.fail("a paid part was made")

    for name in ("JevJudge", "ClaudeModel", "load_jev_key", "load_claude_key"):
        monkeypatch.setattr(lab, name, refuse)
    record = run_life(Plan(scenario=GOOD, arm=FULL, seed=1), tools, tmp_path)
    assert record.setup.stand_ins


def test_a_paid_run_without_a_key_stops(tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(lab, "load_jev_key", lambda: None)
    with pytest.raises(LabError, match="no key for Jev"):
        run_life(Plan(scenario=GOOD, arm=FULL, seed=1), tools.model_copy(update={"model": "some-model"}), tmp_path)


# ---------- stand-ins ----------


def test_stand_in_words_follow_from_the_prompt_alone():
    model = StandInModel()
    bad = "What just happened:\n- The need for water is not met: too little.\n\nWhat you feel now: strongly sad (very unpleasant, drained)."
    good = bad.replace("strongly sad (very unpleasant, drained)", "slightly happy (pleasant)")
    neutral = bad.split("\n\n", maxsplit=1)[0]
    texts = {model.write("", prompt).text for prompt in (bad, good, neutral)}
    assert len(texts) == 3
    assert model.write("", bad) == model.write("", bad)
    assert model.write("", neutral).text == "My soil is not as I need it."
    assert not re.search(r"\d", json.dumps(sorted(texts)))
    assert model.write("", "").model.startswith("stand-in")
