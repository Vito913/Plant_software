"""Does a run that is not what it claims get caught? Real small runs, then spoiled one thing at a time."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import pytest

from src.inner_life.types import Pad, Traits
from src.lab.arms import CHANGES, FULL, NO_CHARACTER, WORDING
from src.lab.checks import Run, check_run, check_study, check_together, load_run
from src.lab.run import Plan, Study, Tools, run_life
from src.lab.stand_ins import Calls

from .small import write_scenarios

ARMS = [arm for arm in CHANGES if arm != WORDING]
GOOD, BAD = "two_pasts_good", "two_pasts_bad"


@pytest.fixture(scope="module")
def lived(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Run]:
    """The bad past in every free arm, and the good one without memory."""
    folder = tmp_path_factory.mktemp("study")
    tools = Tools(scenarios=write_scenarios(folder / "scenarios"))
    runs = {}
    for scenario, arm in [*((BAD, arm) for arm in ARMS), (GOOD, "no_memory")]:
        plan = Plan(scenario=scenario, arm=arm, seed=3)
        run_life(plan, tools, folder)
        run = load_run(plan, folder)
        assert run
        runs[plan.name] = run
    return runs


@pytest.fixture
def runs(lived: dict[str, Run]) -> dict[str, Run]:
    return deepcopy(lived)


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_proves_its_setup(arm: str, runs: dict[str, Run]):
    assert check_run(runs[f"{BAD}/{arm}/seed-3"]) == []


def test_all_arms_and_twins_meet_the_same_events(runs: dict[str, Run]):
    check_together(list(runs.values()))
    assert {name: run.problems for name, run in runs.items() if run.problems} == {}


def change_record(**changes: object) -> Callable[[Run], None]:
    def change(run: Run) -> None:
        run.record = run.record.model_copy(update=changes)

    return change


def change_moment(**changes: object) -> Callable[[Run], None]:
    def change(run: Run) -> None:
        run.moments[-1] = run.moments[-1].model_copy(update=changes)

    return change


def forget(run: Run) -> None:
    run.memories, run.moments = [], [moment.model_copy(update={"recalled": ()}) for moment in run.moments]


def fail_text_model(run: Run) -> None:
    run.record = run.record.model_copy(update={"calls": {**run.record.calls, "text model": Calls(calls=9, failed=2)}})


@pytest.mark.parametrize(
    ("arm", "spoil", "problem"),
    [
        ("no_memory", change_record(memory_reads=1), "memories read: 1"),
        ("no_memory", change_record(memory_writes=2), "memories written: 2"),
        (FULL, forget, "none was stored"),
        (FULL, forget, "no memory ever surfaced"),
        (FULL, change_moment(switches={}), "other switches"),
        (FULL, change_moment(judgement=None), "not judged"),
        (FULL, change_moment(reflection=None), "had none"),
        (FULL, change_moment(notes=("no reflection: broken",)), "notes about failures"),
        (FULL, change_moment(reply=None), "without words"),
        (FULL, fail_text_model, "text model failed 2 times"),
        (FULL, change_moment(traits=Traits(rest=Pad(pleasure=0.1))), "character is off, yet it changed"),
    ],
)
def test_a_spoiled_run_is_caught(arm: str, spoil: Callable[[Run], None], problem: str, runs: dict[str, Run]):
    run = runs[f"{BAD}/{arm}/seed-3"]
    spoil(run)
    assert any(problem in found for found in check_run(run))


@pytest.mark.parametrize("arm", [arm for arm in ARMS if arm != FULL])
def test_a_run_of_another_arm_is_caught(arm: str, runs: dict[str, Run]):
    """What the thesis missed: a run that is called one thing and was another."""
    run = runs[f"{BAD}/{FULL}/seed-3"]
    run.moments, run.memories = runs[f"{BAD}/{arm}/seed-3"].moments, runs[f"{BAD}/{arm}/seed-3"].memories
    run.moments = [moment.model_copy(update={"switches": run.record.setup.switches.model_dump()}) for moment in run.moments]
    if arm in {"mood_blind_recall", NO_CHARACTER}:
        return  # told by switches alone: recall without a bonus happens in the full arm too, and here character is held in every arm
    assert check_run(run)


def test_one_arm_with_other_events_is_the_one_marked(runs: dict[str, Run]):
    run = runs[f"{BAD}/{FULL}/seed-3"]
    run.moments.pop()
    check_together(list(runs.values()))
    assert [name for name, one in runs.items() if one.problems] == [run.plan.name]


def test_twins_that_differ_without_memory_are_both_invalid(runs: dict[str, Run]):
    twins = [runs[f"{name}/no_memory/seed-3"] for name in (GOOD, BAD)]
    twins[0].moments[-1] = twins[0].moments[-1].model_copy(update={"notes": ("x",)})
    check_together(twins)
    assert all("still differs" in run.problems[0] for run in twins)


def test_a_study_lists_runs_that_are_missing(tmp_path: Path):
    plan = Plan(scenario=GOOD, arm=FULL, seed=1)
    Study(plans=(plan,), skipped={WORDING: "no classifier"}).save(tmp_path)
    checked = check_study(tmp_path)
    assert checked.missing == {plan.name: "was never started"}
    assert checked.skipped == {WORDING: "no classifier"}
