"""Character in whole simulated lives: one terrible day, and three upbringings with the same last day."""

from pathlib import Path

import pytest

from src.inner_life.store import SqliteStore
from src.inner_life.types import Need, Traits
from src.lab.analyse import analyse
from src.lab.arms import FULL, NO_CHARACTER
from src.lab.checks import UPBRINGINGS, check_run, check_study, load_run
from src.lab.run import SCENARIOS, Plan, Tools, plan_study, run_life, run_study
from src.lab.simulator import Scenario, Simulator
from tests.inner_life.moment_test import live, make_life

from .small import write_scenarios

WIDTHS = {"rest": 0.3, "trust": 1.0, "sensitivity": 0.6}  # from one limit to the other
MONTH = """
name: month
purpose: a good month
start: 2026-03-02 00:00
days: 24
step_minutes: 30
room: {{lamp: {{on: "17:30", off: "20:30", lux: 900}}}}
plant: {{soil_moisture: 40, temperature: 19, humidity: 50, light_share: 0.06}}
caretaker:
  water: [{{at: day 3 09:00, every_days: 4, ml: 230}}]
{terrible}
"""
TERRIBLE = """
  move: [{at: day 20 00:10, light_share: 0}, {at: day 20 22:00, light_share: 0.06}]
touches: [{at: day 20 03:00, times: 20}]
happenings:
  - {kind: weather, from: day 20 00:00, to: day 20 22:00, warmer: -30, clouds: 1}
  - {kind: heating_failure, from: day 20 00:00, to: day 20 22:00}
  - {kind: draft, from: day 20 00:00, to: day 20 22:00, strength: 1}
chat: [{at: day 20 12:00, text: "I hate you, you ugly stupid useless plant."}]
"""
# The real scenarios, with the months made shorter
SHORTER = (
    ("day 24 19:00, every_days: 21", "day 12 19:00, every_days: 21"),
    ("day 92", "day 24"),
    ("days: 92", "days: 24"),
    ("day 90", "day 22"),
    ("day 88", "day 20"),
    ("day 40", "day 21"),
    ("day 30 00:00, to: day 32", "day 17 00:00, to: day 19"),
)


def lived(terrible: str, folder: Path) -> tuple[Traits, float]:
    file = folder / f"{bool(terrible)}.yaml"
    file.write_text(MONTH.format(terrible=terrible), encoding="utf-8")
    with SqliteStore(folder / f"{bool(terrible)}.db", "month") as store:
        life = make_life(store)
        for step in Simulator(Scenario.load(file), 1).run():
            live(life, step)
        return life.traits, min(moment.feeling.pleasure for moment in store.moments())


def test_one_terrible_day_in_a_good_month_hardly_changes_character(tmp_path: Path):
    (good, _), (hurt, worst) = lived("", tmp_path), lived(TERRIBLE, tmp_path)
    assert worst < -0.6  # it was terrible
    assert good.rest.pleasure > 0
    assert hurt.rest.pleasure > 0
    for one, other in zip(good.rest.values, hurt.rest.values, strict=True):
        assert abs(one - other) <= 0.015 * WIDTHS["rest"]
    for name, born in (("trust", 0.5), ("sensitivity", 1.0)):
        one, other = getattr(good, name), getattr(hurt, name)
        for need in Need:
            assert abs(one.get(need, born) - other.get(need, born)) <= 0.015 * WIDTHS[name], (name, need)


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("upbringings")
    scenarios = folder / "scenarios"
    scenarios.mkdir()
    for name in UPBRINGINGS:
        text = (SCENARIOS / f"{name}.yaml").read_text(encoding="utf-8")
        for old, new in SHORTER:
            text = text.replace(old, new)
        (scenarios / f"{name}.yaml").write_text(text, encoding="utf-8")
    tools = Tools(scenarios=scenarios)
    assert run_study(plan_study(UPBRINGINGS, [FULL], [1], tools=tools), tools, folder / "out", processes=3) == {}
    return folder / "out"


def test_three_upbringings_give_three_characters_and_help_gives_more_trust_than_neglect(study: Path):
    checked = check_study(study)
    assert [run.problems for run in checked.runs] == [[], [], []]
    good, neglected, helped = (run.same_day[0].traits for run in checked.runs)
    assert helped.trust[Need.WATER] > 0.5 > neglected.trust[Need.WATER]
    assert good.rest.pleasure > helped.rest.pleasure > neglected.rest.pleasure
    assert neglected.sensitivity[Need.WATER] > 1
    days = [[moment.situation for moment in run.same_day] for run in checked.runs]
    assert [[one.event for one in day] for day in days[1:]] == [[one.event for one in days[0]]] * 2


def test_the_report_shows_the_upbringings(study: Path):
    text = analyse(study).read_text(encoding="utf-8")
    section = text.partition("## Two upbringings")[2].partition("\n## ")[0]
    assert section.count("| upbringing_helped | full |") == 2  # after three weeks, and at the start of the identical day
    assert "| full | upbringing_neglected | upbringing_helped | 1 |" in section
    assert len((study / "character.csv").read_text(encoding="utf-8").splitlines()) == 1 + 3 * 2


def test_when_character_is_not_held_it_is_another_way_for_the_past(tmp_path: Path):
    """So 'two pasts, same day' holds it as born, and a run of it that does not is invalid."""
    scenarios = write_scenarios(tmp_path / "scenarios")
    held = Tools(scenarios=scenarios)
    assert NO_CHARACTER not in {plan.arm for plan in plan_study(["two_pasts_bad"], [FULL, NO_CHARACTER], [1], tools=held).plans}
    for file in scenarios.iterdir():
        file.write_text(file.read_text(encoding="utf-8").replace("character: held", "character: grows"), encoding="utf-8")
    days = []
    for name in ("two_pasts_good", "two_pasts_bad"):
        plan = Plan(scenario=name, arm="no_memory", seed=3)
        run_life(plan, held, tmp_path)
        run = load_run(plan, tmp_path)
        assert "character was not held as born, so memory was not the only way in which the past could act" in check_run(run)
        days.append(run.same_day)
    good, bad = days
    assert good != bad
    assert [one.situation.fact_texts for one in good] == [one.situation.fact_texts for one in bad]
