"""The numbers of the report, checked by hand, and one small study from start to report."""

import csv
from datetime import UTC, datetime, timedelta
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.inner_life.store import to_micros
from src.inner_life.types import Pad
from src.lab.analyse import (
    FEWEST_SEEDS,
    Comparison,
    Results,
    analyse,
    by_seed,
    compare,
    holm,
    interval,
    is_stuck,
    measures_of_twins,
    rank_correlation,
    sign_flip_p,
    verdict,
)
from src.lab.arms import FULL, WORDING
from src.lab.run import Plan, Tools, Truth, plan_study, run_study

from .small import write_scenarios

NAN = math.nan


def test_rank_correlation():
    assert rank_correlation([1, 2, 3], [10, 20, 400]) == pytest.approx(1)
    assert rank_correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert rank_correlation([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833)  # by hand: 4.5 / sqrt(4.5 * 5)
    assert math.isnan(rank_correlation([1, 1, 1], [1, 2, 3]))
    assert math.isnan(rank_correlation([1, 2], [1, 2]))


def test_sign_flips():
    assert sign_flip_p([1, 1, 1]) == 2 / 8
    assert sign_flip_p([1.0] * 10) == 2 / 1024
    assert sign_flip_p([1, -1]) == 1
    assert sign_flip_p([0, 0, 0]) == 1
    assert 0 < sign_flip_p([1.0] * 20) < 0.01


def test_too_few_seeds_can_never_give_a_claim():
    assert 4 * sign_flip_p([1.0] * (FEWEST_SEEDS - 1)) > 0.05
    assert 4 * sign_flip_p([1.0] * FEWEST_SEEDS) < 0.05


def test_holm():
    corrected = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": NAN})
    assert corrected["a"] == pytest.approx(0.03)
    assert corrected["c"] == corrected["b"] == pytest.approx(0.06)
    assert math.isnan(corrected["d"])


def test_interval_holds_the_mean_and_needs_two_seeds():
    low, high = interval([1, 2, 3, 4])
    assert 1 <= low < 2.5 < high <= 4
    assert interval([2, 2, 2]) == (2, 2)
    assert math.isnan(interval([1])[0])


def test_arms_are_compared_on_what_both_have():
    values = {FULL: {1: {"a": 1.0, "b": 9.0}, 2: {"a": 3.0}}, "no_memory": {1: {"a": 2.0, "b": NAN}, 3: {"a": 50.0}}}
    results = Results({"tone_follows_feeling": values}, {})
    assert by_seed(results, "tone_follows_feeling", FULL, beside="no_memory") == {1: 1.0}
    (only,) = [one for one in compare(results) if one.arm == "no_memory"]
    assert (only.seeds, only.full, only.other, only.difference) == (1, 1.0, 2.0, 1.0)


def last_day(pleasure: float, wellbeing: list[float]) -> SimpleNamespace:
    """A run of a day with one truth and one moment per hour."""
    times = [datetime(2026, 4, 13, tzinfo=UTC) + timedelta(hours=hour) for hour in range(24)]
    return SimpleNamespace(
        truths={to_micros(time): Truth(overall=wellbeing[place % len(wellbeing)], wellbeing={}) for place, time in enumerate(times)},
        moments=[SimpleNamespace(time=time, feeling=Pad(pleasure=pleasure)) for time in times],
    )


def test_only_a_plant_that_is_well_all_day_can_be_stuck():
    assert is_stuck(last_day(-0.3, [0.95])) == 1
    assert is_stuck(last_day(0.1, [0.95])) == 0
    assert math.isnan(is_stuck(last_day(-0.3, [0.5])))
    # Well on average, because nights are fine, but too dark for a third of the day: feeling bad is right then
    assert math.isnan(is_stuck(last_day(-0.3, [0.65, 0.95, 0.95])))


def test_twins_show_which_past_made_the_day_better():
    start = datetime(2026, 4, 21, tzinfo=UTC)

    def twin(*pleasures: float) -> SimpleNamespace:
        day = [SimpleNamespace(feeling=Pad(pleasure=pleasure), reply=None, recalled=()) for pleasure in pleasures]
        return SimpleNamespace(same_day=day, record=SimpleNamespace(same_day_from=start))

    found = measures_of_twins(twin(0.3, 0.1, 0.0), twin(0.0, 0.2, 0.0))
    assert found["twins_feel"] == pytest.approx(0.4 / 3)  # both directions count
    assert found["twins_pleasure"] == pytest.approx(0.2 / 3)  # they cancel
    assert found["twins_largest"] == pytest.approx(0.3)


def test_what_may_be_claimed():
    one = Comparison("twins_feel", "no_memory", 10, 0.5, 0.1, -0.4, -0.5, -0.3, -2, 0.002, 0.008, 0.1)
    assert verdict(one, has_stand_ins=False) == "differs"
    assert verdict(one, has_stand_ins=True) == "none: stand-ins"
    assert verdict(one._replace(seeds=3), has_stand_ins=False) == "none: too few seeds"
    assert verdict(one._replace(noise=0.4), has_stand_ins=False) == "none: within noise"
    assert verdict(one._replace(noise=NAN), has_stand_ins=False) == "none: noise not measured"
    assert verdict(one._replace(p_corrected=0.2), has_stand_ins=False) == "no difference shown"


def test_a_small_study_from_start_to_report(tmp_path: Path):
    tools, out = Tools(scenarios=write_scenarios(tmp_path / "scenarios")), tmp_path / "out"
    study = plan_study(["two_pasts_good", "two_pasts_bad"], [FULL, "no_memory", WORDING], [1, 3], repeats=1, tools=tools)
    assert run_study(study, tools, out, processes=2) == {}
    lost = Plan(scenario="two_pasts_good", arm=FULL, seed=1, repeat=1)
    lost.path(out).unlink()
    text = analyse(out).read_text(encoding="utf-8")
    assert "Made with stand-ins" in text
    assert "Skipped arms: wording_judge" in text
    assert f"| {lost.name} | missing | was never started |" in text
    assert "none: stand-ins" in text
    with (out / "twins.csv").open(encoding="utf-8") as file:
        twins = list(csv.DictReader(file))
    without = [row for row in twins if row["arm"] == "no_memory"]
    assert len(without) == 2
    assert all(float(row[name]) == 0 for row in without for name in ("twins_feel", "twins_tone", "twins_words"))
    assert any(float(row["twins_feel"]) > 0 for row in twins if row["arm"] == FULL)
    with (out / "runs.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == len(study.plans)
    with (out / "comparisons.csv").open(encoding="utf-8") as file:
        noise = [row["noise"] for row in csv.DictReader(file) if row["measure"] == "twins_feel"]
    assert [float(value) for value in noise] == [0.0]  # stand-ins repeat themselves exactly
