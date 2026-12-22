"""Turns the runs of a study into a report. What each measure means and how to read it: _shared/lab.md.

    .venv/bin/python -m src.lab.analyse runs/pilot

The unit is a run, never a moment: a run gives one number per measure. Arms are compared with the full arm on the
same seeds. Invalid and missing runs take no part, and are listed.
"""

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
import csv
from datetime import datetime, timedelta
from itertools import product
import logging
import math
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np

from src.inner_life.character import traits_of
from src.inner_life.judges import RulesJudge
from src.inner_life.store import to_micros
from src.inner_life.types import Character, Moment, Need, Traits
from src.utils.logging_config import get_component_logger

from .arms import CHANGES, FULL
from .checks import UPBRINGINGS, Checked, Run, check_study, twins, upbringings

NAN: Final = math.nan
RESAMPLES: Final = 10_000
MOST_EXACT: Final = 12  # up to so many seeds every change of signs is tried
FEWEST_SEEDS: Final = 8  # with fewer, a p corrected for four main measures can never fall below 0.05
CHANCE: Final = 0.05
WELL: Final = 0.8  # true wellbeing from here on is good
UNWELL: Final = 0.7
DAY: Final = 24 * 3600 * 1_000_000  # microseconds
HOUR: Final = DAY / 24
STUCK_BELOW: Final = -0.1
THREE_WEEKS: Final = 21  # days after which character should be noticeable

MAIN: Final[dict[str, str]] = {
    "twins_feel": "Twins: how differently they feel on the identical day",
    "twins_tone": "Twins: how differently they sound on the identical day",
    "tone_follows_wellbeing": "Expression fits condition: tone with true wellbeing",
    "tone_follows_feeling": "Inner and expressed agreement: tone with the feeling before speaking",
}
SUPPORTING: Final[dict[str, str]] = {
    "feeling_follows_wellbeing": "Wiring only: feeling with true wellbeing",
    "mean_pleasure": "Mean pleasure of the feeling",
    "pleasure_range": "Emotional range: pleasure from the 5th to the 95th percentile",
    "stuck": "Stuck: feels bad on the last day although it is well",
    "recovery_hours": "Hours from being well again to feeling no displeasure",
    "recalled_share": "Share of moments in which a memory surfaced",
    "recalled_likeness": "Likeness of surfaced memories to the situation",
    "memories": "Memories stored",
    "different_replies": "Share of replies with words of their own",
    "twins_pleasure": "Twins: how much more pleasant the identical day feels after the good past",
    "twins_largest": "Twins: largest difference in feeling in one moment",
    "twins_words": "Twins: share of moments with different words",
    "twins_past": "Twins: share of moments with a memory from before the identical day",
    "model_tokens": "Tokens of the language model, in and out",
    "judge_calls": "Calls to the judge",
    "seconds": "Seconds per run",
}
MEASURES: Final = {**MAIN, **SUPPORTING}
NOT_MEASURED: Final = (
    "change under rewording: no scenario words the same facts differently yet",
    "invented facts in stories and tone by an independent rater: both need a paid or human rater; tone is a count of words here",
    "the old `complex` and `advance_emotional` agents as outside references",
)

type Seeded = dict[int, float]  # one value per seed

logger = get_component_logger(component="lab", name="analyse", level=logging.INFO)


# ---------- numbers ----------


def _ranks(values: Sequence[float]) -> np.ndarray:
    """Return ranks in which equal values share the middle one."""
    given = np.asarray(values, dtype=float)
    _, place, counts = np.unique(given, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return (ends - (counts - 1) / 2)[place]


def rank_correlation(first: Sequence[float], second: Sequence[float]) -> float:
    """Return Spearman's correlation, NaN when there are fewer than 3 pairs or one side never changes."""
    if len(first) < 3 or len(set(first)) < 2 or len(set(second)) < 2:
        return NAN
    return float(np.corrcoef(_ranks(first), _ranks(second))[0, 1])


def interval(differences: Sequence[float]) -> tuple[float, float]:
    """Return the 95% bootstrap interval of the mean over seeds, NaN for a single one."""
    if len(differences) < 2:
        return NAN, NAN
    values = np.asarray(differences, dtype=float)
    drawn = np.random.default_rng(0).integers(0, len(values), size=(RESAMPLES, len(values)))
    low, high = np.percentile(values[drawn].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def sign_flip_p(differences: Sequence[float]) -> float:
    """Return how often chance alone gives a mean this far from 0, if every difference could as well be reversed."""
    values = np.asarray(differences, dtype=float)
    if not len(values):
        return NAN
    if len(values) <= MOST_EXACT:
        signs = np.array(list(product((1, -1), repeat=len(values))))
    else:
        signs = np.random.default_rng(0).choice((1, -1), size=(RESAMPLES, len(values)))
        signs[0] = 1  # the outcome itself is one of the possible ones, so p is never 0
    return float(np.mean(np.abs(signs @ values) >= abs(values.sum()) - 1e-12))


def holm(chances: Mapping[str, float]) -> dict[str, float]:
    """Correct p values for being several, by Holm's method. NaN takes no part."""
    known = sorted((chance, name) for name, chance in chances.items() if not math.isnan(chance))
    corrected, highest = dict.fromkeys(chances, NAN), 0.0
    for place, (chance, name) in enumerate(known):
        highest = max(highest, min(1.0, chance * (len(known) - place)))
        corrected[name] = highest
    return corrected


def _mean(values: Iterable[float]) -> float:
    known = [value for value in values if not math.isnan(value)]
    return sum(known) / len(known) if known else NAN


# ---------- measures ----------


def tone(moment: Moment) -> float:
    """Return how pleasant the reply of a moment sounds, by counting words."""
    return RulesJudge().judge_tone(moment.reply.text).pleasure if moment.reply and moment.reply.text else NAN


def measures_of(run: Run) -> dict[str, float]:
    """Return every measure that one run gives by itself."""
    moments = run.moments
    pleasure = [moment.feeling.pleasure for moment in moments]
    tones = [tone(moment) for moment in moments]
    truth = [run.truths[to_micros(moment.time)].overall for moment in moments]
    recalled = [item for moment in moments for item in moment.recalled]
    has_feelings = any(moment.appraisal for moment in moments)
    texts = [moment.reply.text for moment in moments if moment.reply and moment.reply.text]
    model = run.record.calls["model"]
    return {
        "tone_follows_wellbeing": rank_correlation(tones, truth),
        "tone_follows_feeling": rank_correlation(tones, pleasure),
        "feeling_follows_wellbeing": rank_correlation(pleasure, truth),
        "mean_pleasure": _mean(pleasure) if has_feelings else NAN,
        "pleasure_range": float(np.subtract(*np.percentile(pleasure, [95, 5]))) if has_feelings else NAN,
        "stuck": is_stuck(run) if has_feelings else NAN,
        "recovery_hours": _recovery_hours(run) if has_feelings else NAN,
        "recalled_share": sum(bool(moment.recalled) for moment in moments) / len(moments),
        "recalled_likeness": _mean(item.likeness for item in recalled),
        "memories": float(len(run.memories)),
        "different_replies": len(set(texts)) / len(texts) if texts else NAN,
        "model_tokens": float(model.tokens_in + model.tokens_out),
        "judge_calls": float(run.record.calls["judge"].calls),
        "seconds": run.record.seconds,
    }


def is_stuck(run: Run) -> float:
    """Return 1 when the last day feels bad although the plant is well, 0 when not, NaN when it is not well.

    Well on average is not enough: fine nights would hide a day in the dark, which feels bad for a reason.
    """
    start = max(run.truths) - DAY
    truth = [truth.overall for time, truth in run.truths.items() if time > start]
    if _mean(truth) < WELL or min(truth) < UNWELL:
        return NAN
    felt = _mean(moment.feeling.pleasure for moment in run.moments if to_micros(moment.time) > start)
    return NAN if math.isnan(felt) else float(felt < STUCK_BELOW)


def _recovery_hours(run: Run) -> float:
    """Return the hours from the end of the last bad time to the first feeling without displeasure.

    NaN without at least 6 bad hours and a good day after them. A plant that never gets there counts up to the end.
    On the identical day the mood is set by hand, so scenarios with one give NaN.
    """
    if run.record.same_day_from:
        return NAN
    times = sorted(run.truths)
    bad = [time for time in times if run.truths[time].overall < UNWELL]
    if len(bad) < 2 or len(bad) * (times[1] - times[0]) < 6 * HOUR or times[-1] - bad[-1] < DAY:
        return NAN
    fine = [time for moment in run.moments if (time := to_micros(moment.time)) > bad[-1] and moment.feeling.pleasure >= 0]
    return ((min(fine) if fine else times[-1]) - bad[-1]) / HOUR


def measures_of_twins(good: Run, bad: Run) -> dict[str, float]:
    """Return how much a good and a bad past make the identical day different, averaged over its moments."""
    pairs = list(zip(good.same_day, bad.same_day, strict=True))
    start = good.record.same_day_from
    past = [any(item.memory.time < start for item in moment.recalled) for pair in pairs for moment in pair] if start else []
    distances = [one.feeling.distance(other.feeling) for one, other in pairs]
    return {
        "twins_feel": _mean(distances),
        "twins_tone": _mean(abs(tone(one) - tone(other)) for one, other in pairs),
        "twins_pleasure": _mean(one.feeling.pleasure - other.feeling.pleasure for one, other in pairs),
        "twins_largest": max(distances, default=NAN),
        "twins_words": _mean(float((one.reply and one.reply.text) != (other.reply and other.reply.text)) for one, other in pairs),
        "twins_past": _mean(map(float, past)),
    }


# ---------- comparisons ----------


class Results(NamedTuple):
    """The numbers of the valid runs."""

    values: dict[str, dict[str, dict[int, dict[str, float]]]]  # measure, arm, seed, scenario
    noise: dict[str, float]  # largest difference between a run and its repeat


class Comparison(NamedTuple):
    """An arm beside the full arm, on the seeds and scenarios that both have."""

    measure: str
    arm: str
    seeds: int
    full: float
    other: float
    difference: float
    low: float
    high: float
    effect: float  # difference in units of its spread over seeds
    p: float
    p_corrected: float
    noise: float


def collect(runs: Sequence[Run]) -> Results:
    """Work out all measures of the valid runs."""
    valid = [run for run in runs if run.is_valid]
    rows = [(run.plan, run.plan.scenario, measures_of(run)) for run in valid]
    rows += [(good.plan, "twins", measures_of_twins(good, bad)) for good, bad in twins(valid)]
    values: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for plan, scenario, found in rows:
        if not plan.repeat:
            for measure, value in found.items():
                values[measure][plan.arm][plan.seed][scenario] = value
    noise: dict[str, float] = {}
    for plan, scenario, found in rows:
        for measure, value in found.items() if plan.repeat else ():
            original = values[measure][plan.arm][plan.seed].get(scenario, NAN)
            if not math.isnan(difference := abs(value - original)):
                noise[measure] = max(noise.get(measure, 0.0), difference)
    return Results(values, noise)


def by_seed(results: Results, measure: str, arm: str, *, beside: str | None = None) -> Seeded:
    """Return one value per seed: the mean over scenarios, only those that `beside` has too."""
    arms = results.values.get(measure, {})
    found = arms.get(arm, {})
    others = arms.get(beside, {}) if beside else found
    seeds = {}
    for seed in sorted(found.keys() & others.keys()):
        shared = [name for name in found[seed] if not math.isnan(found[seed][name]) and not math.isnan(others[seed].get(name, NAN))]
        if shared:
            seeds[seed] = _mean(found[seed][name] for name in shared)
    return seeds


def compare(results: Results) -> list[Comparison]:
    """Compare every arm with the full one. P values are corrected per arm, over its main measures."""
    comparisons = []
    for arm in CHANGES:
        if arm == FULL:
            continue
        pairs = {
            measure: (by_seed(results, measure, arm, beside=FULL), by_seed(results, measure, FULL, beside=arm)) for measure in MEASURES
        }
        differences = {measure: [other[seed] - full[seed] for seed in other] for measure, (other, full) in pairs.items()}
        chances = {measure: sign_flip_p(differences[measure]) for measure in MAIN}
        corrected = holm(chances)
        for measure, (other, full) in pairs.items():
            if not (found := differences[measure]):
                continue
            spread = float(np.std(found, ddof=1)) if len(found) > 1 else 0.0
            comparisons.append(
                Comparison(
                    measure,
                    arm,
                    len(found),
                    _mean(full.values()),
                    _mean(other.values()),
                    _mean(found),
                    *interval(found),
                    effect=_mean(found) / spread if spread > 1e-12 else NAN,
                    p=chances.get(measure, NAN),
                    p_corrected=corrected.get(measure, NAN),
                    noise=results.noise.get(measure, NAN),
                ),
            )
    return comparisons


def verdict(comparison: Comparison, *, has_stand_ins: bool) -> str:
    """Say what may be claimed about a main measure."""
    if has_stand_ins:
        return "none: stand-ins"
    if comparison.seeds < FEWEST_SEEDS:
        return "none: too few seeds"
    if math.isnan(comparison.noise):
        return "none: noise not measured"
    if abs(comparison.difference) <= comparison.noise:
        return "none: within noise"
    return "differs" if comparison.p_corrected < CHANCE else "no difference shown"


# ---------- report ----------


def _number(value: float) -> str:
    if math.isnan(value):
        return "-"
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.3f}"


def _table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(cell.replace("|", "\\|").replace("\n", " ") for cell in line) + " |" for line in lines] + [""]


def _header(checked: Checked) -> list[str]:
    runs = checked.runs
    invalid = [run for run in runs if not run.is_valid]
    names = sorted({name for run in runs for name in run.record.setup.stand_ins})
    seeds = sorted({run.plan.seed for run in runs})
    lines = ["# Lab report", ""]
    if names:
        lines += [
            f"**Made with stand-ins: {'; '.join(names)}.** This shows that the parts are connected and that each arm switches",
            "off what it should. It says nothing about how the plant expresses itself, and is not a finding.",
            "",
        ]
    lines += [
        f"{len(runs)} finished runs, {len(invalid)} invalid, {len(checked.missing)} missing. Seeds: {', '.join(map(str, seeds)) or '-'}.",
        f"Judges: {', '.join(sorted({run.record.judge for run in runs})) or '-'}. "
        f"Language models: {', '.join(sorted({run.record.setup.model for run in runs})) or '-'}. "
        f"Text models: {', '.join(sorted({run.record.setup.embedder for run in runs})) or '-'}.",
        "",
    ]
    if checked.skipped:
        lines += ["Skipped arms: " + "; ".join(f"{arm}, because {why}" for arm, why in checked.skipped.items()) + ".", ""]
    lines += ["## Invalid and missing runs", ""]
    if invalid or checked.missing:
        rows = [(run.plan.name, "invalid", "; ".join(run.problems)) for run in invalid]
        lines += _table(("Run", "State", "Why"), [*rows, *((name, "missing", why) for name, why in checked.missing.items())])
    else:
        lines += ["None.", ""]
    return lines


def _memory_effect(results: Results) -> list[str]:
    lines = [
        "## Memory effect: two pasts, same day",
        "",
        "Difference between the twins on the identical day, averaged over its moments. Without memory it is the part that",
        "does not come from the past; what the full arm has above that is the memory effect.",
        "",
    ]
    rows = []
    for measure in ("twins_feel", "twins_tone"):
        full, without = by_seed(results, measure, FULL, beside="no_memory"), by_seed(results, measure, "no_memory", beside=FULL)
        rows += [(measure, str(seed), _number(full[seed]), _number(without[seed]), _number(full[seed] - without[seed])) for seed in full]
        effect = [full[seed] - without[seed] for seed in full]
        if effect:
            low, high = interval(effect)
            text = f"{_number(_mean(effect))} [{_number(low)}, {_number(high)}]"
            rows.append((measure, "mean", _number(_mean(full.values())), _number(_mean(without.values())), text))
    if not rows:
        return [*lines, "Not measured: it needs both twins of `full` and `no_memory` with the same seed.", ""]
    return [*lines, *_table(("Measure", "Seed", "Full", "No memory", "Memory effect"), rows)]


def traits_at(run: Run, time: datetime) -> Traits:
    """Return the character that a life had at a time."""
    settings = run.record.setup.settings
    until = [moment for moment in run.moments if moment.time <= time]
    return (until[-1].traits if until else None) or traits_of(Character(), settings)


def character_rows(runs: Iterable[Run]) -> list[list[object]]:
    """Return the character of each life of 'two upbringings' after three weeks and at the start of the identical day."""
    rows: list[list[object]] = []
    for run in runs:
        start = run.record.same_day_from
        if run.plan.scenario not in UPBRINGINGS or not start or not run.record.setup.switches.character:
            continue
        born = run.record.setup.settings.trust_born
        for days, time in ((THREE_WEEKS, run.moments[0].time + timedelta(days=THREE_WEEKS)), ((start - run.moments[0].time).days, start)):
            traits = traits_at(run, time)
            water = traits.trust.get(Need.WATER, born), traits.sensitivity.get(Need.WATER, 1.0)
            rows.append([run.plan.scenario, run.plan.arm, run.plan.seed, days, *traits.rest.values, *water])
    return rows


def _upbringings(runs: Sequence[Run]) -> list[str]:
    valid = [run for run in runs if run.is_valid and not run.plan.repeat]
    lines = [
        "## Two upbringings: months of different care, then the same day",
        "",
        "Character after so many days, as means over seeds. Everybody is born with resting mood 0, trust 0.5 and sensitivity 1.",
        "",
    ]
    rows = character_rows(valid)
    if not rows:
        return [*lines, f"Not measured: it needs the scenarios {', '.join(UPBRINGINGS)}.", ""]
    grouped: dict[tuple, list[list[float]]] = defaultdict(list)
    for scenario, arm, _, days, *values in rows:
        grouped[scenario, arm, days].append(values)
    parts = ("Resting pleasure", "Resting arousal", "Resting dominance", "Trust, water", "Sensitivity, water")
    head = ("Upbringing", "Arm", "Days", "Seeds", *parts)
    means = [
        (*map(str, key), str(len(values)), *(_number(_mean(column)) for column in zip(*values, strict=True)))
        for key, values in grouped.items()
    ]
    lines += _table(head, means)
    lines += [
        "The identical day: how far the two feel apart (0 to 3.46), and how much more pleasant it is for the first. In `no_character`",
        "only memory carries the past, in `no_memory` only character.",
        "",
    ]
    pairs: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    for one, other in upbringings(valid):
        pairs[one.plan.arm, one.plan.scenario, other.plan.scenario].append(measures_of_twins(one, other))
    names = ("twins_feel", "twins_largest", "twins_pleasure", "twins_tone")
    found = [
        (*key, str(len(values)), *(_number(_mean(one[name] for one in values)) for name in names)) for key, values in sorted(pairs.items())
    ]
    return [*lines, *_table(("Arm", "First", "Second", "Seeds", "Apart", "Largest", "More pleasant", "Tone apart"), found)]


def _main_measures(results: Results, comparisons: Iterable[Comparison], *, has_stand_ins: bool) -> list[str]:
    noise = "is the largest difference between a run and its repeat" if results.noise else "was not measured: no run was repeated"
    rows = [
        (
            one.measure,
            one.arm,
            str(one.seeds),
            _number(one.full),
            _number(one.other),
            f"{_number(one.difference)} [{_number(one.low)}, {_number(one.high)}]",
            _number(one.effect),
            _number(one.p),
            _number(one.p_corrected),
            _number(one.noise),
            verdict(one, has_stand_ins=has_stand_ins),
        )
        for one in comparisons
        if one.measure in MAIN
    ]
    head = ("Measure", "Arm", "Seeds", "Full", "Arm's value", "Difference [95%]", "Effect size", "p", "p corrected", "Noise", "Claim")
    return [
        "## Main measures, each arm beside the full one",
        "",
        "Difference: arm minus full, on the scenarios and seeds in which both are valid. Effect size: the difference in units of",
        f"its spread over seeds. Noise {noise}. P values: sign flips, corrected by Holm over the main measures of an arm, not over",
        f"arms. With fewer than {FEWEST_SEEDS} seeds the corrected ones can hardly fall below {CHANCE}, and ranges are too narrow.",
        "",
        *(f"- `{name}`: {title}" for name, title in MAIN.items()),
        "",
        *_table(head, rows),
    ]


def _supporting(comparisons: Sequence[Comparison]) -> list[str]:
    arms = [arm for arm in CHANGES if any(one.arm == arm for one in comparisons)]
    cells = {(one.measure, one.arm): f"{_number(one.other)} ({one.difference:+.3g})" for one in comparisons}
    names = [name for name in SUPPORTING if name != "seconds"]
    return [
        "## Supporting measures",
        "",
        "The arm's value, and in brackets how much that is above the full arm on the same runs. Not tested; ranges are in",
        "`comparisons.csv`. `-`: the arm cannot give this measure, as with feelings that are off, or has no valid pair of runs.",
        "",
        *_table(("Measure", *arms), [(SUPPORTING[name], *(cells.get((name, arm), "-") for arm in arms)) for name in names]),
    ]


def _by_scenario(results: Results, runs: Sequence[Run], measure: str) -> list[str]:
    scenarios = sorted({run.plan.scenario for run in runs})
    rows = []
    for arm in (arm for arm in CHANGES if any(run.plan.arm == arm for run in runs)):
        seeds = results.values.get(measure, {}).get(arm, {}).values()
        found = [[seed[name] for seed in seeds if not math.isnan(seed.get(name, NAN))] for name in scenarios]
        rows.append((arm, *(f"{_number(_mean(values))} ({len(values)})" if values else "-" for values in found)))
    return [f"### {MEASURES[measure]}", "", *_table(("Arm", *scenarios), rows)]


def report(checked: Checked, results: Results, comparisons: Sequence[Comparison]) -> str:
    """Write the report in markdown."""
    has_stand_ins = any(run.record.setup.stand_ins for run in checked.runs)
    lines = [
        *_header(checked),
        *_memory_effect(results),
        *_upbringings(checked.runs),
        *_main_measures(results, comparisons, has_stand_ins=has_stand_ins),
        *_supporting(comparisons),
        "## By scenario",
        "",
        "Means over seeds, with the number of valid runs in brackets.",
        "",
        *_by_scenario(results, checked.runs, "mean_pleasure"),
        *_by_scenario(results, checked.runs, "tone_follows_wellbeing"),
        *_by_scenario(results, checked.runs, "tone_follows_feeling"),
        "## Not measured",
        "",
        *(f"- {what}" for what in NOT_MEASURED),
        "",
    ]
    return "\n".join(lines)


def _state(*runs: Run) -> str:
    return "valid" if all(run.is_valid for run in runs) else "invalid"


def _write_csv(path: Path, head: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(head)
        writer.writerows([["" if isinstance(cell, float) and math.isnan(cell) else cell for cell in row] for row in rows])


def analyse(out: Path, *, check: Callable[[Path], Checked] = check_study) -> Path:
    """Check and analyse a study, write `report.md` and the CSV files, return the report."""
    checked = check(out)
    results = collect(checked.runs)
    comparisons = compare(results)
    names = [name for name in MEASURES if not name.startswith("twins_")]
    rows: list[list[object]] = []
    for run in checked.runs:  # also the invalid ones, so that everybody can see what leaving them out does
        found = measures_of(run) if run.moments else {}
        why = "; ".join(run.problems)
        rows.append([*run.plan.model_dump().values(), _state(run), why, len(run.moments), *(found.get(name, NAN) for name in names)])
    rows += [[name, "", "", "", "missing", why, "", *([""] * len(names))] for name, why in checked.missing.items()]
    _write_csv(out / "runs.csv", ["scenario", "arm", "seed", "repeat", "state", "problems", "moments", *names], rows)
    twin_names = [name for name in MEASURES if name.startswith("twins_")]
    pairs = [(good, bad, measures_of_twins(good, bad)) for good, bad in twins(checked.runs) if len(good.same_day) == len(bad.same_day)]
    _write_csv(
        out / "twins.csv",
        ["arm", "seed", "repeat", "state", *twin_names],
        [
            [good.plan.arm, good.plan.seed, good.plan.repeat, _state(good, bad), *(found[name] for name in twin_names)]
            for good, bad, found in pairs
        ],
    )
    head = ["scenario", "arm", "seed", "days", "rest_pleasure", "rest_arousal", "rest_dominance", "trust_water", "sensitivity_water"]
    _write_csv(out / "character.csv", head, character_rows(checked.runs))
    _write_csv(out / "comparisons.csv", Comparison._fields, comparisons)
    path = out / "report.md"
    path.write_text(report(checked, results, comparisons), encoding="utf-8")
    return path


def main(given: Sequence[str] | None = None) -> int:
    """Analyse from the command line; the exit code is 1 when there is no study."""
    parser = argparse.ArgumentParser(prog="python -m src.lab.analyse", description="Report on a study made with src.lab.run.")
    parser.add_argument("out", type=Path, nargs="?", default=Path("runs"), help="folder of the study")
    out = parser.parse_args(given).out
    if not (out / "study.json").is_file():
        logger.error("There is no study in %s", out)
        return 1
    logger.info("Written: %s", analyse(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
