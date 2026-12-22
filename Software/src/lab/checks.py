"""Every run proves its own setup, from what it saved. A run that fails is invalid, with the reasons, and stays listed.

A single run shows that its switches did what they say. Runs together show that they met the same events: all arms of
one scenario and seed, and the twins of 'two pasts, same day' on their identical day.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Final

from src.inner_life.config import Settings
from src.inner_life.moment import ABOUT_NEEDS
from src.inner_life.store import SqliteStore
from src.inner_life.types import Memory, Moment, MoodState, NeedState

from .arms import FULL, WORDING, switches_of
from .run import Plan, Record, Study, Truth, load_record, load_truths, problem_of
from .stand_ins import STAND_IN

if TYPE_CHECKING:
    from src.inner_life.config import JudgeName

TWINS: Final = ("two_pasts_good", "two_pasts_bad")
UPBRINGINGS: Final = ("upbringing_good", "upbringing_neglected", "upbringing_helped")
RANDOM_REASON: Final = "chosen at random"  # what recall says of a memory that it drew
TINY: Final = 1e-9


@dataclass
class Run:
    """A finished run with everything it saved, and what is wrong with it."""

    plan: Plan
    record: Record
    moments: list[Moment]
    memories: list[Memory]
    truths: dict[int, Truth]  # by time in microseconds
    problems: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Whether nothing is wrong."""
        return not self.problems

    @property
    def same_day(self) -> list[Moment]:
        """Moments of the identical day; none when the scenario has no such day."""
        start = self.record.same_day_from
        return [moment for moment in self.moments if start and moment.time >= start]


@dataclass
class Checked:
    """All runs of a study: finished ones, valid or not, and those that are missing with the reason."""

    runs: list[Run]
    missing: dict[str, str]
    skipped: dict[str, str]


def load_run(plan: Plan, out: Path) -> Run | None:
    """Read a finished run, None when it is not finished."""
    path = plan.path(out)
    record = load_record(path)
    if record is None:
        return None
    with SqliteStore(path, plan.name) as store:
        return Run(plan, record, store.moments(), store.memories(), load_truths(path))


def check_study(out: Path) -> Checked:
    """Read every run of a study and check each, alone and beside the others."""
    study = Study.load(out)
    runs, missing = [], {}
    for plan in study.plans:
        if run := load_run(plan, out):
            run.problems += check_run(run)
            runs.append(run)
        else:
            missing[plan.name] = problem_of(plan.path(out))
    check_together(runs)
    return Checked(runs, missing, dict(study.skipped))


# ---------- one run ----------


def check_run(run: Run) -> list[str]:
    """Return everything that shows that a run was not what its plan says."""
    if not run.moments:
        return ["nothing happened in this life"]
    return [
        *_check_switches(run),
        *_check_memory(run),
        *_check_feeling(run),
        *_check_character(run),
        *_check_opinions(run),
        *_check_words(run),
        *_check_same_day(run),
    ]


def _check_switches(run: Run) -> list[str]:
    record, problems = run.record, []
    usual: JudgeName = "rules" if record.setup.switches.judge == "wording" else record.setup.switches.judge
    if record.plan != run.plan:
        problems.append(f"the file holds {record.plan.name}")
    if record.setup.switches != switches_of(run.plan.arm, usual, holds_character=record.setup.holds_character):
        problems.append("the saved switches are not those of the arm")
    if wrong := sum(moment.switches != record.setup.switches.model_dump() for moment in run.moments):
        problems.append(f"{wrong} moments had other switches than the run")
    return problems


def _check_memory(run: Run) -> list[str]:
    record, switches = run.record, run.record.setup.switches
    recalled = [item for moment in run.moments for item in moment.recalled]
    if not switches.memory:
        used = {
            "memories read": record.memory_reads,
            "memories written": record.memory_writes,
            "memories in the file": len(run.memories),
            "memories surfaced": len(recalled),
            "texts compared": record.calls["text model"].calls,
        }
        return [f"memory is off, yet {what}: {count}" for what, count in used.items() if count]
    problems = []
    if not record.memory_writes or not run.memories:
        problems.append("memory is on, but none was stored")
    elif len(run.memories) != record.memory_writes:
        problems.append(f"{record.memory_writes} memories were written and {len(run.memories)} are in the file")
    if not recalled:
        problems.append("recall is on, but no memory ever surfaced")
    drawn = [any(reason.startswith(RANDOM_REASON) for reason in item.reasons) for item in recalled]
    if any(drawn) != switches.shuffled_recall or (switches.shuffled_recall and not all(drawn)):
        problems.append("memories were not chosen in the way of this arm")
    if not switches.mood_bias and any(item.mood_bonus for item in recalled):
        problems.append("mood bias is off, yet memories got a mood bonus")
    return problems


def _check_feeling(run: Run) -> list[str]:
    switches, settings, moments = run.record.setup.switches, run.record.setup.settings, run.moments
    problems = []
    judged = [moment.judgement for moment in moments if moment.judgement]
    if switches.reasoning and len(judged) < len(moments):
        problems.append(f"reasoning is on, but {len(moments) - len(judged)} of {len(moments)} moments were not judged")
    if not switches.reasoning and judged:
        problems.append(f"reasoning is off, yet {len(judged)} moments were judged")
    if others := {judgement.judge for judgement in judged} - {run.record.judge}:
        problems.append(f"judged by {', '.join(sorted(others))} instead of {run.record.judge}")
    appraisals = [moment.appraisal for moment in moments if moment.appraisal]
    if bool(appraisals) != (switches.body or switches.reasoning):
        problems.append("a feeling where there should be none, or none where there should be one")
    if any(appraisal.gut for appraisal in appraisals) != switches.body:
        problems.append(f"body feeling is {'on, but never felt' if switches.body else 'off, yet felt'}")
    if not switches.body and any(_needs(moment) or _need_facts(moment) for moment in moments):
        problems.append("body feeling is off, yet needs were told")
    are_at_rest = all(_is_at_rest(moment.mood_before, _rest(moment, settings)) for moment in moments)
    if not switches.mood and not are_at_rest:
        problems.append("mood is off, yet a feeling was carried over")
    if switches.mood and are_at_rest:
        problems.append("mood is on, but nothing was ever carried over")
    reflections = sum(moment.reflection is not None for moment in moments)
    if switches.reflection and reflections < len(appraisals):
        problems.append(f"reflection is on, but {len(appraisals) - reflections} of {len(appraisals)} felt moments had none")
    if not switches.reflection and reflections:
        problems.append(f"reflection is off, yet it happened {reflections} times")
    return problems


def _check_character(run: Run) -> list[str]:
    is_on, problems = run.record.setup.switches.character, []
    if run.plan.scenario in TWINS and is_on:
        problems.append("character was not held as born, so memory was not the only way in which the past could act")
    has_changed = any(moment.traits or moment.character_steps for moment in run.moments)
    if has_changed and not is_on:
        problems.append("character is off, yet it changed")
    if is_on and not has_changed and run.moments[-1].time - run.moments[0].time > timedelta(days=2):
        problems.append("character is on, but nothing ever changed it")
    return problems


def _check_opinions(run: Run) -> list[str]:
    is_on, talks = run.record.setup.switches.opinions, [one for one in run.moments if one.situation.event.message is not None]
    if any(bool(one.heard) != is_on for one in talks):
        return [f"opinions are {'on, but words were not listened to' if is_on else 'off, yet words left an opinion'}"]
    return []


def _rest(moment: Moment, settings: Settings) -> tuple[float, float, float]:
    """Return the resting mood that a moment faded to."""
    return (moment.traits.rest if moment.traits else settings.temperament).values


def _check_words(run: Run) -> list[str]:
    problems = []
    silent = [moment.reply.reason if moment.reply else "no reply" for moment in run.moments if not (moment.reply and moment.reply.text)]
    if silent:
        problems.append(f"{len(silent)} moments without words, the first because: {silent[0]}")
    if notes := [note for moment in run.moments for note in moment.notes]:
        problems.append(f"{len(notes)} notes about failures, the first: {notes[0]}")
    problems += [f"the {part} failed {count.failed} times" for part, count in run.record.calls.items() if count.failed]
    return problems


def _check_same_day(run: Run) -> list[str]:
    """Check that the plant woke up at midnight with nothing but its memories and character."""
    if run.record.same_day_from is None:
        return []
    if not run.same_day:
        return ["nothing happened on the identical day"]
    problems = []
    if not _is_at_rest(run.same_day[0].mood_before, _rest(run.same_day[0], run.record.setup.settings)):
        problems.append("the identical day did not begin in the resting mood")
    if any("yesterday" in fact for moment in run.same_day for fact in moment.situation.fact_texts):
        problems.append("the identical day knew readings of the day before")
    return problems


def _is_at_rest(mood: MoodState, temperament: tuple[float, float, float]) -> bool:
    felt = [*mood.emotion.values, *(value - rest for value, rest in zip(mood.mood.values, temperament, strict=True))]
    return not mood.episodes and all(abs(value) < TINY for value in felt)


def _needs(moment: Moment) -> tuple[NeedState, ...]:
    return moment.situation.body.needs if moment.situation.body else ()


def _need_facts(moment: Moment) -> list[str]:
    return [fact for fact in moment.situation.fact_texts if fact.startswith(ABOUT_NEEDS)]


# ---------- runs together ----------


def events_of(moments: Iterable[Moment]) -> tuple[Hashable, ...]:
    """Return what happened, without what arms may differ in: facts that tell of needs, which body feeling adds."""
    return tuple(
        (
            moment.id,
            moment.time,
            moment.situation.event.kind,
            moment.situation.event.message,
            tuple((cause.sensor, cause.value, cause.previous) for cause in moment.situation.event.causes),
            tuple(fact.text for fact in moment.situation.event.facts if not fact.text.startswith(ABOUT_NEEDS)),
        )
        for moment in moments
    )


def check_together(runs: Sequence[Run]) -> None:
    """Compare runs that must have something in common, and add a problem to each that differs from the most."""
    _compare(runs, _whole_study, lambda run: run.record.setup.code, "it was made by other code than the rest")
    _compare(
        [run for run in runs if run.plan.arm != WORDING],
        _whole_study,
        lambda run: (run.record.judge, run.record.setup.model, run.record.setup.embedder),
        "another judge, language model or text model than the rest",
    )
    _compare(
        runs,
        _whole_study,
        lambda run: (run.record.setup.settings.model_dump_json(), run.record.setup.comfort.model_dump_json()),
        "other settings than the rest",
    )
    for what, value in (("surroundings", lambda run: run.record.environment), ("events", lambda run: events_of(run.moments))):
        _compare(
            runs,
            lambda run: (run.plan.scenario, run.plan.seed),
            value,
            f"other {what} than the other arms of this scenario and seed",
        )
    for one, other in (*twins(runs), *upbringings(runs)):
        _compare_twins(one, other)


def twins(runs: Iterable[Run]) -> list[tuple[Run, Run]]:
    """Return the pairs of 'two pasts, same day', the good past first."""
    return _pairs(runs, TWINS)


def upbringings(runs: Iterable[Run]) -> list[tuple[Run, Run]]:
    """Return every two lives of 'two upbringings' that have arm and seed in common, in the order of UPBRINGINGS."""
    return _pairs(runs, UPBRINGINGS)


def _pairs(runs: Iterable[Run], scenarios: Sequence[str]) -> list[tuple[Run, Run]]:
    found: dict[Hashable, dict[str, Run]] = defaultdict(dict)
    for run in runs:
        if run.plan.scenario in scenarios:
            found[run.plan.arm, run.plan.seed, run.plan.repeat][run.plan.scenario] = run
    pairs = list(combinations(scenarios, 2))
    return [(lives[one], lives[other]) for lives in found.values() for one, other in pairs if one in lives and other in lives]


def _whole_study(_: Run) -> str:
    return "all runs"


def _compare_twins(good: Run, bad: Run) -> None:
    problem, switches = None, good.record.setup.switches
    has_stand_in, has_a_way = good.record.setup.model.startswith(STAND_IN), switches.memory or switches.character
    if good.record.same_day != bad.record.same_day or good.record.same_day is None:
        problem = "its twin had other surroundings on the identical day"
    elif events_of(good.same_day) != events_of(bad.same_day):
        problem = "its twin had other events on the identical day"
    elif has_stand_in and not has_a_way and good.same_day != bad.same_day:
        # Stand-ins always answer the same, so any difference has come from the past by a forbidden way
        problem = "without memory and character it still differs from its twin on the identical day"
    if problem:
        good.problems.append(problem)
        bad.problems.append(problem)


def _compare(runs: Sequence[Run], group: Callable[[Run], Hashable], value: Callable[[Run], Hashable], problem: str) -> None:
    groups: dict[Hashable, list[Run]] = defaultdict(list)
    for run in sorted(runs, key=lambda run: run.plan.arm != FULL):  # so that the full arm decides a tie
        groups[group(run)].append(run)
    for members in groups.values():
        values = [value(run) for run in members]
        usual = Counter(values).most_common(1)[0][0]
        for run, found in zip(members, values, strict=True):
            if found != usual:
                run.problems.append(problem)
