"""Lives simulated lives, one file each: a scenario, an arm and a seed. How to use it: _shared/lab.md.

    .venv/bin/python -m src.lab.run --out runs/pilot --seeds 101 102 103

Free stand-ins do the judging and the talking unless `--paid` is given. The caretaker never reacts to the plant and
the plant always answers, so all arms of a scenario and seed meet the same events.

A run is finished once its record is in its file, which is the last thing written. Anything else is done again.
"""

import argparse
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import logging
from multiprocessing import get_context
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Final, NamedTuple

from pydantic import AwareDatetime, Field

from src.inner_life.claude_model import HAIKU, ClaudeModel, load_claude_key
from src.inner_life.config import Comfort, Settings, Switches
from src.inner_life.judges import JevJudge, RecordingJudge, RulesJudge, WordingJudge, load_jev_key
from src.inner_life.judges.jev import JEV_MODEL
from src.inner_life.judges.wording import Classifier
from src.inner_life.moment import Life
from src.inner_life.ports import Embedder, Judge, LanguageModel, LifeStore
from src.inner_life.senses import read_message, with_shocks
from src.inner_life.store import MODEL_FILES, LocalEmbedder, SqliteStore, to_micros
from src.inner_life.types import Need, Shape
from src.utils.logging_config import get_component_logger

from .arms import CHANGES, FULL, NO_CHARACTER, WORDING, switches_of
from .same_day import SameDayStore
from .simulator import Scenario, Simulator, Step
from .stand_ins import STAND_IN, Calls, CountedEmbedder, CountedJudge, CountedModel, StandInEmbedder, StandInModel

SOFTWARE: Final = Path(__file__).resolve().parents[2]
SCENARIOS: Final = Path("configs/scenarios")
USUAL_SCENARIOS: Final = ("good_week", "bad_week", "two_pasts_good", "two_pasts_bad")
MOST_PROCESSES: Final = 8
REPLY_TOKENS: Final = 120  # assumed length of a real reply, because stand-ins are brief
MARGIN: Final = 1.3
STUDY: Final = "study.json"

logger = get_component_logger(component="lab", name="run", level=logging.INFO)


class LabError(Exception):
    """A study cannot be done as asked."""


# ---------- what is run ----------


class Plan(Shape):
    """One run. Repeats have the same seed and show how much a run differs from itself."""

    scenario: str
    arm: str
    seed: int
    repeat: int = 0

    @property
    def name(self) -> str:
        """Name of the life, and its place in the study."""
        return f"{self.scenario}/{self.arm}/seed-{self.seed}{f'-repeat-{self.repeat}' if self.repeat else ''}"

    def path(self, out: Path) -> Path:
        """Return the file of this run."""
        return out / f"{self.name}.db"


class Tools(Shape):
    """What judges, speaks and compares texts. The defaults are free stand-ins.

    Attributes:
        model: Name of a Claude model; with it Jev judges too, and every call costs money
        classifier: Folder of the text classifier for the wording arm
        text_model: Folder that holds the text model of `LocalEmbedder`
        scenarios: Folder with the scenario files
    """

    model: str | None = None
    classifier: str | None = None
    text_model: str | None = None
    scenarios: Path = SCENARIOS

    @property
    def is_paid(self) -> bool:
        """Whether calls cost money."""
        return self.model is not None

    def scenario(self, name: str) -> Scenario:
        """Read a scenario."""
        return Scenario.load(self.scenarios / f"{name}.yaml")


class Setup(Shape):
    """Everything that decides a run besides its plan. Runs with different setups do not belong in one study."""

    switches: Switches
    holds_character: bool = False  # the scenario keeps it as born
    settings: Settings
    comfort: Comfort
    scenario: str  # digest of the scenario
    judge: str
    model: str
    embedder: str
    code: str  # digest of the inner life, its prompts and the simulator

    @property
    def stand_ins(self) -> tuple[str, ...]:
        """What was not real in this run."""
        rules = ("simple rules as the judge",) if self.switches.judge == "rules" else ()
        return (*(name for name in (self.model, self.embedder) if name.startswith(STAND_IN)), *rules)


class Record(Shape):
    """What a finished run says about itself.

    Attributes:
        judge: Name that every judgement must carry
        environment: Digest of all that reached the plant
        same_day_from: Start of the identical day, if the scenario has one
        same_day: Digest of all that reached the plant on that day
    """

    plan: Plan
    setup: Setup
    judge: str
    environment: str
    same_day_from: AwareDatetime | None = None
    same_day: str | None = None
    memory_reads: int
    memory_writes: int
    calls: dict[str, Calls]
    seconds: float


class Truth(Shape):
    """What was really the case at one step."""

    overall: float
    wellbeing: dict[Need, float | None]


class Parts(NamedTuple):
    """The parts of a life that come from outside."""

    judge: Judge
    model: LanguageModel
    embedder: Embedder


def code_digest() -> str:
    """Return a digest of all code and prompts that decide how a life goes."""
    files = [
        *(SOFTWARE / "src/inner_life").rglob("*.py"),
        *(SOFTWARE / "_shared/inner-life").glob("*.md"),
        *(SOFTWARE / "src/lab" / name for name in ("arms.py", "run.py", "same_day.py", "simulator.py", "stand_ins.py")),
    ]
    whole = hashlib.sha256()
    for file in sorted(files):
        whole.update(file.relative_to(SOFTWARE).as_posix().encode() + b"\0" + file.read_bytes() + b"\0")
    return whole.hexdigest()[:16]


def setup_of(plan: Plan, tools: Tools) -> Setup:
    """Return the setup that a run gets."""
    scenario = tools.scenario(plan.scenario)
    is_held = scenario.character == "held"
    switches = switches_of(plan.arm, "jev" if tools.is_paid else "rules", holds_character=is_held)
    return Setup(
        switches=switches,
        holds_character=is_held,
        settings=Settings(),
        comfort=Comfort.from_plant_config().model_copy(update={"timezone": scenario.timezone}),
        scenario=hashlib.sha256(scenario.model_dump_json().encode()).hexdigest()[:16],
        judge={"wording": f"wording {tools.classifier}", "jev": JEV_MODEL}.get(switches.judge, RulesJudge.name),
        model=tools.model or StandInModel.name,
        embedder=LocalEmbedder.name if tools.text_model else StandInEmbedder.name,
        code=code_digest(),
    )


def load_classifier(folder: str) -> Classifier:
    """Load a text classifier from this computer, never from the network."""
    if not Path(folder).is_dir():
        msg = f"{folder} is not a folder with a classifier"
        raise LabError(msg)
    from transformers import pipeline  # noqa: PLC0415 - slow to import and rarely needed

    return pipeline("text-classification", model=folder, tokenizer=folder, top_k=None)


def _parts(plan: Plan, tools: Tools, out: Path) -> Parts:
    if tools.text_model and not _has_text_model(tools.text_model):
        msg = f"{tools.text_model} does not hold a whole {LocalEmbedder.name}; the lab never downloads it"
        raise LabError(msg)
    embedder = LocalEmbedder(tools.text_model) if tools.text_model else StandInEmbedder()
    judge: Judge = RulesJudge()
    if plan.arm == WORDING:
        if not tools.classifier:
            msg = "the wording arm needs a classifier"
            raise LabError(msg)
        judge = WordingJudge(load_classifier(tools.classifier))
    elif tools.is_paid:
        judge = JevJudge(_key(load_jev_key(), "Jev"))
    if not tools.model:
        return Parts(judge, StandInModel(), embedder)
    recording = _recording(plan.path(out))
    recording.unlink(missing_ok=True)
    return Parts(RecordingJudge(judge, recording), ClaudeModel(tools.model, _key(load_claude_key(), "Claude")), embedder)


def _has_text_model(folder: str) -> bool:
    """Tell whether the text model is there and whole. If it were not, the embedder would download it."""

    def digest(path: Path) -> str | None:
        if not path.is_file():
            return None
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    return all(digest(Path(folder) / LocalEmbedder.name / name) == sha256 for name, sha256 in MODEL_FILES.items())


def _key(key: str | None, service: str) -> str:
    if key is None:
        msg = f"there is no key for {service}"
        raise LabError(msg)
    return key


def _recording(path: Path) -> Path:
    return path.with_suffix(".judge.jsonl")


# ---------- one life ----------


def run_life(plan: Plan, tools: Tools, out: Path, *, parts: Parts | None = None) -> Record:
    """Live one life from the start of its scenario to the end, in a new file.

    Args:
        plan: Which life
        tools: What judges, speaks and compares texts
        out: Folder of the study
        parts: Use these instead, for tests
    """
    began = time.monotonic()
    setup, scenario, path = setup_of(plan, tools), tools.scenario(plan.scenario), plan.path(out)
    _remove(path)
    given = parts or _parts(plan, tools, out)
    judge, model, embedder = CountedJudge(given.judge), CountedModel(given.model), CountedEmbedder(given.embedder)

    def wake(store: LifeStore) -> Life:
        return Life(
            store,
            judge=judge,
            model=model,
            embedder=embedder,
            comfort=setup.comfort,
            settings=setup.settings,
            switches=setup.switches,
            seed=plan.seed,
            always_speaks=True,
        )

    whole, same_day, truths = hashlib.sha256(), hashlib.sha256(), []
    same_day_from = scenario.test_day_starts_at
    with SqliteStore(path, plan.name) as store:
        life = wake(store)
        for step in Simulator(scenario, plan.seed, comfort=setup.comfort).run():
            if step.time == same_day_from:
                life = wake(SameDayStore(store, same_day_from, setup.settings))
            _live(life, step)
            seen = _as_seen(step)
            whole.update(seen)
            if same_day_from and step.time >= same_day_from:
                same_day.update(seen)
            truths.append((to_micros(step.time), Truth(overall=step.truth.overall, wellbeing=step.truth.wellbeing).model_dump_json()))
        record = Record(
            plan=plan,
            setup=setup,
            judge=judge.name,
            environment=whole.hexdigest()[:16],
            same_day_from=same_day_from,
            same_day=same_day.hexdigest()[:16] if same_day_from else None,
            memory_reads=store.memory_reads,
            memory_writes=store.memory_writes,
            calls={"judge": judge.count, "model": model.count, "text model": embedder.count},
            seconds=round(time.monotonic() - began, 1),
        )
    _finish(path, record, truths)
    return record


def _live(life: Life, step: Step) -> None:
    if step.message is not None:
        life.sense(with_shocks(read_message(step.message, received_at=step.time), step.shocks))
    life.tick(step.time)
    for said in step.chat:
        life.hear(said.text, step.time)


def _as_seen(step: Step) -> bytes:
    """Return what reaches the plant in a step, and nothing of the truth behind it."""
    seen = {"time": step.time.isoformat(), "message": step.message, "shocks": step.shocks, "chat": [said.text for said in step.chat]}
    return json.dumps(seen, sort_keys=True).encode()


def _finish(path: Path, record: Record, truths: Sequence[tuple[int, str]]) -> None:
    """Add the truth and the record to the file of a life, in one go."""
    with closing(sqlite3.connect(path)) as file, file:
        file.execute("CREATE TABLE lab_truth (time INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        file.executemany("INSERT INTO lab_truth VALUES (?, ?)", truths)
        file.execute("CREATE TABLE lab_record (data TEXT NOT NULL)")
        file.execute("INSERT INTO lab_record VALUES (?)", (record.model_dump_json(),))


def _remove(path: Path) -> None:
    for end in ("", "-wal", "-shm"):
        path.with_name(path.name + end).unlink(missing_ok=True)
    _problem_file(path).unlink(missing_ok=True)


def _problem_file(path: Path) -> Path:
    return path.with_suffix(".failed.txt")


def problem_of(path: Path) -> str:
    """Return why a run has no record."""
    failed = _problem_file(path)
    if failed.is_file():
        return f"stopped with an error: {failed.read_text(encoding='utf-8').strip()}"
    return "was not finished" if path.is_file() else "was never started"


def load_record(path: Path) -> Record | None:
    """Return the record of a run, None when it is not finished."""
    if not path.is_file():
        return None
    try:
        with closing(sqlite3.connect(path)) as file:
            row = file.execute("SELECT data FROM lab_record").fetchone()
    except sqlite3.DatabaseError:  # no such table, or half a file
        return None
    return Record.model_validate_json(row[0]) if row else None


def load_truths(path: Path) -> dict[int, Truth]:
    """Return the truth of every step of a finished run, by time in microseconds."""
    with closing(sqlite3.connect(path)) as file:
        return {time: Truth.model_validate_json(data) for time, data in file.execute("SELECT time, data FROM lab_truth ORDER BY time")}


# ---------- many lives ----------


class Study(Shape):
    """What a folder should hold, so that nothing that is missing goes unnoticed."""

    plans: tuple[Plan, ...] = ()
    skipped: dict[str, str] = Field(default_factory=dict)  # arm and reason

    @classmethod
    def load(cls, out: Path) -> "Study":
        """Return the study in a folder, an empty one when there is none."""
        file = out / STUDY
        return cls.model_validate_json(file.read_text(encoding="utf-8")) if file.is_file() else cls()

    def joined(self, other: "Study") -> "Study":
        """Return both studies as one."""
        plans = tuple(dict.fromkeys([*self.plans, *other.plans]))
        done = {plan.arm for plan in plans}
        return Study(plans=plans, skipped={arm: why for arm, why in {**self.skipped, **other.skipped}.items() if arm not in done})

    def save(self, out: Path) -> None:
        """Write the study to its folder."""
        partial = out / f"{STUDY}.partial"
        partial.write_text(self.model_dump_json(indent=1), encoding="utf-8")
        partial.replace(out / STUDY)


def plan_study(scenarios: Sequence[str], arms: Sequence[str], seeds: Sequence[int], *, repeats: int = 0, tools: Tools) -> Study:
    """Return every run of a grid. `repeats` is how often the full arm is lived again, to see the noise."""
    known = ", ".join(sorted(file.stem for file in tools.scenarios.glob("*.yaml")))
    if missing := [name for name in scenarios if not (tools.scenarios / f"{name}.yaml").is_file()]:
        msg = f"no scenario {', '.join(missing)}; known are {known}"
        raise LabError(msg)
    for arm in arms:
        switches_of(arm, "rules")  # refuses an unknown one
    skipped = {}
    if WORDING in arms and not tools.classifier:
        skipped[WORDING] = "it needs a classifier, and none was given"
    held = {name for name in scenarios if tools.scenario(name).character == "held"}
    plans = [
        Plan(scenario=scenario, arm=arm, seed=seed, repeat=repeat)
        for seed in seeds
        for scenario in scenarios
        for arm in arms
        if arm not in skipped and not (arm == NO_CHARACTER and scenario in held)  # there it would be the full arm again
        for repeat in range(1 + (repeats if arm == FULL else 0))
    ]
    return Study(plans=tuple(dict.fromkeys(plans)), skipped=skipped)


def to_do(plans: Sequence[Plan], tools: Tools, out: Path) -> list[Plan]:
    """Return the runs that are not finished. The finished runs that the folder holds already are checked too.

    Raises:
        LabError: A finished run was made with another setup, so new ones cannot stand beside it
    """
    left, setups = [], {}
    for plan in dict.fromkeys([*plans, *Study.load(out).plans]):
        record = load_record(plan.path(out))
        if record is None:
            left += [plan] if plan in plans else []
            continue
        if not (tools.scenarios / f"{plan.scenario}.yaml").is_file():
            msg = f"{plan.name} was made with a scenario that is gone; choose another folder with --out"
            raise LabError(msg)
        key = (plan.scenario, plan.arm)
        if key not in setups:
            setups[key] = setup_of(plan, tools)
        setup = setups[key]
        if plan.arm == WORDING and not tools.classifier and plan not in plans:
            setup = setup.model_copy(update={"judge": record.setup.judge})  # not asked for now, so its classifier need not be given
        if record.setup != setup:
            changed = [name for name in Setup.model_fields if getattr(record.setup, name) != getattr(setup, name)]
            msg = f"{plan.name} was made with a different {', '.join(changed)}; choose another folder with --out"
            raise LabError(msg)
    return left


def run_study(study: Study, tools: Tools, out: Path, *, processes: int = 3) -> dict[str, str]:
    """Do all runs that are not finished, and return the problems of those that stopped, by name.

    Raises:
        LabError: The folder is in use, or holds runs of another setup
    """
    out.mkdir(parents=True, exist_ok=True)
    with _only_user_of(out):
        left = to_do(study.plans, tools, out)
        Study.load(out).joined(study).save(out)
        logger.info("%s runs, of which %s are finished already", len(study.plans), len(study.plans) - len(left))
        problems = {}
        # Fresh processes, because a copy of a process with threads can hang
        with ProcessPoolExecutor(min(processes, MOST_PROCESSES, max(1, len(left))), mp_context=get_context("spawn")) as pool:
            jobs = {pool.submit(_run_safely, plan, tools, out): plan for plan in left}
            for number, job in enumerate(as_completed(jobs), start=1):
                plan = jobs[job]
                problem = str(job.exception()) if job.exception() else job.result()
                if problem:
                    problems[plan.name] = problem
                    logger.error("%s of %s: %s stopped: %s", number, len(left), plan.name, problem)
                else:
                    logger.info("%s of %s: %s", number, len(left), plan.name)
    return problems


def _run_safely(plan: Plan, tools: Tools, out: Path) -> str | None:
    """Do one run in its own process. A problem is written beside it, so that the report can name it."""
    try:
        run_life(plan, tools, out)
    except Exception as error:  # noqa: BLE001 - one broken run must not stop the others
        problem = f"{type(error).__name__}: {error}"
        file = _problem_file(plan.path(out))
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(problem, encoding="utf-8")
        return problem
    return None


@contextmanager
def _only_user_of(out: Path) -> Iterator[None]:
    with (out / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            msg = f"another study is running in {out}"
            raise LabError(msg) from error
        yield


# ---------- cost ----------


class Estimate(Shape):
    """What the paid calls of some runs will roughly be, margin included."""

    runs: int
    model: Calls
    judge: Calls

    def __str__(self) -> str:
        """Say it in words."""
        return (
            f"Estimate for {self.runs} runs, with {MARGIN - 1:.0%} added: "
            f"the language model gets {self.model.calls:,} calls with {self.model.tokens_in:,} tokens in and "
            f"{self.model.tokens_out:,} out; the judge gets {self.judge.calls:,} calls with {self.judge.tokens_in:,} tokens in. "
            f"Cost = tokens in x price in + tokens out x price out, at today's prices."
        )


def estimate(plans: Sequence[Plan], tools: Tools) -> Estimate:
    """Live each scenario once for free and count. Every arm counts as the full one, which asks the most."""
    free = tools.model_copy(update={"model": None})
    totals = {"model": [0, 0, 0], "judge": [0, 0, 0]}
    with tempfile.TemporaryDirectory() as folder:
        for scenario in dict.fromkeys(plan.scenario for plan in plans):
            calls = run_life(Plan(scenario=scenario, arm=FULL, seed=0), free, Path(folder)).calls
            counts = {
                "model": [plan for plan in plans if plan.scenario == scenario],
                "judge": [plan for plan in plans if plan.scenario == scenario and plan.arm != WORDING],
            }
            for part, runs in counts.items():
                count = calls[part]
                tokens_out = count.calls * REPLY_TOKENS if part == "model" else 0
                for place, number in enumerate((count.calls, count.tokens_in, tokens_out)):
                    totals[part][place] += number * len(runs)

    def with_margin(part: str) -> Calls:
        calls, tokens_in, tokens_out = (round(number * MARGIN) for number in totals[part])
        return Calls(calls=calls, tokens_in=tokens_in, tokens_out=tokens_out)

    return Estimate(runs=len(plans), model=with_margin("model"), judge=with_margin("judge"))


# ---------- command line ----------


def _arguments(given: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src.lab.run", description="Live simulated lives. Free unless --paid is given.")
    parser.add_argument("--out", type=Path, default=Path("runs"), help="folder of the study")
    parser.add_argument("--scenarios", nargs="+", default=list(USUAL_SCENARIOS), help="names of files in configs/scenarios")
    parser.add_argument("--arms", nargs="+", default=list(CHANGES), choices=list(CHANGES), metavar="ARM", help=", ".join(CHANGES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[101], help="one run per seed; keep 1 to 10 for the main study")
    parser.add_argument("--repeats", type=int, default=0, help="live the full arm so many times more, to see the noise")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--text-model", help="folder that holds all-MiniLM-L6-v2/; without it a stand-in compares texts")
    parser.add_argument("--classifier", help="folder of the classifier for the wording arm; without it that arm is skipped")
    parser.add_argument("--paid", action="store_true", help="use Jev and Claude, which costs money")
    parser.add_argument("--model", help=f"exact Claude model, with --paid, such as {HAIKU}")
    parser.add_argument("--yes", action="store_true", help="agree with the estimate of --paid")
    chosen = parser.parse_args(given)
    if chosen.paid != bool(chosen.model):
        parser.error("--paid and --model belong together")
    if chosen.processes < 1 or chosen.repeats < 0:
        parser.error("--processes begins at 1 and --repeats at 0")
    if chosen.text_model and not _has_text_model(chosen.text_model):
        parser.error(f"{chosen.text_model} does not hold a whole {LocalEmbedder.name}; the lab never downloads it")
    if WORDING in chosen.arms and chosen.classifier and not Path(chosen.classifier).is_dir():
        parser.error(f"{chosen.classifier} is not a folder with a classifier")
    return chosen


def main(
    given: Sequence[str] | None = None,
    *,
    runner: Callable[..., dict[str, str]] = run_study,
) -> int:
    """Run from the command line and return the exit code: 0 done, 1 some runs stopped, 2 not done."""
    chosen = _arguments(given)
    tools = Tools(model=chosen.model, classifier=chosen.classifier, text_model=chosen.text_model)
    try:
        study = plan_study(chosen.scenarios, chosen.arms, chosen.seeds, repeats=chosen.repeats, tools=tools)
        for arm, why in study.skipped.items():
            logger.warning("The arm %s is skipped: %s", arm, why)
        if tools.is_paid:
            left = to_do(study.plans, tools, chosen.out)
            logger.info("%s", estimate(left, tools))
            if not chosen.yes:
                logger.warning("Nothing was run. Add --yes to agree with these calls.")
                return 2
        problems = runner(study, tools, chosen.out, processes=chosen.processes)
    except LabError as error:
        logger.error("%s", error)  # noqa: TRY400 - the message says it all
        return 2
    logger.info("Report: .venv/bin/python -m src.lab.analyse %s", chosen.out)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
