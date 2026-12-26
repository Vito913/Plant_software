# Trials page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every trial in which made-up friends talk with the plant can be watched on its page, during and after the run.

**Architecture:** `src/trials/` writes and reads one folder per trial: `trial.json`, then `events.jsonl`, one line per event. One command runs trials
and writes that form. The living page gets three tabs; the Trials tab reads two GET addresses, which a small server without a life offers too.

**Tech Stack:** Python 3.13, pydantic `Shape`, Flask, `fcntl.flock`, `SqliteStore`; plain JavaScript without libraries.

**Spec:** [2026-12-24-trials-page-design.md](../specs/2026-12-24-trials-page-design.md)

## Global Constraints

- Work only in the worktree on branch `trials-page`. Never write in `~/plant-life` or change a file that exists in `~/plant-trials`.
- No paid call while building or testing. Without `--paid` the command uses `StandInModel`. A limit on calls always holds.
- `src/` never imports `tests/`. Server text reaches the page only through `textContent`.
- Ruff and `_shared/code-style.md` hold; `python3 -I _tools/links.py` finds nothing broken.
- Nothing about Discord or about how the plant feels or answers changes.

## Review Focus

- A process that was killed in the middle of a line: the trial shows as stopped, all whole lines still show (Task 1).
- A trial name such as `../plant-life` in the address: 404, nothing outside the folder is read (Task 3).
- One folder that is no trial, or has a broken file: it shows as broken or not at all, the others still show (Task 1).
- A trial stopped in the middle of a day and run again: no message of that day appears twice (Task 2).
- A long trial that updates while somebody reads: scroll place and opened parts stay (Task 4).

---

### Task 1: The recorded form

**Files:** Create `src/trials/__init__.py`, `src/trials/record.py`. Test `tests/trials/__init__.py`, `tests/trials/record_test.py`.

**Produces:**
- `class About(Shape)`: `name: str`, `title: str`, `plant: str`, `started: AwareDatetime`, `days: int`, `script: str` (digest), `model: str`, `most_calls: int`
- `class Said(Shape)`: `kind: Literal["said"]`, `day`, `time`, `who`, `text`, `answer: str | None`, `silent: str`, `impulses: tuple[str, ...]`, `notes: tuple[str, ...]`, `marks: tuple[str, ...]`
- `class Did(Shape)`: `kind: Literal["did"]`, `day`, `time`, `action`, `to`, `text`, `why`, `result`, `is_done: bool`
- `class DayDone(Shape)`: `kind: Literal["day_done"]`, `day`, `calls: int`; `class Finished(Shape)`: `kind: Literal["finished"]`, `calls`, `mind: OwnMind`
- `type Event` = those four, told apart by `kind`
- `class Writer`: context manager, `Writer(folder: Path, about: About)`, holds `flock` on `folder/lock`; `.add(event: Event) -> None` flushes each line;
  `.done_days -> int`; opening an unfinished trial cuts `events.jsonl` after its last `day_done`; opening a finished one, or one that another process holds, raises `TrialError`
- `trials_in(folder: Path) -> list[dict[str, Any]]` newest first: `About` fields plus `state` ("running", "finished", "stopped", "broken"), `day`, `calls`
- `read_trial(folder: Path, name: str) -> dict[str, Any] | None`: the same plus `events`

- [ ] **Step 1: Write the failing tests**
  - `test_a_trial_reads_back_as_it_was_written`: two events in, the same two out, `state == "running"` while the `Writer` is open, `"stopped"` after it closes without `Finished`, `"finished"` after `Finished`
  - `test_a_half_line_at_the_end_is_left_out`: append `{"kind": "sa`; `events` holds the whole lines, `state == "stopped"`
  - `test_a_broken_trial_hides_no_other`: one good trial, one with `trial.json` = `{`, one folder without `trial.json`; the list has the good one and one with `state == "broken"`, and not the third
  - `test_going_on_drops_the_day_that_was_not_done`: said day 1, `DayDone(1)`, said day 2; reopen; `done_days == 1` and one `said` left
  - `test_only_names_of_trials_are_read`: `read_trial(folder, "../other") is None`, also for `""`, `"."` and an absolute path
- [ ] **Step 2:** `.venv/bin/python -m pytest -q tests/trials/record_test.py` fails on the import
- [ ] **Step 3:** Implement. The lock of a reader is `LOCK_SH | LOCK_NB`, let go at once; a reader never creates a file. Names match `^[a-z0-9][a-z0-9_-]{0,60}$`
- [ ] **Step 4:** The same command passes
- [ ] **Step 5:** Commit "Record trials in one form"

### Task 2: The command that runs a trial

**Files:** Create `src/trials/run.py`, `configs/trials/three_weeks.txt` (the talks of `~/plant-trials/run2/talks.txt`, with a first line `M=Mila T=Tom S=Sam`). Test `tests/trials/run_test.py`.

**Consumes:** `Writer`, `About`, events of Task 1.
**Produces:** `read_script(path: Path) -> Script` (`Script(days: tuple[tuple[Line, ...], ...], digest: str)`, `Line(who: str, text: str)`);
`run_trial(folder: Path, script: Script, *, title: str, model: LanguageModel, mind: FormFiller | None, count: Count, plant: str = "Ian") -> None`;
`class Count(most: int)` with `.used` and `.one_more()`, which raises `ServiceError` past the limit; `main(arguments) -> int`.
Command: `python -m src.trials.run NAME [--script three_weeks] [--title T] [--most-calls 215] [--paid] [--folder ~/plant-trials]`.

- [ ] **Step 1: Write the failing tests**, with a script of two days and `StandInModel`
  - `test_a_trial_without_paying_is_whole`: ends `finished`, one `said` per line of the script, two `day_done`
  - `test_going_on_repeats_nothing`: a model that raises `KeyboardInterrupt` on day 2; run again; every line of the script is there exactly once, in order
  - `test_the_limit_ends_the_trial_as_stopped`: `Count(1)` and a model that calls `one_more`; state is `stopped`, not `finished`
  - `test_without_paid_claude_is_never_made`: patch `run.ClaudeModel` to raise; `main(["free", "--folder", ...]) == 0`
  - `test_what_it_did_at_night_is_written`: a `FakeMind` whose look back forms a note; a `did` event holds its reason
- [ ] **Step 2:** They fail on the import
- [ ] **Step 3:** Implement as the script in `~/plant-trials/run2/weeks.py` does: start 2027-01-04 17:00 UTC, messages 2 minutes apart and 25 more from the third on,
  own turn 4 hours after the start of a day, `Switches(judge="rules", talking=True, impulses=True, own_mind=True)`, `RulesJudge`, `ModelListener` only when paid.
  The life is `life.db` in the trial's folder through `SqliteStore`; after each day `store.backup(folder / "day.db")`, and going on starts from that copy.
  Comfortable readings are made in `run.py`. Calls used before a stop count on. `marks` holds "private", "facts" and "problem: ..."
- [ ] **Step 4:** They pass
- [ ] **Step 5:** Commit "Run trials with one command"

### Task 3: Serve trials, with and without a life

**Files:** Modify `src/living/config.py` (`trials_folder: Path = Path("~/plant-trials")`), `src/living/web.py`. Create `src/trials/show.py`. Test `tests/living/web_test.py`, `tests/trials/show_test.py`.

**Produces:** `serve_trials(app: Flask, folder: Path) -> None` in `src/trials/show.py`, adding `GET /api/trials` -> `{"trials": [...]}` and `GET /api/trials/<name>` -> the trial or 404;
`make_show_app(folder: Path) -> Flask`, which also serves the page and `/health` as `{"alive": true, "only_trials": true}`; `python -m src.trials.show [--port 8090] [--folder ...]`, on 127.0.0.1 only.

- [ ] **Step 1: Write the failing tests**
  - `test_trials_need_the_token` (web): 401 without, 200 with
  - `test_the_page_lists_and_opens_trials` (web)
  - `test_a_name_cannot_leave_the_folder`: `/api/trials/..%2Fother` and `/api/trials/unknown` give 404
  - `test_only_trials_can_be_shown_without_a_life`: `/health` says `only_trials`, `/api/talk` gives 404, a strange `Host` gives 403
- [ ] **Step 2:** They fail
- [ ] **Step 3:** Implement; the host check and `HEADERS` are shared with `web.py`, not copied
- [ ] **Step 4:** They pass, and so does all of `tests/living/web_test.py`
- [ ] **Step 5:** Commit "Serve trials, also without a life"

### Task 4: Three tabs, and the trials on the page

**Files:** Modify `src/living/page/index.html`, `page.css`, `page.js`. Create `src/living/page/trials.js`. Test `tests/living/page_test.py`, `tests/trials/page_run.mjs`, `tests/trials/page_test.py`.

**Consumes:** the two addresses of Task 3; `at`, `make`, `list`, `ask`, `clock`, `DID`, `noteItem` of `page.js`.

- [ ] **Step 1: Write the failing test** `test_the_trials_tab_shows_runs`, Node against `make_show_app` with two trials of one script, one still held open:
  the list says "running, day 1 of 2" and "finished"; an opened trial shows who said what, the answer, the impulses, "Why: ..." of a view and "Not kept" of a refused one;
  after a new event and a look, the new line is there and the same elements of the old lines are still on the page; comparing puts both answers beside one message;
  text with `<b>` stays text; with `only_trials` the other two tabs are hidden
- [ ] **Step 2:** It fails
- [ ] **Step 3:** Implement. Tabs are links `#talk`, `#mind`, `#trials` in a `nav`, `aria-current` on the open one, default `#talk`; `#trials/NAME` opens a trial and
  `#trials/NAME/OTHER` compares. Talk holds the cards Talk and Feels now; Its mind holds all others; element ids stay. New events are added below; days are `details`, the newest open.
  Trials are asked for only while that tab is open, every 5 seconds. "Compare with" offers only trials with the same `script`
- [ ] **Step 4:** It passes, and so does `tests/living/page_test.py`
- [ ] **Step 5:** Look at it in a browser, wide and at 390 pixels, light and dark. Commit "Give the page tabs, with one for trials"

### Task 5: Bring in the two runs, and tell future sessions

**Files:** Create `src/trials/bring_in.py`, `_shared/trials.md`. Modify `AGENTS.md`, `_shared/architecture.md`, `docs/living.md`. Test `tests/trials/bring_in_test.py`.

**Produces:** `bring_in(text: Path, mind: Path, folder: Path, about: About) -> None`, which reads the old `out.txt` form.

- [ ] **Step 1: Write the failing test** `test_an_old_run_reads_as_a_trial`, on a short text with an answer, a silence, a formed view, a refused one and a failed own turn; nothing in the source changes
- [ ] **Step 2:** It fails
- [ ] **Step 3:** Implement; a line that it does not understand raises `TrialError` with its number, and leaves no trial behind
- [ ] **Step 4:** It passes. Bring in `weeks/run1.txt` as `three-weeks-1` and `run2/out.txt` as `three-weeks-2`; compare the digests of the sources before and after, and the number of messages with the text
- [ ] **Step 5:** Docs: a row "test how the plant talks" in the table of `AGENTS.md` that leads to `_shared/trials.md`: always use the command, never a script of your own, ask before `--paid`. Tabs, setting, addresses and both commands in `docs/living.md`
- [ ] **Step 6:** `sh _tools/test.sh`, `.venv/bin/ruff check --no-fix src tests`, `python3 -I _tools/links.py`, `python3 -I _tools/sync_shared.py --check`. Commit "Bring in the first trials and tell how to run more"
