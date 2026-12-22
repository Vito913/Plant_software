# Inner life - who builds what, and how the pieces fit

Design: [plant inner life](../specs/2026-12-21-plant-inner-life-design.md), approved 2026-12-21 with local-file
storage. Data shapes: `src/inner_life/types.py`, `ports.py`, `config.py`; the sensor message:
[sensor-message](../../../_shared/sensor-message.md). These are fixed. If one is wrong, report it, do not change it.

## Signatures

Files are in `src/inner_life/` unless a path is given. `now` is always passed in and timezone-aware.

| Step | Public names |
|---|---|
| 2 Body | `senses.read_message(message, *, received_at) -> Reading` |
| | `body.look(now, history, previous, *, comfort, settings) -> BodyState \| None`: None when nothing was ever measured; `gut` and needs always filled |
| | `body.notice(now, body, state: LifeState, history, *, comfort, settings) -> Event \| None`: does a moment start, and which |
| 3 Judges | `judges.RulesJudge()`, `judges.JevJudge(api_key, *, session=None)`, `judges.WordingJudge(classifier)`, `judges.RecordingJudge(judge, path)`, `judges.RecordedJudge(path)` |
| 4 Memory | `store.SqliteStore(path, life_id)`, `store.LocalEmbedder(cache_dir)` |
| | `fading.strength_now(memory, now, settings) -> float`, `fading.refreshed(memory, now, settings) -> Memory` |
| | `recall.recall(situation, feeling, memories, *, now, embedder, settings, switches, rng) -> tuple[RecalledMemory, ...]` |
| 5 Feeling | `appraisal.appraise(situation, judgement, recalled, *, switches) -> Appraisal \| None`, with `settings` too |
| | `mood.faded(state, now, settings) -> MoodState`, `mood.current(state) -> Pad` |
| | `mood.felt(state, appraisal, situation, settings) -> MoodState`: takes in the feeling, opens or extends an episode |
| | `mood.reflected(state, reflection, settings) -> MoodState` |
| | `mood.close_episodes(state, body, now, settings) -> tuple[MoodState, tuple[Episode, ...]]` |
| 6 Voice | `response.respond(situation, feeling, recalled, state, *, model, settings) -> Reply`; `feeling` None leaves feelings out |
| | `response.urge(state, appraisal, situation, now, settings) -> float`, `response.may_speak(state, urge, situation, now, *, comfort, settings) -> tuple[bool, str]` |
| | `reflection.reflect(situation, reply, *, judge, settings) -> Reflection` |
| | `storytelling.tell(facts, before, peak, end, *, model, judge, settings) -> Story` |
| 7 Simulator | `src/lab/simulator.py`: `Scenario.load(path)`, `Simulator(scenario, seed).run() -> Iterator[Step]` with `Step(time, message, truth)` |

`judge_input(situation, recalled, recent=()) -> JudgeInput` is in `judges/__init__.py`.

Step 11, new firmware, is dropped (owner, 2026-12-21: the board works). The board keeps sending only the first
block of keys in the sensor message, every 10 seconds, and `shock` on its own topic. The server copes with that.

Step 8, `moment.py`, joins them (done):

| Call | Does |
|---|---|
| `Life(store, *, judge, model, embedder, comfort, settings=None, switches=None, seed=0, always_speaks=False)` | wakes up where the store stopped, or is born at the first call; the lab passes `always_speaks=True` |
| `sense(reading) -> bool` | stores a reading; add the taps first with `senses.with_shocks(reading, count)`, also 0 |
| `tick(now) -> Moment \| None` | looks at the body and lives a moment if something happened; also call it when no readings arrive |
| `hear(message, now) -> Moment` | a person speaks |
| `state`, `store` | the life after its last moment; its file |

`tests/inner_life/moment_test.py` lives whole simulated weeks and shows how to drive it from the simulator.
Problems of a moment are in `Moment.notes`. A failed save raises `StoreError` and leaves the life unchanged.

## Rules for every step

- Edit only your own files, plus your tests in `tests/inner_life/<name>_test.py` or `tests/lab/`.
- `tests/inner_life/fakes.py` is shared: use it, do not change it.
- The core imports no LangChain, Chroma, MySQL, PyTorch, or old packages except `src.utils`.
- Tests first, fakes only: no network, no paid call, no real sensors.
- Style: `_shared/code-style.md`. Ruff: `.venv/bin/ruff check --no-fix <your files>`.
- No commits. Nothing in `output/`, `notebooks/`, `data/`. Leave the missing `../ai_shenanigans` alone.
