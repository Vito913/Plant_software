# Lab - live simulated lives and compare arms

Scenarios: [README](../configs/scenarios/README.md). Reasons behind it: section 8 of the
[design](../docs/superpowers/specs/2026-12-21-plant-inner-life-design.md). Code: `src/lab/`.

## Run

From `Software/`:

    .venv/bin/python -m src.lab.run --out runs/pilot --seeds 101 102 103 --repeats 1
    .venv/bin/python -m src.lab.analyse runs/pilot

- Without `--scenarios` and `--arms`: both weeks, both twins, all twelve arms. Keep seeds 1 to 10 for the main study.
- One file per run: `<out>/<scenario>/<arm>/seed-<n>.db`. Run the command again to go on: finished runs are skipped,
  half-finished ones redone. To redo a finished one, delete its file.
- Runs of other code, settings or models are refused in the same folder. Do not edit `src/inner_life/` during a study.
- `--text-model FOLDER` compares texts with a downloaded all-MiniLM-L6-v2. `--classifier FOLDER` adds the wording arm;
  without it that arm is skipped, and the report says so.

**Free by default.** Then simple rules judge and a stand-in talks. Its words follow from the prompt by a fixed list, so
they prove that the parts are connected, never how the plant expresses itself. Two effects of memory are fixed or
missing by design: the stand-in always says how its first memory felt, so `twins_tone` is above 0 whenever twins
recall differently, and the rules judge never reads memories, so they cannot change its judgement.

**Paid:** `--paid --model claude-haiku-5-5` (Jev judges, Claude speaks) prints an estimate of calls and tokens and stops; `--yes` starts it. Ask the owner first.
Answers of the judge are kept beside each run as `.judge.jsonl`.

## Arms

| Arm | Differs from `full` in |
|---|---|
| `no_feelings` | no needs, gut, reasoning, mood, reflection or memory, and so no character or opinions either |
| `no_memory` | nothing stored, nothing recalled |
| `no_body_feeling` | measurements stay, needs and gut do not |
| `no_reasoning` | no reasoning, and no opinions, which need it |
| `no_reflection` | that part is off |
| `no_carry_over` | every moment starts from a neutral mood |
| `mood_blind_recall` | no bonus for memories that felt like now |
| `shuffled_recall` | as many memories, but random ones |
| `wording_judge` | a text classifier judges the reply instead of the situation |
| `no_character` | as born, every day: no shift of resting mood, trust or sensitivity, and memories do not soften |
| `no_opinions` | it forms no opinions about people |

A scenario with `character: held` keeps character as born in every arm. There `no_character` would be `full` again, so it is left out.

## Two pasts, same day

At midnight of the test day the plant wakes up anew on its old memories (`same_day.py`). Mood, exchanges, spoken times,
what was already told, readings and moments from before are hidden, and character is held as born, so only memory can
carry the past. Without memory the twins' day is exactly equal; a test and every free run check that.

## Two upbringings

    .venv/bin/python -m src.lab.run --out runs/upbringings --scenarios upbringing_good upbringing_neglected upbringing_helped \
      --arms full no_memory no_character --seeds 101 102 103

Three months of good care, of neglect, or of hardship in which help always came, then an equal day 92. There the past
may act through memory and character: `no_character` leaves only memory, `no_memory` only character. A run takes about half a
minute. The report shows each character after three weeks and three months, and how the equal day differs.
`neglect_then_care` has no equal day: it shows how long recovery takes.

## Validity

`checks.py` compares what each run saved with what its arm promises. A failing run is invalid: listed with the reason,
left out of the comparisons, kept in `runs.csv`. One reason is no fault: in a calm week an arm may honestly recall
nothing, and then never proves that recall worked. Look how many runs an arm loses that way before comparing it.

## Reading the report

`report.md`, and all numbers in `runs.csv`, `twins.csv`, `character.csv` and `comparisons.csv`.

- A run is one number, not its moments. Arms are compared per seed, on scenarios that both arms have.
- Correlations are of ranks, over the moments of one run. The tone counts pleasant and unpleasant words, as the rules
  judge does; for the main study a rater that is neither speaker nor judge has to replace it.
- Look for memory in the twins, not in the mean pleasure of a whole life. There memories mostly feel like the present
  trouble, and pushes up and down cancel. `twins_feel` has no direction; `twins_pleasure` has.
- `Stuck` counts only plants that were well all of the last day. In a dark corner, feeling bad is no spiral.
- `Feeling with true wellbeing` only checks the wiring: both come from the same ranges.
- No claim is made with stand-ins, with fewer than 8 seeds, without repeats, or within the noise.
- "No difference shown" is a result. Publish it.
