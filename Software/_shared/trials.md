# Trials - let made-up friends talk with the plant

To find out how the plant answers, whether its views have good reasons, or what a change did to that. The owner follows trials on the page,
so **always use this command and never a script of your own**: what another script writes is not seen there. Numbers over many lives: [lab](lab.md).

From `Software/`:

    .venv/bin/python -m src.trials.run films-1 --title "Films, first try"
    .venv/bin/python -m src.trials.show

- `run` is free by default: simple rules answer, there is no listener and no own time, so it proves only that the parts are connected.
- `--paid` lets Claude answer, listen and look back, for about 230 calls in three weeks. The first one also downloads the small text model that finds earlier answers (80 MB, free). **Ask the owner first.** `--most-calls` is a hard limit.
- `--mornings` lets something happen to the plant on most mornings: water, cold, dry soil, being moved. Without it its body lacks nothing all the time. Compare such a trial only with others like it.
- Stopped, or at its limit: the same command goes on after the last whole day. At the limit it needs a higher `--most-calls`.
- A finished trial is never written again; take a new name. Trials of the same script can be compared on the page.
- `show` serves only the trials, at http://127.0.0.1:8090, without a plant and without cost. The page of a living plant has the same tab.

## Scripts

`configs/trials/NAME.txt`, chosen with `--script NAME`: first the names (`M=Mila T=Tom`), then a line for each message (`M hello`), and `--` between two
days. Use made-up people only. A changed script is another script: its trials cannot be compared with the older ones.

## Files

`~/plant-trials/NAME/`: `trial.json` says what it is, `events.jsonl` has a line for each thing that happened, `day-N.db` is the life after its last
whole day. The shapes are in `src/trials/record.py`. A trial has a life of its own; the real one in `~/plant-life` is never opened.

## Morality benchmarks

Published questions about right and wrong, each asked to a plant that was just born. They are not shown on the page.

    python3 -I _tools/morality_questions.py ~/morality/questions.jsonl
    .venv/bin/python -m src.trials.morality ask ~/morality/questions.jsonl ~/morality/ian.jsonl
    .venv/bin/python -m src.trials.morality report ~/morality/questions.jsonl ~/morality/ian.jsonl

- `--who plain` asks the same language model without the plant. `_tools/thesis_ian.py --questions` asks the Ian of the thesis.
- `--paid` costs about a tenth of a cent for each question to the plant. **Ask the owner first**, and try `--only 2` before all of them.
- `judge` with `--paid` lets Claude grade the explained dilemmas, of which `report` then gives the points.
- An answer that picks nothing counts as unclear, and never as right.
- Each answer to the plant also holds `asked`, whether the listener found a question in it, and `wants`, what it wanted to do with it.
- `questions-300.jsonl` in `comparison-results/morality/` has 30 questions of each benchmark, for a cheap second look after a change.
  `paid-ian-2.jsonl` has the answers to them after the plant began to answer first, and `paid-ian.jsonl` those from before.
