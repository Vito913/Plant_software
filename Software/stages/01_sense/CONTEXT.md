# 01_sense - turn flags into one message

One job: state what just happened as plain facts. The feeling comes in 02.

## Inputs
- Working (this run): flags and a time, or a person's chat message, from the request
- Reference (every run): `../../_shared/flag-messages.md`

Do NOT load: `configs/finalized_flags*.json` (whole timelines), other stages' outputs.

## Process
1. Run `.venv/bin/python _tools/plant.py sense --time 2025-04-04T08:15:00+01:00 --flags wl,th`. It writes `event.json` (flags, time of day, simulated readings, the message) and `message.md` (the same as neutral sentences).
2. For a chat message, skip step 1, delete `event.json` if an earlier event left one, and write the person's words unchanged in `message.md`.

## Outputs
- `message.md`, and for flags `event.json` -> `output/`

## Check
Run `.venv/bin/python _tools/plant.py check 01_sense`; it writes `check.md`.
