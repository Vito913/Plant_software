# 03_respond - answer as the plant

One job: write the plant's reply.

## Inputs
- Working (this run): `../01_sense/output/message.md`
- Working (this run): `../01_sense/output/event.json` (only if the plant would sense its surroundings)
- Working (this run): `../02_appraise-event/output/mood.json`
- Working (this run): `../05_remember/output/history.md`
- Working (this run): `../05_remember/output/memory.md`
- Reference (every run): `../../_shared/persona.md`

Do NOT load: the appraisal rules, or anything in `src/`.

## Process
1. Take the persona lines that fit the agent type; fill them from mood.json (`pad` or `text`, and `episode`).
2. Read the memory and history that exist; a new plant has none.
3. Reply to the message. No numbers, no code.

## Outputs
- `response.md` -> `output/`

## Check
Run `.venv/bin/python _tools/plant.py check 03_respond`; it writes `check.md`.
