# 03_respond - answer as the plant

One job: write the plant's reply.

## Inputs
- Working (this run): `../01_sense/output/message.md`
- Working (this run): `../01_sense/output/event.json` (only if the plant would sense its surroundings)
- Working (this run): `../02_appraise-event/output/mood.json`; for appraisal `post`, which skips 02, `../04_appraise-response/output/mood.json` from the previous event; for `none`, no mood
- Working (this run): `../05_remember/output/history.md`
- Working (this run): `../05_remember/output/memory.md` (only if the agent type has `memory_enabled`)
- Reference (every run): `../../_shared/agent-types.md`
- Reference (every run): `../../_shared/persona.md`

Do NOT load: the appraisal rules, or anything in `src/`.

## Process
1. Take the persona lines that fit the agent type; fill them from mood.json (`pad` or `text`, and `episode`). Without one yet, the mood is neutral: 0 for each of pleasure, arousal and dominance.
2. Read the history, and the memory if this agent has one; a new plant has none. The last section of `memory.md` always counts, an earlier one only if this event resembles it.
3. Reply to the message. No numbers, no code.

## Outputs
- `response.md` -> `output/`

## Check
Run `.venv/bin/python _tools/plant.py check 03_respond`; it writes `check.md`.
