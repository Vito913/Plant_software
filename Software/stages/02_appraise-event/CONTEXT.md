# 02_appraise-event - let the event move the mood

One job: update the mood from the incoming message.

## Inputs
- Working (this run): `../01_sense/output/message.md`
- Working (this run): `../05_remember/output/memory.md` (only if the agent type has `memory_enabled`, once it exists: its last section is the recent context)
- Reference (every run): `../../_shared/appraisal.md`

Do NOT load: the persona, the history, `emotional_model.py`.

## Process
1. Answer the six checks as appraisal.md says.
2. Run `.venv/bin/python _tools/plant.py appraise 02_appraise-event --checks novelty=0.2,pleasantness=-0.4,goal_conduciveness=-0.5,coping_potential=0.3,norm_compatibility=0,importance=0.5` with your values. It adds what the body feels from the readings and continues from the last mood.

## Outputs
- `mood.json` -> `output/`

## Check
Run `.venv/bin/python _tools/plant.py check 02_appraise-event`; it writes `check.md`.
