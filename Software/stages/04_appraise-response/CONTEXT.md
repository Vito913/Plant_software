# 04_appraise-response - let the answer move the mood

One job: update the mood from what the plant just said.

## Inputs
- Working (this run): `../03_respond/output/response.md`
- Reference (every run): `../../_shared/appraisal.md`

Do NOT load: the original message or the persona. Judge the answer alone.

## Process
1. Answer the six checks for the response.
2. Run `.venv/bin/python _tools/plant.py appraise 04_appraise-response --checks novelty=0.2,pleasantness=-0.4,goal_conduciveness=-0.5,coping_potential=0.3,norm_compatibility=0,importance=0.5` with your values.

## Outputs
- `mood.json` -> `output/`

## Check
Run `.venv/bin/python _tools/plant.py check 04_appraise-response`; it writes `check.md`.
