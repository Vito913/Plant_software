# 05_remember - keep the history short

One job: store this exchange and compress old ones.

## Inputs
- Working (this run): `../01_sense/output/message.md`
- Working (this run): `../03_respond/output/response.md`
- Working (this run): `../04_appraise-response/output/mood.json` (how the plant feels, only if a summary is due)
- Reference (every run): `../../_shared/memory.md`

Do NOT load: `history.md`, unless step 1 says a summary is due.

## Process
1. Run `.venv/bin/python _tools/plant.py remember`. It adds both messages to `history.md` once and says whether a summary is due.
2. If due: read `history.md`, write `memory.md` as memory.md in `_shared/` says, then run `.venv/bin/python _tools/plant.py trim`.

## Outputs
- `history.md`, `memory.md` -> `output/`

## Check
Run `.venv/bin/python _tools/plant.py check 05_remember`; it writes `check.md`.
