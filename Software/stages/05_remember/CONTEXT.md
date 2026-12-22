# 05_remember - keep the history short

One job: store this exchange and compress old ones.

## Inputs
- Working (this run): `../01_sense/output/message.md`
- Working (this run): `../03_respond/output/response.md`
- Working (this run): `../04_appraise-response/output/mood.json` (how the plant feels, only if a summary is due; every agent type with memory runs 04)
- Reference (every run): `../../_shared/memory.md`, `../../_shared/agent-types.md`

Do NOT load: `history.md`, unless step 1 says a summary is due.

## Process
1. Run `.venv/bin/python _tools/plant.py remember`. It adds both messages to `history.md` once and says whether a summary is due.
2. If due and the agent type has `memory_enabled`: read `history.md`, add one section at the end of `memory.md` as memory.md in `_shared/` says, and keep the earlier sections. Then run `.venv/bin/python _tools/plant.py trim`.
3. If due and it has no memory: write nothing, run `.venv/bin/python _tools/plant.py trim --no-memory`.

## Outputs
- `history.md`, `stored.json`, and with memory `memory.md` -> `output/`

## Check
Run `.venv/bin/python _tools/plant.py check 05_remember`; it writes `check.md`.
