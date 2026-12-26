# Plant agent - where things live and how to work here

A plant that senses its environment, feels, answers and remembers. Two things live here: the
Python system in `src/`, and `stages/`, the same agent as folders that one coding agent can run.

## Go to

| Task | Read | Stop at |
|---|---|---|
| write or change Python | [code-style](_shared/code-style.md), then the row you need in [architecture](_shared/architecture.md) | tests and lint, below |
| something fails or looks wrong | [known-issues](_shared/known-issues.md) | a new failure, not a listed one |
| run the plant on an event | [CONTEXT.md](CONTEXT.md), then [01_sense](stages/01_sense/CONTEXT.md) | each stage's check |
| change a prompt, flag or agent type | its home in `src/`, named in [architecture](_shared/architecture.md) | `sync_shared.py --check` |
| test how the plant talks, or show such a test | [trials](_shared/trials.md) | its own command, never a new script |
| status of a run | `stages/*/output/` and each `check.md` | report what exists |

## Folders

| Folder | Holds |
|---|---|
| `src/`, `tests/` | the Python system |
| `configs/`, `dockerfiles/` | agent, plant and flag configuration; containers |
| `stages/`, `_shared/`, `_tools/` | the pipeline, its reference, its scripts |
| `output/`, `notebooks/`, `data/` | thesis results, analysis, lexicon. Never edit, move or regenerate unasked |

## Commands (from `Software/`)

- Set up: `uv venv --python 3.13 .venv && uv pip install --torch-backend cpu -r requirements.txt`
- Test everything: `sh _tools/test.sh`; one file: `.venv/bin/python -m pytest -q tests/emo_test.py`
- Lint without rewriting: `.venv/bin/ruff check --no-fix src tests` (the config turns fixes on)
- After touching docs or prompts: `python3 -I _tools/links.py` and `python3 -I _tools/sync_shared.py --check`

## Always

- Import as `src.<package>` and run from `Software/`: config paths are relative to it.
- Use `get_time()` from `src.utils`, never `datetime.now()`, or simulations break.
- Real runs cost money and need `.secrets/`: the old agent calls OpenAI, the living plant and `--paid` runs of the lab and of trials call Claude. Ask before starting one.
