# Code style - how Python is written in this repo

Ruff in `pyproject.toml` is the authority: 140 columns, double quotes, Google docstrings, complexity
15. This file covers what it cannot tell you. Match the example file before inventing a pattern.

| Doing | Follow |
|---|---|
| a class | `src/emotionality/emotional_model.py` |
| an agent tool | `TimeNowTool`, `MemorizeTool` in `src/helpers/tool_helper.py` |
| a flag rule | `check_temperature` in `src/helpers/flagger_helper.py` |
| a read or write query | `src/database/database_getters.py`, `database_setters.py` |
| a test | `tests/emo_test.py` (all of it passes) |

## Rules

- **Types:** annotate everything. `X | None`, `type Alias = ...`, `Final` for constants. Shared types are
  `TypedDict`, `@dataclass` or `StrEnum` in `src/used_types/`, re-exported from its `__init__.py`.
- **Packages:** import from the package (`from src.database import Database`) and export new public names
  there. Packages import each other, so guard type-only imports with `TYPE_CHECKING`.
- **Logging:** `get_component_logger(component=..., name=..., level=...)`; never `print`. Pass values as
  `%s` arguments, not f-strings. `logger.exception` inside `except`.
- **Errors:** raise the classes in `src/errors/` and chain them: `raise AgentRuntimeError(operation="x", message=e) from e`.
  Build the text first (`msg = ...; raise ValueError(msg)`). Tools raise `ToolException`.
- **Functions:** pass `logger`, `db` and `llm` in; don't create them inside. Booleans go after `*`.
- **SQL:** `%s` parameters through `db.execute_query`; never format values into the query.
- **Files:** `Path` with `encoding="utf-8"`.
- **Tools:** `name`, `description`, `args_schema`, `_run` and `_arun`. The model picks a tool by its
  `name` and `description`, so changing either changes behaviour.

## Efficient here means

- Fewest model calls first: one `complex` event already costs about four (message, two appraisals, reply), plus one per round of tool use.
- Load the emotion classifier once and share it, as `initialize_main` does.
- Query once per check, not once per sensor.
- Smallest change that works. Do not copy the long functions Ruff already flags; split when you touch one.
