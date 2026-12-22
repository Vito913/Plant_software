# Plant agent - the pipeline

One event in, one reply out: sense it, feel it, answer it, feel the answer, remember it.

| Stage | Job | Skipped when |
|---|---|---|
| [01_sense](stages/01_sense/CONTEXT.md) | flags or a chat message become one message | never |
| [02_appraise-event](stages/02_appraise-event/CONTEXT.md) | the message moves the mood | appraisal is `none` or `post` |
| [03_respond](stages/03_respond/CONTEXT.md) | the plant answers | never |
| [04_appraise-response](stages/04_appraise-response/CONTEXT.md) | its own answer moves the mood | appraisal is `none` or `pre` |
| [05_remember](stages/05_remember/CONTEXT.md) | history grows, old history becomes a memory | never |

Which stages run depends on the agent type: [agent-types](_shared/agent-types.md). Default: `complex`, all five.

Reference (every run): `_shared/`. Product (this event): each stage's `output/`, not tracked by git.
The next event overwrites 01 to 04; mood and history carry over. For a fresh plant, clear the outputs.

Deliberate break: MQTT, MySQL, the Flask API and running agents side by side stay in `src/`.
They are real-time and concurrent, which folders do badly.
