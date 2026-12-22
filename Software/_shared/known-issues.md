# Known issues - open problems, checked 2026-12-21

Delete an entry in the change that fixes it.

## Never tried for real

Tests use fakes. Not yet run since the repair: Docker, MySQL, MQTT, OpenAI and Jev. The thresholds for
recalling a memory by its text and the weights in `src/emotionality/MATH.md` are design choices, not measured.

## Behaviour

1. **New runs do not compare with `output/`.** Those results come from the code at commit `9ebe6df`.
2. **Times are UTC unless a run sets them.** Night, and the light the plant needs, shift by one or two hours
   from local time.
3. **A restart forgets the mood.** Memories survive in Chroma; mood, history and how long a need has been
   unmet do not.
4. **A lasting problem repeats.** In live mode a dry plant raises the same flag, and a paid reply per agent,
   every five minutes.
5. **Problems vanish between simulated events.** Readings return to normal as soon as a flag is gone, which
   the plant feels as relief. With the judgement switched off, average pleasure is 0.13 in the good timeline
   and 0.01 in the bad one. Two bad entries (04-04 09:59, 04-05 22:44) hold flags that exclude each other.

## Setup

- `requirements.txt` holds the tested versions. LangGraph 0.5 and later removed an import `agent.py` uses.
- `pyproject.toml` still lists unpinned dependencies, including `mysql` and `Chroma`, which nothing here
  needs. `mysql` needs a compiler and MySQL headers.
- `.secrets/` needs `key` (OpenAI), `key2` (LangSmith), `credentials.json` (database),
  `credentials.env` (Docker) and `plant_keys.json` (plant API); `jev_key` is optional. None is in git.
