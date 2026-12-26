# Architecture - what each part owns and what a change hits

Startup: `src/main.py` -> `src/init/command_router.py` (`live`, `record`, `simulate`) ->
`src/init/plant_runner.py` -> `src/init/main_initialization.py` builds each agent.
Event: queue -> `PlantMonitoringSystem.process_agent`: `get_conditions` (readings) -> `process_flags` (neutral
facts) -> `ChromaManager.recall` (memories) -> `PlantAgent.run` (feel, answer, judge the answer) -> `manage_chat_history`.
Chat skips the queue: `PlantMonitoringSystem.answer`.

| Changing | Home | Also check |
|---|---|---|
| agent types | `src/used_types/agent_types.py` | `configs/agent_config.json`, workflow in `agent.py`, notebooks (type names are file names) |
| persona, workflow | `src/agent/agent.py` | `_shared/persona.md` |
| which tools an agent gets | `src/agent/tools.py` | persona text about memory |
| a tool, simulated sensor values | `src/helpers/tool_helper.py` | `src/agent/tools.py` |
| a flag | rule and message in `src/helpers/flagger_helper.py` | `src/plant_monitoring/flagger.py`, sensor values in `tool_helper.py`; an unmapped flag raises |
| thresholds | `configs/plant.json` | `Flagger._load_config` |
| mood over time, recalled feelings | `src/emotionality/emotional_model.py` | `src/emotionality/MATH.md` |
| what the body feels | `src/emotionality/needs.py` | `configs/plant.json`, `MATH.md` |
| judging an event: Jev, or classifier plus language model | `src/emotionality/appraiser.py` | `_shared/appraisal.md`; Jev needs `TYPESAFE_API_KEY` or `.secrets/jev_key` |
| history, summaries, saved results | `src/helpers/memory_helper.py` | notebooks read the saved JSON |
| long-term memory | `src/database/chroma_manager.py` | `recall` runs on every event; the memory tools are extra. Every simulated run has its own collection |
| tables | `configs/server.sql` | `DatabaseSchemaValidator` in `src/used_types/database_types.py` |
| sensor messages | `src/database/mqtt_manager.py` | firmware in `../Hardware/Plant_adapter/` |
| HTTP API | `src/api/api.py` (port 5000) | `src/frontend/chatwindow.py` |
| what it may not make up, in a draft and unasked | `src/inner_life/claims.py` | `respond` in `response.py`, `_claims` in `moment.py`, `MATH.md` 9m |

| games of the living plant | `src/inner_life/games.py`; things, riddles and dilemmas in `src/inner_life/game_lists.py` | "in a game" in `_shared/inner-life/persona.md`; hooks `_game`, `_played`, `_after_game` in `moment.py`; the guard in `response.py`; `forgetting.py` |
| its diary of photos of itself | `src/inner_life/photos.py` | what the eyes tell in `src/living/seeing.py`; `body_now` in `src/living/views.py`; `forgetting.py` |
| trials with made-up friends | `src/trials/`, `configs/trials/` | [trials](trials.md); shown by `src/living/page/trials.js` |
| coming back later to what a talk left open | `src/inner_life/later.py` | `own_time.py` tells it, `moment.py` wakes for it, `forgetting.py`, `MATH.md` 9n |
| running jokes | `src/inner_life/jokes.py` | `response.py` tells it, `forgetting.py`, `MATH.md` 9o |
| the clock | `src/utils/time_utils.py` | everything simulated |

Data flow: ESP32 -> MQTT -> MySQL -> `Flagger` -> flags. In `simulate`, flags come from a JSON file.
