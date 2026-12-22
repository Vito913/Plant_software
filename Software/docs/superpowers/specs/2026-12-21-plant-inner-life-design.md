# Plant inner life - design for rebuilding the plant agent

Status: draft for the owner to review. Written 2026-12-21, while the old agent was being repaired, so remarks about today's code describe it before those repairs. Paths are relative to `Software/`.

How to read the labels: **[Owner]** is something the owner asked for or chose. **[Proposal]** is this document's own call and can be overruled. Section 12 collects both. All numbers are starting values.

## 1. What we are building and why
A sensor board sits in a real plant. A server gives that plant a continuous inner life: it notices what happens to its body, is reminded of similar moments, feels something, sometimes speaks, and remembers. The same inner life can also run in a simulated environment, to study what each part contributes.

Two parts **[Owner]**:

1. **The living plant.** The plant's only job is to send readings from every sensor it has. The agent keeps running on the server.
2. **The lab.** Separate runs in environments that mimic the plant's, good and bad, to study emotion and emotional models embodied in a plant, with each part adding its own aspect of memory and emotionality.

The central idea **[Owner]** is to look at emotion the way a person would. A feeling always combines a judgement from internal needs with reasoning about it, coloured by similar past moments and how they felt.

### What went wrong in the thesis, and the answer here

| Weakness | Evidence | Design answer |
|---|---|---|
| Memory was never used | the memory agent made 0 memory tool calls | recall is a fixed step, not a tool the model may ignore (4.2) |
| A no-memory agent had memory on | `advance_emotional_text` in `src/used_types/agent_types.py` | one switch per part, and each run proves its switches worked (8.3) |
| One run per condition | 22 runs, results pooled over events | seeds and repeats; the run is the unit of analysis (8.5) |
| Sensors contradicted events | a bad run said "it's chilly" (`tl`) while the sensor tool returned 24.0 °C | events are computed from the readings, never written by hand (8.1) |
| Emotion came from wording | flag texts such as "Nice and refreshing" were scored by a text classifier | neutral facts; feeling starts from the body (4.1, 4.3) |
| Inner and expressed emotion agreed only 55-60% | also distorted by word-list tools that called 96-97% of replies positive | one feeling used everywhere, and a better measurement (4.4, 8.4) |

Reading the code showed two more. Agents given mood as text and as numbers read two different calculations (`current_pad` and `get_pad()`), so that thesis comparison mixed format with content. And `get_pad()` divides by the decay weights, so a single event never fades and its intensity is ignored.

## 2. Goals, non-goals and anti-goals
**Goals**
- Feeling follows the plant's condition. Rewording the same facts barely changes it.
- Similar situations bring back memories without being asked, and those memories change the feeling.
- Every part can be switched off alone, and the effect measured.
- The plant survives restarts, lost internet and broken sensors without losing its life.
- Any moment can be explained afterwards from its saved record.

**Non-goals for this version**
- Pumps or other actuators, cameras, microphones, several plants talking to each other.
- Training our own emotion model.

**Anti-goals: if we see these, we have gone wrong**
- Showing that software or a plant *really* feels. We study a model of emotion and its behaviour.
- Drama for its own sake. A quiet day should feel quiet.
- Forcing speech to match the inner state. People mask feelings too; we measure the gap, not hide it.
- Pushing the model with emotional event text, or tuning until the "bad" run looks sad.

## 3. Approaches considered

| | A. Keep repairing in place | B. New core beside the old agent | C. Language model does everything |
|---|---|---|---|
| Idea | add recall and needs to `src/agent` | small independent parts in `src/inner_life/` | one prompt with sensors, mood and history |
| For | least new code; keeps API and database | parts testable and switchable; old agent stays as baseline | fastest to a charming demo |
| Against | LangGraph, database, classifier and a global clock are entangled; parts are hard to isolate | more work first; two agents exist for a while | mood is whatever it writes; no clean ablation; drifts with model versions; useless offline |

**Recommendation: B.** The owner chose to repair first and then rebuild; B is the proposed form of that rebuild. The repair is still worth finishing: it gives a working agent now and a fair baseline later. C survives in a small role: the language model writes speech and memories, but never decides the feeling.

## 4. The inner-life core
A *moment* is one pass through the core, started by an event, a chat message or a scheduled reflection.

```
 readings (real plant or simulator)          chat message
        |                                          |
   1 BODY      neutral facts + needs + gut feeling |
        |<-----------------------------------------+
   2 RECALL    a few memories surface   <--- current mood biases the search
        |
   3 APPRAISAL gut feeling + reasoning, nudged by how it felt last time
        |
   4 MOOD      emotion (hours) on top of mood (days)
        |
   5 RESPONSE  words, or silence
        |
   6 REFLECTION  its own words nudge the feeling, within limits ---> back to MOOD
        |
   7 MEMORY    facts + feeling + story, saved ---> found by a later RECALL
```

Feelings use the thesis scale: pleasure, arousal and dominance (PAD), each from -1 to 1.

| Part | Takes in | Gives out | When switched off |
|---|---|---|---|
| 1 Body | readings, plant's normal ranges, time | facts, needs, gut feeling | facts still flow; no gut feeling |
| 2 Recall | facts, needs, mood, stored memories | up to 3 memories and why each surfaced | returns nothing |
| 3 Appraisal (reasoning) | facts, needs, facts of recalled memories | reasoned feeling, importance, emotion name | gut feeling alone |
| 4 Mood | the new feeling, time passed | current emotion, mood, open episodes | each event starts from the baseline |
| 5 Response | persona, facts, feeling, memories, last 4 exchanges | reply, or silence | nothing said, reflection idle |
| 6 Reflection | facts, feeling, own reply | small correction; closed episodes | no correction |
| 7 Memory | the finished moment or episode | stored memory | nothing written or read |

Every part is a plain Python function or small class. The clock, judge, language model, text-similarity model and storage are passed in, so tests need no network. The old code keeps simulated time in one global clock; here every call receives `now`, so many simulated plants can run side by side. The live adapter gets `now` from `get_time()`, as the repository rules require.

### 4.1 Body: neutral facts, needs and gut feeling
- **Facts** are fixed sentences filled in by code, with no language model: "Soil moisture is 9%. The usual range is 10 to 60%. It was 14% at this time yesterday." No "nice", "sadly" or advice.
- **Needs:** water, warmth, air moisture, light, rest (darkness at night) and calm (not being moved). Each has a comfort level from 0 to 1, a direction (improving, steady, worsening), a duration and a reliability.
- **Gut feeling** is arithmetic on the needs. Discomfort lowers pleasure, relief raises it. Sudden or urgent change raises arousal. Dominance falls when a need has stayed unmet for long.
- Every sensor is used: temperature, humidity, soil moisture, brightness, light colour and colour temperature, and shock. Derived values include drying power of the air, day length, drafts and artificial light.

### 4.2 Recall: memories that come by themselves
Recall runs in every moment, before the feeling is formed **[Owner: appears by itself, biased by mood]**.

- A memory's score is mostly *situation likeness* (same needs, same kind of event, similar text), multiplied by how strong the memory still is, plus a smaller bonus when it felt like the plant feels now.
- The mood bonus is at most 25% of the score. One of the three places always goes to the best situational match regardless of mood. Otherwise sadness finds only sad memories and the plant spirals.
- Below a minimum score nothing surfaces. Being reminded of nothing is a normal result.
- Each surfaced memory records its reasons, so we can check that recall made sense.

### 4.3 Appraisal: gut and reasoning together
Reasoning uses a **judge**: a model that answers fixed, typed questions about the situation instead of writing text. The first judge is Jev **[Owner: Jev or similar]**. Questions follow Scherer's checks from the thesis:

| Question | Type | Feeds |
|---|---|---|
| How unexpected is this, given recent days? | score | arousal |
| Does it help or harm the plant's current needs? | score | pleasure |
| How likely is relief, and who could bring it? | score | dominance |
| How much does it matter? | score | strength, importance for memory |
| What caused it: natural cycle, a person, unknown? | choice | episode description |
| Which emotion name fits best? | choice | label for logs and analysis only |

A fixed table turns the answers into a reasoned feeling. The combination is:

1. New feeling = half gut feeling, half reasoned feeling.
2. If memories surfaced, move it up to 25% of the way towards how those moments felt.

If either half is switched off, the other counts fully. If memory is off, step 2 disappears and nothing else changes, which makes memory's effect clean to measure. The judge sees only the *facts* of recalled memories; their feelings enter only through step 2, so they are not counted twice.

**Rules for Jev.** It takes text or JSON plus typed questions and returns probabilities. Independent papers from 2026 report that it is not deterministic, can follow an option's name over its definition (worst with yes/no), and stays confident when the evidence is missing. Therefore:
- Use descriptive option names, never yes/no. Describe score levels as concrete situations.
- Do not ask about a need whose sensor is unreliable. Code decides that, not Jev.
- Pin an exact version (`jev-1.14.0` in the docs today, not `jev-latest`) and save every question and answer.
- Before trusting it, compare it with about 100 situations labelled by hand.

**Other judges behind the same interface:** simple rules (offline), recorded answers (tests, exact replay) and DistilRoBERTa (thesis baseline). DistilRoBERTa reads emotion in *wording*, so on neutral facts it will mostly say "neutral". So in its comparison run the gut feeling alone shapes the reply, and the score of that reply then supplies the reasoned half. A local typed-decision model such as Laya (about 421M parameters, card says Apache 2.0) is worth a short trial on the Pi. It is not assumed to be fast or good enough.

### 4.4 Mood: one state, two speeds
- **Emotion** reacts to the moment and halves in about 3 hours. **Mood** absorbs a little of each emotion and halves in about 2 days. Both return to the plant's baseline temperament.
- An important feeling opens an **episode** with a cause ("dry soil since Tuesday"). It closes when the need is met or the feeling fades, not after a fixed time.
- There is exactly one current feeling. Response, recall and logs all read it. The prompt gets it in words; the numbers are saved.

### 4.5 Response and reflection
- The language model receives persona, neutral facts, current feeling, surfaced memories and recent exchanges. This is where things combine to give richer emotional responses **[Owner]**.
- Reflection then feeds the reply back **[Owner: this triggers the internal mechanisms]**. The judge is asked whether the reply shows acceptance, worry, hope or blame. That may shift arousal and dominance by up to 0.15 and pleasure by up to 0.05. The plant can calm itself; it cannot talk itself out of being thirsty.
- In the thesis, scoring the agent's own reply pushed mood upwards. These limits prevent a repeat.

### 4.6 Memory: written from the feeling, slow to fade
A memory is written when an episode closes, when a single moment is very important, and once each night.

| Kept | Written by | Can change? |
|---|---|---|
| facts and readings of the moment | code | never |
| feeling before, at its peak and at the end | code | never |
| story, 1 to 4 sentences in first person | language model, given the facts **and** the feelings | no; later stories may refer to it |
| strength, last recalled, times recalled | code | yes |

- The story is told from how the plant actually felt **[Owner]**. The judge checks that its tone does not contradict the saved feeling. On a clash it is rewritten once, then kept with a warning.
- **Fading** **[Owner: decay, but not quickly]**: a mild memory halves in strength in about 30 days, a very emotional one in about a year. Being recalled strengthens it, at most once a day and up to a ceiling.
- A faded memory stops surfacing by itself. It is not deleted, and a deliberate search can still find it.
- **Storage [Proposal]:** one SQLite file per life, with similarity computed by a small local model (such as all-MiniLM-L6-v2) and compared in memory. Thousands of memories are small enough for this. The owner recalls memory working when the Docker services were up, and that dependence is the weakness: no Chroma server meant no memory. If the owner prefers Chroma, it fits behind the same interface.

## 5. How it maps onto the folders
**[Owner]** The folder structure works as the agent architecture; real-time and concurrent work stays in Python.

| New stage folder | Core part | Who does the work in a folder run |
|---|---|---|
| `stages/01_sense/` | Body | script |
| `stages/02_recall/` | Recall | script |
| `stages/03_appraise/` | Appraisal | coding agent answers the questions, script combines |
| `stages/04_feel/` | Mood | script |
| `stages/05_respond/` | Response | coding agent |
| `stages/06_reflect/` | Reflection | coding agent answers, script applies limits |
| `stages/07_remember/` | Memory | coding agent writes the story, script stores it |

- Each stage keeps today's contract: `CONTEXT.md` with one job, inputs, "do not load", outputs and a check.
- Stage outputs use the same data shapes as the Python core. A saved live moment can be opened as folders, inspected stage by stage and re-run from any stage.
- Persona, judge questions and the memory-writing prompt live once, in `_shared/inner-life/`, and Python loads them from there. This reverses today's direction, where `_shared/` copies text out of `src/`.
- The five current stages describe the old agent. They stay until the core works, then are replaced in one step.
- Sensor intake, timers, the simulator, parallel runs and the web API remain Python only.

## 6. The living plant
Path: board -> MQTT broker -> recorder -> core -> chat page. The recorder stores every reading first, whatever state the agent is in.

**Raspberry Pi 5, 8 GB.** Only the broker and one agent process are needed. The rebuild needs no MySQL, Chroma or PyTorch at run time. Target: under 1.5 GB of memory in total, measured in step 10 rather than assumed.

**Board changes: dropped by the owner on 2026-12-21, the board stays as it is.** The list below records its limits, which the server has to allow for. Today's firmware sends every 10 seconds, without time stamps and without storing anything while disconnected.
- Add a time stamp, message number and restart number. Keep unsent readings and send them later.
- Report a status per sensor. Today a failed light sensor can look like darkness, and very wet soil below the calibrated range is rejected as a failed reading.
- Catch shocks by interrupt. Reading the soil sensor can block the loop for up to 2 seconds, which hides taps.
- Raise the MQTT packet size; the message is already close to the library's usual 256-byte default.
- Require a broker password. Today it allows anonymous access, and the board connects to a public address.

| Situation | What the plant does |
|---|---|
| No internet on the server | body, recall, mood and storage continue; the rules judge stands in and the moment is marked; no generated speech |
| Internet returns | one short reflection covers the gap; old feelings are not rewritten; no flood of messages |
| Board silent for 5 minutes | needs keep their last value, marked old; after 30 minutes they are unknown |
| Late readings arrive | stored with their true time; only the latest situation can start a moment |
| One sensor missing, stuck or impossible | that need drops out of the gut feeling and the judge's questions; a neutral fact says so |
| Judge or language model returns an error | retry once, then use the fallback; the reason is saved |
| Restart or power cut | load the last complete moment, let the feeling fade for the time away, continue |

Missing data is never treated as suffering.

**Not losing its life.** Each moment is saved in one transaction: complete, or not there. A daily copy goes to another device. A life has its own id and file, and lab plants can never open it. An SSD is safer than an SD card.

**When it speaks.** It always answers a person. Otherwise an urge to speak grows with the strength and change of feeling, how long a need has gone unmet and whether someone just touched it, and drops after speaking. Default: at most one unprompted message an hour and four a day, none at night. Silent moments are still felt and remembered.

## 7. Constraints
- Real runs cost money: tests use fakes, and a paid run needs the owner's approval and a spending limit.
- Jev works only online. Neither it nor the language model gives exactly repeatable answers.
- Hosted models change or disappear. Every result stores the exact model name, prompts and settings.
- Chat and sensor facts sent to Jev or OpenAI leave the house.

## 8. The lab
### 8.1 Environment simulator
A small physical model holds the *true* state: soil water, temperature, air moisture, light and touch. Soil dries faster in warm, dry, bright air; watering, drafts and clouds change the state. Simulated sensors add noise and faults, and send the same message format as the board. The same Body code turns those readings into facts.

So an event cannot contradict the sensors. A test enforces it: every event names the readings that caused it. A scenario file may say "do not water until day 4". It may not say "send the event *dry soil*".

### 8.2 Scenarios

| Scenario | Purpose |
|---|---|
| Good week | regular care, normal variation, some dull hours |
| Bad week | late watering, heat, drafts, too little light, disturbed nights |
| Bad, then recovery | does the feeling recover when the condition does? |
| Two pasts, same day | one plant had a good past, its twin a bad one; both then live an identical test day |
| Long months | rare events over simulated months, to test fading, which a three-day run cannot show |
| Reworded | identical readings, facts phrased neutral, cheerful or gloomy; feeling should hardly move |

All arms with the same seed see exactly the same environment. The simulated caretaker does not react to what the plant says, otherwise arms would no longer be comparable. The lab always generates a reply, so replies can be compared; the live speaking rule is only logged.

### 8.3 Ablation matrix

| Arm | Body | Reasoning | Mood carries over | Reflection | Memory and recall | Isolates |
|---|---|---|---|---|---|---|
| 1 Full | on | on | on | on | on | reference |
| 2 No feelings | facts only | - | - | - | - | emotion as a whole |
| 3 No memory | on | on | on | on | **off** | memory |
| 4 No body feeling | **facts only**, no needs or gut | on | on | on | on | needs |
| 5 No reasoning | on | **off** | on | on | on | rationalising |
| 6 No carry-over | on | on | **off** | on | on | mood and episodes |
| 7 No reflection | on | on | on | **off** | on | reacting to itself |
| 8 Mood-blind recall | on | on | on | on | **no mood bonus** | mood bias in recall |
| 9 Shuffled recall | on | on | on | on | **random memories** | relevance, versus merely more text |
| 10 Wording judge | on | **DistilRoBERTa** | on | on | on | Jev versus the thesis approach |

Two outside references: the repaired `complex` and `advance_emotional` agents, fed the same event stream.

**Each run proves its own setup.** It saves the resolved switches and counts what happened. No-memory runs must show zero reads and writes. Memory runs must show memories stored and surfaced. A run that fails is invalid and is reported as such, not quietly dropped. This check alone would have caught both thesis memory faults.

### 8.4 Measures
Chosen before the main study. Main measures:

1. **Memory effect.** In "two pasts, same day": how differently do the twins feel and speak on the identical day, compared with the same difference without memory? Mood and recent exchanges are reset before the test day, so the past can only act through memory.
2. **Expression fits condition.** Does the tone of the reply follow the plant's *true* simulated wellbeing?
3. **Inner and expressed agreement.** Does the pleasure value just before speaking rise and fall with the tone of the reply? The tone is rated by a model that is neither speaker nor judge, checked against blind human ratings of about 100 replies.

Supporting: change under rewording, recovery time, emotional range, share of runs stuck in a negative spiral, relevance of recalled memories, invented facts in stories, response time and cost.

Inner feeling following wellbeing is **not** a finding when Body is on: both are computed from the same ranges. It is only a check that the wiring works.

### 8.5 Judging the results honestly
- Plan 10 seeds per arm and scenario. First run a pilot with 3 other seeds, use its spread to set the final number, then freeze settings, measures and exclusions. Never tune on the main seeds.
- The unit is a run, not an event. 150 replies from one plant are not 150 independent samples.
- Compare arms pairwise on the same seed. Report effect sizes with uncertainty ranges, not only p-values, and correct for multiple comparisons across the main measures.
- Repeat some identical runs. That difference is the noise floor; smaller effects are not claimed.
- Publish null results and invalid runs. "Memory made no difference" is a valid outcome.

### 8.6 Estimating cost
`cost = runs x events x (tokens in x input price + tokens out x output price)`, added up per kind of call. Measure tokens in the pilot, check prices that day, add 30%, then ask the owner before the main study.

Illustration, with assumed tokens: 157 events per run (the thesis average), a reply using 1,500 in and 120 out, and 20 stories using 1,200 in and 150 out. That is about 260,000 tokens in and 22,000 out per run. The standard OpenAI prices listed on 2026-12-21 were $0.15 / $0.60 per million for `gpt-4o-mini` and $0.75 / $4.50 for `gpt-5.4-mini`. That gives roughly $0.05 or $0.29 per run. Ten arms x two scenarios x ten seeds is 200 runs: about $10 or $59. Jev was listed near $0.04 per million input tokens; two calls of 1,000 tokens per event add about $3 in total. Further scenarios, repeats, tone rating and the pilot come on top. The language model is still to be chosen.

## 9. Reused, kept as baseline, retired

| What | Fate |
|---|---|
| Sensor board, MQTT broker, calibration | reused, with the firmware changes in section 6 |
| Rules in `flagger_helper.py` | thresholds and formulas reused; its message texts are not |
| Emotion-to-PAD values in `emotion_helpers.py` | reused for emotion names and the DistilRoBERTa judge |
| Flask API and Streamlit chat page | reused; they get a connection to the new core |
| Repaired old agent, DistilRoBERTa, flag timelines | frozen as thesis baseline |
| LangGraph, MySQL, Chroma, memory tools, wake-up dream text | not used by the core; removed from the live setup only after step 12 and the owner's agreement |

## 10. Build order
Each step suits one subagent, owns its files and passes its own tests. No step edits `src/agent`, `src/emotionality` or another step's files. Paid models are used only, with approval, in the hand-labelled check of step 3 and in steps 9, 10 and 12.

| Step | Owns | Done when |
|---|---|---|
| 0 Finish the repair | existing `src/` (under way) | the owner accepts it; the commit is marked as baseline |
| 1 Contracts | `src/inner_life/types.py`, `ports.py`, `config.py`, `tests/inner_life/fakes.py` | data shapes agreed; contradictory switches are refused |
| 2 Body | `senses.py`, `body.py` | tables of readings give the expected facts, needs and gut feeling; missing sensors handled |
| 3 Judges | `judges/` | all judges pass one shared test set; Jev is tested on recorded answers |
| 4 Memory | `store.py`, `recall.py`, `fading.py` | the right memory surfaces; fading over a year; a crash in mid-save loses nothing earlier |
| 5 Feeling | `appraisal.py`, `mood.py` | combination, limits, fading and episodes match worked examples |
| 6 Voice | `response.py`, `reflection.py`, `storytelling.py`, `_shared/inner-life/` | prompts hold neutral facts; reflection limits hold; stories receive the feelings |
| 7 Simulator | `src/lab/simulator.py`, `configs/scenarios/` | same seed, same readings; good and bad differ in true wellbeing |
| 8 One moment | `src/inner_life/moment.py` | a simulated week runs on fakes, free of charge; restart in the middle gives the same result |
| 9 Lab | `src/lab/run.py`, `checks.py`, `analyse.py` | all arms pass their setup checks on fakes, then a small approved pilot |
| 10 Living service | `src/living/`, its own compose file | internet, board and power-cut tests pass on the Pi; memory use measured |
| 11 Firmware | - | dropped by the owner on 2026-12-21: the board works and stays as it is |
| 12 Side by side | configuration only | two weeks beside the old agent on the same readings, then the owner decides |
| 13 Folders | `stages/`, `_shared/`, `_tools/plant.py` | a saved moment can be replayed as folders; link and sync checks pass |

Step 1 comes first and alone. Steps 2 to 7 can then run in parallel. Step 8 needs 2 to 6; its simulated week needs 7. After step 8, steps 9, 10 and 13 can run in parallel; step 12 needs 10. Files without a path in steps 2 to 6 belong in `src/inner_life/`, and each step adds its own tests in `tests/inner_life/` or `tests/lab/`.

## 11. Risks

| Risk | Sign | Response |
|---|---|---|
| Negative spiral through mood-biased recall | mood stays low after needs are met | limits in 4.2 and 4.3; "bad, then recovery" must pass before going live |
| Feeling is only a restated thermometer | reasoning and memory arms equal the full arm | report it; look for situations where judgement should matter |
| Too many hand-picked numbers | results flip with small changes | all in one settings file; repeat key results with values 25% higher and lower |
| Jev changes, disappears or is poorly calibrated | drift against the hand-labelled set | pinned version, recorded answers, replaceable judge |
| Simulator too tidy | live moments look unlike lab moments | compare with recorded real days; claim lab results only for the lab |
| Soil sensor corrodes and drifts | slow trend without watering or drying | wear warning, recalibration date, need marked unreliable |

## 12. Who decided what
**Decided by the owner**
- What it is: a combination of body and reasoning, neither a plant nor an agent but something else. Asked about it, it says so honestly.
- Two parts: living plant and good/bad experimental runs, using every available sensor.
- Repair the current agent first, then rebuild, with the work split over several subagents.
- Emotion combines internal needs with rationalising, biased by similar moments and how they felt.
- Memories surface by themselves, are searched with the current mood, and fade slowly.
- Event text is neutral; combining facts, feelings and memories feeds back into the emotional mechanisms.
- Memory summaries are written from how the agent feels.
- Jev or a similar model replaces DistilRoBERTa, which remains the thesis baseline.
- Folders act as the agent architecture; real-time and concurrent work stays in Python.

**Proposed here, open to change**
- Building a new core beside the old one, its seven parts and their order.
- The six needs, the judge's questions, and all weights, limits, half-lives and thresholds.
- Emotion and mood as two speeds, and the limits on how far reflection can shift a feeling.
- Faded memories being kept but no longer surfacing, instead of being deleted.
- SQLite and a local similarity model instead of Chroma and MySQL.
- Seven new stages replacing the five, with prompts moving to `_shared/inner-life/`.
- When the plant speaks, that missing data causes no distress, and the lab's scenarios, arms and measures.
- The new living plant starts as a new life, without the thesis runs as memories.

## 13. Questions only the owner can answer
1. **What is the lab for?** A publication or thesis follow-up needs human raters and the full study. A personal project can start with arms 1, 2, 3 and 9.
2. **What may it cost?** A monthly limit for the living plant, and a total for the lab.
3. **May chat messages and readings go to Jev and OpenAI**, including those of other people who talk to the plant? If not, local models become a requirement and speech on the Pi will be slower and simpler.
4. **Where should the plant speak, and when should it be quiet?** Chat page only, or also phone or loudspeaker?
5. **Is the original plant and sensor board still working**, and can you recalibrate the soil sensor and update the firmware?

## Sources
Thesis chapters in `../Documentation/thesis/BODY/`; code and saved results in this repository; Jev documentation (<https://docs.typesafe.ai>); studies of Jev, [arXiv 2612.07552](https://arxiv.org/abs/2612.07552) and [arXiv 2609.26758](https://arxiv.org/abs/2609.26758); prices from [OpenAI](https://developers.openai.com/api/docs/pricing) and [Vercel](https://vercel.com/ai-gateway/models/typesafe-ai/jev), read on 2026-12-21.
