# Memory - how history becomes a memory

From `src/helpers/memory_helper.py`. When the history reaches 16 messages, summarise the oldest and keep
the last 8. A memory has two parts, kept apart so that the facts stay facts. Each summary is a memory of its own:
in the folders a new `## memory` section at the end of `memory.md`, never in place of an earlier one.

`summary`:
> "summary": one to four sentences, first person, past tense. Only what happened: what I sensed, what a person
> said or asked, what I said or did. Keep what I sensed apart from what a person said. Plain and neutral: no
> feelings, no judgement, no comfort, and nothing that is not in the experiences.

`How it felt:`
> "felt": one to three sentences, first person. How it felt to me, in my own words, and why, given this state:
> Let that state decide the tone and the strength. If it is unpleasant, say so plainly: no silver lining, no
> reassurance, no gratitude that was not there. If it is pleasant or flat, say that. Do not use numbers.

In `src/` a memory is also stored with its mood and readings. It comes back by itself when an event has
similar words or readings, or when the plant is in a similar mood, and fades over weeks to months.
