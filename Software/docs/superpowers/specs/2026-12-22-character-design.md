# Character - how life slowly shapes the being

Approved by the owner in conversation, 2026-12-22. Status: built 2026-12-22 in `src/inner_life/character.py`.
Some starting values changed because they broke an approved property; the present ones are in section 9 of `src/inner_life/MATH.md`.
Open for the owner: one terrible day stays within 1.5% of the distance between the two limits, but reaches 3% of the distance
from birth to one limit.
Extends [plant inner life](2026-12-21-plant-inner-life-design.md): emotion lasts hours, mood days, character months.

**Owner's wish:** what happens must not traumatise it, but must mould it over time.
**Approved:** the four things that shift, the four protections, a nightly update, a reason with each change, its own
switch, and the pace: noticeable after about 3 weeks, clearly different after 3 months.
The numbers and formulas below are the builder's starting values, not measurements.

## What shifts

| Part | Born with | Limits | Learns from | Acts on |
|---|---|---|---|---|
| Resting mood | `Settings.temperament` | 0.15 either way per scale | how it felt over the whole day | where emotion and mood fade to |
| Trust, per need | 0.5 | 0 to 1 | a need met again raises it, more when help came soon; a day unmet to its end lowers it | expected relief, by at most 0.2 |
| Sensitivity, per need | 1 | 0.7 to 1.3 | long or repeated hardship raises it; the same thing without harm lowers it | weight of that need in the gut feeling |
| What is normal | nothing | - | things that return at about the same hour | how unexpected they are |

Facts, comfort and measurements never change with character. It feels differently about 9% soil moisture; it still is 9%.

## How it moves

- Once a night, with the look back on the day. If nights were missed, each gets its own step, without evidence.
- Each step goes a fixed share towards what the day taught: 1.5%, which halves the distance in 45 days. That gives 28%
  of the way after 3 weeks and 75% after 3 months.
- A day that teaches nothing about a part moves it back towards what it was born with, halving in 180 days.
- A step is saved with old value, new value and the reason in neutral words.

## Why it does not traumatise

1. **Patterns, not events.** One day is one step, however terrible: at most 1.5% of the way to a limit.
2. **Endings count.** Hardship followed by help raises trust, so it can make the being more resilient.
3. **Painful memories soften.** When one surfaces while all known needs are met, its pull on the present feeling drops
   by 5%, at most once a day and never below 40%. Facts, story and original feeling are kept unchanged.
4. **Always a way back.** Limits are hard, and equal days in the other direction undo any change.

There must be no loop in which a low resting mood lowers the day, which lowers the resting mood. So the day counts as
its distance from the present resting mood, and a test holds that a comfortable life ends near the same character from any start.

## How it is tested

- Switch `character`; off means as born, every day. A saved life without character loads as born.
- One terrible day in a good month: character afterwards within 1.5% of a limit from its twin without that day.
- Three good months, three neglected ones, and three hard ones where help always came: three different characters,
  and the third trusts more than the second.
- Neglect, then good care: it recovers, and the time that takes is reported.
- New lab experiment, "two upbringings": months of different care, then the same day.
- In "two pasts, same day" character is held as born. Otherwise the past would act through character too, and that
  experiment could no longer show what memory does by itself.
