# Scenarios - what happens around a simulated plant

Read by `Scenario.load` in `src/lab/simulator.py`. A file names causes: weather, care, happenings and faults. What
the plant notices, such as dry soil, is worked out from the readings. Unknown keys are refused.
How to run them: [lab](../../_shared/lab.md).

| File | For |
|---|---|
| `good_week.yaml`, `bad_week.yaml` | does feeling follow the condition? |
| `bad_then_recovery.yaml` | five bad days, then five good ones |
| `two_pasts_good.yaml`, `two_pasts_bad.yaml` | eight different days, then an identical day 9 |
| `long_months.yaml` | rare events in 150 days, to study fading |
| `upbringing_good.yaml`, `upbringing_neglected.yaml`, `upbringing_helped.yaml` | three different months, then an identical day 92 |
| `neglect_then_care.yaml` | three months of neglect, then nine of good care |

## Format

Times are local: `day 4 09:30`, where day 1 is the date of `start`. A plan item may repeat with `every_days` and
`until`, which has to be later than `at`. Nothing can be planned after the last step, which comes one step before the end.
Everything except `name`, `purpose`, `start` and `days` has a default.

| Key | Holds |
|---|---|
| `start`, `days`, `timezone`, `step_minutes` | local start, length, zone, minutes between messages (10) |
| `place` | `latitude`, `longitude` |
| `outdoor` | `year_mean`, `year_swing`, `day_swing` in C, `humidity` in %, `clouds` 0 to 1 |
| `room` | `heating_day` (7 to 23 h), `heating_night`, `lamp: {on, off, lux, kelvin}`, `window`: the side that it faces, such as `east`, for direct sun in the morning |
| `plant` | state at the start: `soil_moisture`, `temperature`, `humidity`, `light_share` |
| `caretaker` | `water: {at, ml}`, `mist: {at, ml}`, `move: {at, light_share}`, each a list |
| `touches`, `chat` | lists of `{at, times}` and `{at, text}` |
| `happenings` | list of `{kind, from, to}` and the keys below |
| `test_day` | `from` and the four keys of `plant` |
| `character` | `grows`, or `held`: as born in every arm |

`light_share` is the part of outdoor light that reaches the plant: 0.06 near a window, 0.0015 in a dark corner.
10 ml of water is 1% of soil moisture.

| Kind | Extra keys |
|---|---|
| `draft` | `strength`, up to 1 |
| `weather` | `warmer` in C (below 0 is colder), `clouds` |
| `heating_failure`, `lamp_left_on`, `connection_lost` | none |
| `sensor_fault` | `sensor`: `air`, `soil`, `light` or `touch`; `fault`: `failed`, `missing`, `stuck` or `out_of_range` |

A fault looks as the real board shows it: a failed light sensor reads 0 lux, just like darkness. Readings and taps
of a lost connection never arrive.

## The identical test day

Weather and noise come from the seed and the time since `start`, not from the plan. So twins with equal `start`,
`outdoor`, `place`, `room` and step get equal ones. What still differs is the state, so `test_day` sets it at
midnight. Late care brings both pasts close to it first, which keeps that step small. From `test_day` on, keep
the plans equal in both files; a test checks the result. Plan nothing between the last step before midnight and
midnight: taps and words arrive with the next message, so they would fall on the test day.

`src/lab/checks.py` knows the twins by their two file names.
