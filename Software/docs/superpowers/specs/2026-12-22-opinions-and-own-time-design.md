# Opinions and own time - design

**Why.** The plant only answered. It should know whom it deals with, stay hurt when hurt, and live between talks.

**Approaches considered**

| Way | Gives | Costs |
|---|---|---|
| The language model keeps opinions in text | least code | drifts, can be talked out of a grudge, cannot be tested |
| Code keeps evidence, the model reads words and speaks (chosen) | explainable and testable numbers, natural words | one more call per message |
| A tool-using conversation that never ends | freest | context grows without end, costs most |

**Opinions.** `listening.py` turns words into a form (effect, offence, apology, promise, news about others); `opinions.py`
does the rest without a model. Formulas and sources: [MATH.md](../../../src/inner_life/MATH.md), 9b.

**Own time.** `own_time.py`. The environment tells what there is, the plant picks one act in a fixed form, code carries it
out and tells what came of it, until it sleeps for as long as it chose. Each step gets a fresh prompt, so nothing grows.
People come first. Limits: [living.md](../../living.md).

**World.** `src/living/world.py`: a simulated room in the dry mode, listed devices at home. Board and firmware unchanged.

**Left out on purpose:** checking who somebody is, reading the internet, writing files outside its own life.
The lab has the arm `no_opinions`. It does not run own time, so results of the lab say nothing about that.
