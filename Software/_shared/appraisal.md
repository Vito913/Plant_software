# Appraisal - how an event becomes a change in mood

The checks come from `src/emotionality/appraiser.py`. Judge what the event means to a plant that wants to
stay alive, to grow and to be cared for. Judge the event itself, not only its wording:

> "novelty": 0 routine to 1 surprising,
> "pleasantness": -1 unpleasant to 1 pleasant in itself,
> "goal_conduciveness": -1 harms what the plant wants to 1 helps it,
> "coping_potential": 0 helpless to 1 can easily deal with it,
> "norm_compatibility": -1 wrong treatment to 1 good treatment, 0 when nobody's behaviour is involved,
> "importance": 0 to 1, how much the event matters to the plant,

The script does the rest: what the body feels from the readings, joining body and judgement, fading, and
episodes when importance reaches 0.6. The maths is in `src/emotionality/MATH.md`.

Difference from `src/`: there Jev answers the checks, or a classifier and language model without a Jev key.
Here you do, and recalled memories do not colour the mood. Do not mix these runs with thesis results.
