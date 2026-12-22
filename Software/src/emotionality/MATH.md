# Mathematics of the emotional model

A feeling is a PAD vector: pleasure, arousal and dominance, each from -1 to 1. An event becomes one in
four steps: the body feels it, the mind judges it, similar past occasions colour it, and the mood takes
it in. The first two always happen together when there are sensor readings.

| Step | Code |
|---|---|
| 1 body | `needs.py`, `feel_body` |
| 2 judgement | `appraiser.py`, `JevAppraiser`, `ClassicAppraiser` |
| 3 body and judgement, 4 recall, 5 mood, 6 episodes | `emotional_model.py` |

The weights below are design choices, not measured values. They are named constants in the code or
written in the functions named here. `[x]` means x limited to 0 to 1.

## 1. The body

Each reading has an unmet need $n$ from 0 (inside the comfortable range of `configs/plant.json`) to 1.
Outside the range it grows linearly: temperature is fully unmet 10 degrees outside, humidity and soil
moisture at 0 % or 100 %. Light is needed from 9 to 18 h (enough at 400 lux), darkness from 21 to 6 h
(disturbed above 150 lux), and neither at dawn and dusk. Light uses a logarithmic scale.

| Quantity | Formula |
|---|---|
| discomfort | $d = 1 - \prod_i (1 - w_i n_i)$, with $w$ = soil 1, temperature 0.9, light 0.6, humidity 0.5 |
| relief | $r = \max(0, d_{before} - d_{now})$, both at the current hour |
| speed | $v$ = fastest change per hour / fast change (soil 20, temperature 5, humidity 20, light 3 tenfold steps), at most 1 |
| wear | $u = (1 - e^{-h / 12}) \cdot \min(1, 2d)$, with $h$ the hours of the longest unmet need |
| comfort | $c = 1 - \min(1, 4d)$ |

$$
P = 0.2c - d + 0.8r \qquad A = -0.1c + 0.5d(1 - u/2) + 0.6v \qquad D = 0.1c - 0.3d - 0.6u + 0.3r
$$

Intensity is $\max(0.1, d, r, 0.6v)$, or 0 without readings.

## 2. The judgement

Scherer's checks: novelty $n$ (0 to 1), pleasantness $p$, goal conduciveness $g$ and norm compatibility
$m$ (-1 to 1), coping potential $k$ (0 to 1), and importance $i$ (0 to 1).

- **Jev** answers one Score question per check. A score from 0 to the top level is divided by the top
  level; the two-sided checks become $2s - 1$.
- **Classic** asks the language model for the checks and the intensity. Its feeling is half the
  classifier's emotion, mapped to PAD, and half the checks. `classifier_share=1` gives the thesis setup.
  If the answer cannot be read, the classifier's feeling is kept with intensity and importance 0.2.

## 3. From checks to feeling

$$
P = 0.4p + 0.45g + 0.15m \qquad A = 0.45n + 0.4i + 0.25\max(0, -g) - 0.2 \qquad D = 0.8(2k - 1)(0.2 + 0.8i)
$$

$$
I = \max(0.5n, |p|, |g|, |m|) \cdot (0.4 + 0.6i)
$$

The same harm with high coping potential gives anger, with low coping potential fear. Classic uses the
language model's own intensity instead of $I$.

Body and judgement are averaged, weighted by their intensities, and the event keeps the higher intensity.
Mild comfort therefore cannot silence harsh words. The event's importance is the higher of the judged
importance and $d$. Without readings (`conditions=None`, the agent's own reply) only the judgement counts.

## 4. Recalled feelings

Each memory $j$ has weight $w_j$ = relevance x strength, 0.5 for either when unknown. With $R$ the
weighted mean of the remembered moods:

$$
E = (1 - q)E_{now} + qR \qquad q = 0.25 \cdot \min\left(1, \sum_j w_j\right)
$$

The intensity becomes $\max(I, q \cdot \max|R|)$, so a memory can stir a feeling by itself.

Why this cannot spiral: remembered moods are at most as strong as the strongest past mood, and only a
quarter of that returns each round. Memory can delay the fading of a feeling but not make it stronger
than the events that caused it.

## 5. The mood

There is one mood. `get_pad()`, `current_pad` and `get_pad_text()` all read it. An event moves it part of the way:

$$
M \leftarrow M + (E - M) \cdot I \cdot (1 - stability)
$$

Between events it fades to neutral with time alone, $t$ in hours:

$$
M(t) = M_0 \cdot e^{-\lambda_x t} \qquad \lambda_P = \lambda \quad \lambda_A = 0.95\lambda \quad \lambda_D = 1.05\lambda \quad \lambda = 0.1
$$

About a tenth is left after a day. As each step is a weighted mean of values from -1 to 1, so is the mood.

## 6. Episodes

An event with importance of at least 0.6 starts an episode with severity $I \cdot i$. It lasts
$24 \cdot stability \cdot I \cdot i \cdot e^{-\lambda}$ hours, at least 1 and at most 24, and is gone when that time is
over. The same event again extends it, up to 24 hours from its start.
