# Mathematical Description of the PAD Emotional Model

## What is the PAD Model?

The PAD model is a way to describe emotions using three numbers:

- **Pleasure (P):** How pleasant or happy you feel (positive = happy, negative = unhappy)
- **Arousal (A):** How excited or energized you feel (positive = excited, negative = calm or sleepy)
- **Dominance (D):** How much in control or powerful you feel (positive = in control, negative = powerless)

Each value usually goes from -1 (very low) to +1 (very high).

---

## 1. Additive, Decaying Responses for Each Event (Superposition Principle)

Instead of updating PAD in-place, you can keep a list of all recent events. Each event has its own PAD vector, timestamp, and decays over time. The total affect is the sum of all these decaying responses:

$$
PAD(t) = \sum_{i=0}^n PAD_i \cdot e^{-\lambda (t-t_i)}
$$
- $PAD_i$ is the PAD vector for event $i$
- $t_i$ is the timestamp of event $i$
- $\lambda$ is the decay rate

**Why:** This allows emotions to “blend” and fade naturally, rather than being overwritten.

---



## 3. Smooth Transitions (Sigmoid Smoothing)

When updating PAD, use a sigmoid function to smoothly interpolate between the old and new PAD, rather than jumping instantly:

$$
PAD(t) = PAD(t_0) + (PAD_{rep}(t) - PAD(t_0)) \cdot s(t)
$$
- $s(t)$ is a sigmoid function of time (e.g., $s(t) = 1/(1+e^{-k(t-t_0)})$)

**Why:** This prevents sudden, unrealistic jumps in emotion.

---

## 4. Dimension- and Modality-Specific Decay

Use different decay rates for each PAD dimension and/or each modality:

$$
P_{new} = P_{old} \cdot e^{-\lambda_P \Delta t}
$$
(and similarly for $A$ and $D$)

**Why:** Some emotions or sources fade faster than others.

---

## 6. How Big is the Emotion? (Magnitude)

To see how "big" your emotion is overall:

$$
Magnitude = \sqrt{P^2 + A^2 + D^2}
$$

- This gives a single number for how strong your emotion is, no matter the direction (positive or negative).

---

# Model Critique and Suggestions (in plain English)

- **Additive Decay:** Model PAD as a sum of decaying responses from all recent events, not just a single state.
- **Weighted Fusion:** Use weights for each modality and each PAD dimension.
- **Smooth Transitions:** Make changes gradual using a sigmoid or similar function.
- **Dimension-Specific Decay:** Allow for different decay rates per dimension and per modality.
- **Group Modeling:** For social or group settings, use weighted sums of each participant's PAD.
- **General:** You could add some randomness to make emotions feel more natural, or use more complex formulas if you want more realism (for example, emotions that "bounce" up and down, not just fade).

---

# Table of Formulas (with plain English)

| Formula                                                                                          | What it does                |
| ------------------------------------------------------------------------------------------------ | --------------------------- |
| $PAD(t) = \sum_{i=0}^n PAD_i \cdot e^{-\lambda (t-t_i)}$                                        | Additive, decaying events   |
| $PAD_{rep}(t) = \sum_{i=0}^n v_i(t) \cdot w_i$                                                  | Multimodal fusion           |
| $PAD(t) = PAD(t_0) + (PAD_{rep}(t) - PAD(t_0)) \cdot s(t)$                                      | Smooth transition           |
| $P_{new} = P_{old} \cdot e^{-\lambda_P \Delta t}$                                              | Dimension-specific decay    |
| $PAD_{group}(t) = \sum_{j=0}^m PAD_j(t) \cdot d_j$                                             | Group affective state       |
| $Magnitude = \sqrt{P^2 + A^2 + D^2}$                                                            | How big the emotion is      |

---

