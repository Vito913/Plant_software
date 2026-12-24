# For later: let it write small programs to explore its sensors

Status: an idea of the owner, 24 December 2026. **Nothing of this is built or approved for building.**

**Goal.** It wonders about something ("does it get warmer when the lamp is on?"), writes a small experiment, runs it, and learns from what comes
of it. In that way it can extend itself, but only in how it senses and explores the world around it.

**What is there.** It can use devices listed under `things`, and learns from what follows (`trying.py`). The real plant has none listed by default.
It gets readings of soil, air, warmth, light and touch. It cannot write or run code.

## Ways to do it

| | How | Trade-off |
|---|---|---|
| 1. Experiments as a form | It fills in: question, what to measure, how long, what to use, what it expects. Our code runs it | Safest; only what the form can say |
| 2. Small programs, locked up | It writes Python that runs in a closed box and gets readings in, results out | Real code and more freedom; the box has to be built and tested well |
| 3. It changes its own source | Full freedom | Not advised: one mistake can end its life, leak a secret or remove a guardrail |

Proposal: 1 first, then 2 for calculations on readings. Never 3.

## Guardrails, whatever the way

- Programs get a copy of readings and nothing else: no internet, files, keys, talks, notes on people, or other programs.
- They cannot switch anything directly. They ask for it, and the existing code decides, with its limits (`minutes_between`, `uses_per_day`). Water needs its own, stricter limit.
- Fixed limits on time, memory and number of runs a day. What runs over is stopped.
- Nothing it writes becomes part of its own program. Its rules, privacy, limits and prompts are out of reach.
- A new kind of experiment waits for the owner's yes on the page. The same kind may run again after that.
- The page shows each program, what it did and what came of it, with one button that stops all of it.
- It says what it found as a guess with how sure it is, and tries again before it believes it.

## Steps

1. Experiments that only watch: "measure light and warmth for two hours and compare". Test in `--dry` for some simulated weeks.
2. Experiments that use a listed thing, within its limits.
3. Results become notes in its own mind (kind `belief`, linked to the experiment).
4. The closed box, tried on the computer first with programs that try to break out. Only then on the Pi.
5. It keeps programs that proved useful as senses of its own, such as "how fast my soil dries".

## To decide with the owner first

- Which devices may it really use at home?
- Does every new experiment need a yes, or only those that switch something?
- Can the Pi carry a closed box beside the plant?
