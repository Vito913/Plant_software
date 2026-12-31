# Mathematics of appraisal and mood

A feeling is pleasure $P$, arousal $A$ and dominance $D$, each from -1 to 1. $T$ is the temperament.
All weights are design choices, not measurements: `Settings` in `config.py`, else constants at the top
of `appraisal.py` and `mood.py`.

## 1. From the judge's scores to a feeling

Unexpected $u$, helps $h$ (-1 to 1), relief $r$, matters $m$. With $w = 0.4 + 0.6m$, harm
$b = w \max(0, -h)$ and good $g = w \max(0, h)$:

$$
P = 0.8g - 0.65b \qquad A = 0.7wu + (0.45r - 0.2)b + 0.15g \qquad D = (1.05r - 0.7)b + 0.3g
$$

Relief decides what harm feels like: without it dominance is negative (sad, or frightened when unexpected);
with it dominance and arousal rise (worry).

**Blame $\beta$** (0 to 1, or unknown) makes harm by a person into anger: it adds $0.5\,\beta b$ to $A$ and $0.6\,\beta b$ to $D$
(`AROUSAL_BLAME`, `DOMINANCE_BLAME`), and nothing to $P$, so it hurts no more for that. That blame and hostile intent belong to anger is
found again and again (Van Mechelen and Hennes 2009; no part alone is needed or enough, Kuppens 2003); the two sizes are design choices that
bring a full insult near the place of "angry" ($D = 0.25$). When $\beta = 0$, or the cause is no person, the factor of $b$ in $D$ is at most
$-0.2$ (`DOMINANCE_BLAMELESS`, a design choice): a storm or an accident can worry it, but makes it angry at nobody. When $\beta$ is unknown,
everything is as it was before there was blame.

Blame comes from the listener (`blame_of`): 1 for deliberate, 0.4 for careless, 0 for an accident (`BLAMED`, design choices in the order that research
gives), times how far the harm is an insult, $\rho(offence/harm)$ around $0.65 \pm 0.15$ (`ANSWERABLE`, a design choice). The rest is a threat, to which a
plant has no answer, so that stays fear. The rules judge multiplies it by $1 - H$ (8), because a body in need has no strength to stand up.
Somebody who needs help, or perhaps does, is never blamed. When words do no harm themselves but an old hurt still does, half of the blame that was kept
with that hurt counts (`OLD_BLAME`, a design choice): it does not make it angry anew, and does not frighten it either. A neutral judgement gives exactly zero. The strength is
$s_J = w \max(|h|, 0.5u)$. When `raw["pad"]` holds a classifier's feeling, that is used, with its size
(at most 1) as strength.

## 2. Body and reasoning

With gut feeling $G$ of strength $s_G$ and reasoned feeling $J$ of strength $s_J$:

$$
F = \frac{s_G G + s_J J}{s_G + s_J} \qquad s = \max(s_G, s_J) \qquad importance = \max(s_G, m)
$$

This is half and half when both are equally strong, or both have no strength. A plain mean would let a
comfortable body halve cruel words, and a neutral judgement halve real thirst; here the half that has
nothing to say has little or no weight. A missing half leaves the other whole. A body of which no need is
known is missing, not calm.

## 3. Memories

Each memory counts with the mean of its peak and its end, as people remember past moments mostly by those
two: a drought that ended with water recalls less fear. How it felt before says nothing about the moment
itself. With weight $w_j$ = score x strength, each limited to 0 to 1, x pull (9c), and $R$ the weighted mean:

$$
F \leftarrow F + q(R - F) \qquad q = 0.25 \min(1, \sum_j w_j) \qquad s \leftarrow \max(s, q|R|)
$$

One trouble has one memory in this sum, although an episode, a moment and a night may all tell of it, and a
trouble that still goes on has none: a need unmet ever since the memory was made is left out of the likeness.

A memory can stir a quiet moment, but never makes it important, so it cannot breed new memories. With
memory off this step is skipped and every other number is identical.

## 4. What the mood state holds

| Field | Holds | Rests at | A newborn has |
|---|---|---|---|
| `mood` $M$ | a feeling in its own right | $T$ | $T$ |
| `emotion` $E$ | what the moment adds to the mood, a difference | 0 | 0 |
| `concerns` $c_p$ | how much the trouble of each person $p$ weighs on it, 0 to 1, with the time at which they told it (9j) | 0 | - |
| `held` $H$ | what an unmet need holds the emotion at, for at most two rounds of `repeat_hours` | 0 | 0 |
| `end` of an open episode | that episode's own feeling | $T$ | - |

The one current feeling is $C = M + E$, limited to -1 to 1. As $E$ is a difference, `current` needs no
temperament. Time $t$ in hours passes as

$$
E(t) = E_0 \, 2^{-t/3} \qquad M(t) = T + (M_0 - T) \, 2^{-t/48}
$$

Powers multiply, so many steps equal one.

**A need that stays unmet.** Each time the body tells of one, $H = F' - M$ is kept, and until the need is met
$E(t) = H + (E_0 - H)\,2^{-t/3}$. Before this, thirst that stayed the same faded for three hours and came back with the next look, so
the pleasure of a plant in dry soil swung by up to 0.22 with the clock. A milder $F'$ lowers $H$ at once and the feeling follows within
hours; a body without an unmet need clears it. When one need is met or water comes while another need is still unmet, $H$ stays, but no
larger than what is still off hurts by itself: $|H_P|$ is at most the discomfort of what is left (`discomfort_of`). When the body tells nothing for 6 hours
(`HOLDS_ROUNDS` = 2 rounds of 3, a design choice: one look may be missed), $E$ fades to 0 again. As a steady feeling makes no new
movement, a long drought also weighs less on mood $M$ than its many waves did. An episode's `end` fades like an emotion.

## 5. Taking in a feeling

The goal $F'$ is $F$, moved towards $T$ if needed so that $|F' - T| \le 2s$: a weak event cannot
carry a big feeling. The grip is $k = \min(1, 2s)$. Per axis, seen from $T$:

| The goal is | New current feeling | Reason |
|---|---|---|
| on the same side and stronger | $F'$ | felt at once, so a repetition adds nothing |
| weaker, and the event is milder news of the same kind | $C$ | mild bad news must not cheer up |
| anything else | $C + k(F' - C)$ | a strong event takes over, a weak one soothes a little |

"Same kind" compares the event's own pleasure, without its memories, with the current one; below 0.05 an
event is neither good nor bad. In a bad mood, a need that is met and a watering are never bad news, although other
trouble still hurts: they count as "anything else", so the relief is felt.

**Quiet takes nothing away.** Quiet, nightfall and daybreak have no cause. While $E$ is unpleasant or pleasant ($|E_P| \ge 0.05$) and
their goal lies the other way, they leave the feeling alone. They used to take a quarter of a hurt and a sixth of a joy. Now both only
pass with time.

Mood moves towards $F'$ by at most $0.15 |C_{new} - C|$, a share of the *change*, not of the feeling.
Sixty equal events in an hour change the current feeling once, plus the little that faded in between, so
mood gets hardly more than from one. Then $E = C_{new} - M$, limited to 1.

## 6. Why the spiral dies out

Current feeling and mood only ever move towards a goal or towards $T$, so neither can pass the strongest
goal so far. (Measured from $T = 0$ below.)

- **Nothing happens, but memories feel like now** ($F = 0$, $R = C$): the goal is at most $0.25C$, so each
  round shrinks $C$ even when no time passes. Mood needs time: it halves in two days.
- **The worst memory returns forever:** the goal is at most $0.25R$, so a quarter of it is the ceiling.
- **A lasting event $F$ with memories of itself:** $0.75F + 0.25C$ is stronger than $C$ only while $C$ is
  weaker than $F$. The event is the ceiling.

After strong opposite feelings, mood can show again once the emotion has faded. That is the slower speed,
not a spiral.

## 7. Reflection and episodes

- Reflection changes only $E$, per moment by at most 0.05 in pleasure and 0.15 in arousal and dominance.
  Words may weaken any feeling, but strengthen an axis only up to 0.5. Without that ceiling, a talkative
  hour would add 0.15 per reply.
- An episode opens at importance 0.6. The same need, or without a need the same kind of event, extends it.
  The peak is the current feeling furthest from $T$, with the facts of that moment.
- What hurts names the episode. When an event is about something else (a touch, a word, another need met) while the
  body feels strength 0.6 or more and its worst need has comfort 0.5 or less, that need is the cause. For small
  talk (7b: words that did less harm than 0.3 and less good than 0.4) the second condition is enough. A need met in an unpleasant moment,
  nightfall, daybreak, quiet and small talk are never a cause.
- An episode of a need closes when that need is known, reliable and at least 0.9 met. Others close when
  their own feeling, or the whole current feeling, is less than 0.1 from $T$.

## 7b. Words for a feeling, and its reasons

- A feeling smaller than 0.45 gets no emotion name, only its sides: pleasure from 0.1, arousal and dominance from 0.2.
  A name is "slightly" so below 0.6 and "strongly" from 0.85 (`CLEAR`, `STRONG`: design choices), measured on the feeling itself. It
  was a share of the size of the name, with which "slightly happy" could not occur and a feeling of 0.47 was "strongly happy".
  Names go by direction, and near the middle a change of 0.1 turns "dignified" into "excited".
- `reasons.py` names what moved the feeling: a person's words from 0.15, the event, each need below comfort 0.9, a body
  at ease, the earlier moment whose change, halved every 3 hours, still counts most (from 0.08), memories from 0.04, and
  mood from 0.08. What fits the present pleasure comes first. If nothing does, the last sentence says that it is unclear.
  A stirred feeling without a reason is put down to a watering, touch or sudden change of the last 45 minutes, if there was one.
- Words count as the rules judge's own share for words; from another judge only when it answers that a person is the cause.
- A talk is over after 60 minutes of silence. It becomes one memory if a sentence told something, or words did harm from
  0.3 or good from 0.4. Its importance is that harm or good, at least 0.3, never that of a drought going on meanwhile.
  Any line ends that silence, also what people say to each other. So where they chat on, what somebody told the plant becomes
  a memory only after an hour without a word, or with the memory of the night. This is accepted.

## 8. The gut feeling and the rules judge

With comfort $c_n$ and weight $g_n$ of each known need, discomfort is $d = 1 - \prod_n (1 - g_n (1 - c_n))$. Every weight is
below 1 (water 0.85, warmth 0.8, the others 0.4 to 0.6), so one need alone never fills the scale: a second trouble makes
it worse, and its end is felt. The gut's pleasure is

$$
P = p \max(0, 1 - 4d) - d + 0.8 \max(\Delta_{30\,min}, \Delta_{look}, 0.5 \Delta_{3h})
$$

with $\Delta$ the drop of $d$ since then, and $p = 0.2$ while there is something fresh, less when it is bored (9g). Light and rest are compared only with times since they were asked for today or
tonight, so daybreak and dusk are no relief. The speed of a change raises arousal by up to 0.6. It is multiplied by
$\max(0, 1 - k/2)$, where $k$ of the last 3 days had at least half as large a change within an hour of this time. At 0 it is
no event either. A touch counts the same way, but stays an event. This is what is normal for the plant: it follows days,
not months, and works also when `character` is off.

The rules judge takes the harm $H$ of the worst need, of which 0.7 is left while it gets better, and ease $e = 0.5$ when
any need gets better. Then $h = e(1 - H) - H$ plus what a person's words add: good news counts less, the worse the rest
is. Without needs, as without body feeling, harm is how far each value lies outside the usual range in its fact.

## 9. Character

`character.py`. Emotion lasts hours, mood days, character months. All numbers are starting values.

**9a. A part and its step.** Each part is $v = v_{born} + \sum_i x_i$, one shift $x_i$ for each kind of day, so the sum is the
whole explanation of $v$. A night teaches a part at most one goal $g$ (seen from birth), with weight $\omega$ from 0 to 1 and a
kind of day $j$:

$$
x_i \leftarrow (1 - q\omega) x_i \qquad x_j \leftarrow x_j + q \omega g
$$

which is $v \leftarrow v + q\omega(v_{born} + g - v)$. When nothing is taught, $x_i \leftarrow 2^{-1/180} x_i$. A missed night is such a
night. As $|g|$ never passes the limit, neither does $v$.

| Part | Born | Goal: birth plus or minus | $q$ | Taught by | $\omega$ |
|---|---|---|---|---|---|
| resting mood, each axis | temperament | the day's distance, at most 0.15 | 0.010 | a day in which something was known | share of the day that was lived |
| trust, each need | 0.5 | +0.5 | 0.015 | the need was met again | $l\,(0.75 + 0.25 \cdot 2^{-h/24})$ |
| | | -0.5 | 0.015 | the day ended with the need unmet | $l \min(1, n/21)$ |
| sensitivity, each need | 1 | +0.3 | 0.015 | hardship $k \ge 0.25$ | $k$ |
| | | -0.3 | 0.015 | the need was a little or shortly unmet, touched or changed suddenly, $k < 0.25$ | $1 - 4k$ |

$l = \min(1, 2(1 - c))$ for the lowest comfort $c$ of the day, $h$ the hours it was unmet, $n$ the days in a row that ended
unmet, $k = l \min(1, h/12)$.

- **Why the resting mood is slower.** With 0.015, one terrible day moved it by 2% of the distance between its limits. Every
  part stays within 1.5% now, days after included.
- **Why neglect counts slowly at first.** From birth, hardship of up to 5 days that ends with help leaves more trust than
  before. After more days the help no longer makes up for them.

**9b. The distance of a day.** The mean over 24 equal parts of the time since last night of $C(t) - T$, with $T$ the present
resting mood. $C$ would have been $C_0(t)$ if nothing had happened since last night; when the day has only one
moment, $C_0$ starts from the mood before it. Where the means of $C - T$ and $C - C_0$ have different signs, or the second
is 0, the second counts: the mood after a terrible day is no second terrible day.

**No loop.** A goal depends on $T$ only through $C - T$. Feelings go to goals that events set, or fade to $T$, so $C$ moves less
than $T$ does: a lower $T$ gives the same or a higher goal. Only recall can work against that a little, by the memories that a
low feeling prefers, and those are limited (3). Trust and sensitivity learn from needs, not from
feelings. A test starts the same week from resting pleasure -0.15, 0 and 0.15, with steps 30 times too large, and all end alike.

**9c. What it changes.**

- The resting mood takes the place of $T$ everywhere above: emotion and mood fade to it.
- Trust $\tau$ of the worst unmet need moves the judge's relief: $r \leftarrow r + 0.2\,(\tau - 0.5)/0.5$. The judgement is saved as given,
  what was counted on beside it (`expected_relief`). It has no part in an exact feeling of the wording judge.
- Sensitivity $\sigma_n$ changes the weight in the gut feeling: $1 - (1 - g_n)^{\sigma_n}$ takes the place of $g_n$, always below 1.
- A painful memory, of which peak and end have a mean pleasure of -0.1 or less, loses 5% of its pull when it surfaces while all
  known needs are met, at most once a day and never below 0.4.

Facts, comfort, events and the story and feelings of a memory never change with character.

**9d. In words.** A part is told from 10% of its limit on: "a little", from 35% "clearly", from 70% "much", with the one or two
kinds of day that did most. The prompt has it only when a person asks how the plant has changed or what it is like. A resting
mood that moved 0.08 or more in pleasure is also given as a reason for a feeling.

## 9b. Opinions

Home: `opinions.py`. Per person, plant, thing and kind of event it adds up good experience `r` and bad experience `s`.

- Certainty, after Wang and Singh, as used by [Kokciyan and Yolum, IJCAI 2022](https://www.ijcai.org/proceedings/2022/0099.pdf):
  `c(r,s) = 1/2 * integral over x of |x^r (1-x)^s / B(r+1, s+1) - 1|`. It falls when good and bad contradict each other.
- With openness `a` (0.6 at birth), `share = (r + 2a)/(r + s + 2)`, belief `b = share * c`, disbelief `d = (1-share) * c`,
  uncertainty `u = 1 - c`. They add up to 1. Trust that it acts on: `b + a * u`.
- **Two things differ from the paper.** It uses `|0.6 - d|` instead of `a` in the last formula: there one kept promise gives
  0.57, less than the 0.60 of a stranger. And it counts the share from a half instead of from `a`, with which half a good
  experience gives a stranger no more trust, and a smaller one less. Both choices are those of Josang's subjective logic.
  Openness is a part of character: days with kind or unkind words move it by 0.25 at most.
- **Three kinds of trust.** `company` rests on words, `care` on help and on promises kept or broken, `honesty` on promises alone.
  A promise pleases by `honesty / a` (at most 1.2), other kind words by `1 + company - a`. "Kind, but not to keep a promise" is
  said when one kind is 0.63 or more and another 0.47 or less.
- **A day has a limit:** 1 for kind words, 4 for bad ones (which count 2.5 times), 1 for a kept promise, and 1 for how
  somebody seems to see the plant. Small kindnesses count towards it too. Evidence halves in 60 days.

**Promises.** Kept: 1 good for care and 1 for honesty, divided by the number of people who promised that water, because nobody
knows who gave it. Broken: 1.5 bad for honesty, 0.75 for care, and a hurt of 0.4. One watering keeps one promise of a person and
settles what they promised for the next 36 hours. The same promise within 12 hours changes nothing. It can be put off once, to at
most 24 hours after its first deadline; every try costs 0.3 honesty. Water that the plant gave itself in the last 3 hours is nobody's.
In the home mode people can give water under their name: 0.5 good for care, and it keeps only their own promise. All other water there comes
from a caretaker whom it does not know; it is credited to nobody, and settles open promises without credit or blame.

| Probe with kind words every day | Company | Honesty | In words |
|---|---|---|---|
| breaks a promise each week, 2 weeks | 0.83 | 0.45 | kind, not to keep a promise |
| the same, 6 weeks | 0.90 | 0.30 | the same, with a grudge |
| keeps it each week, 6 weeks | 0.90 | 0.76 | trusts them |

**Gossip.** Each teller has one standing testimony of size `g` about somebody. It counts `0.5 * t * |g|`, with `t` the trust in the
teller *as a teller*. That is evidence of its own: whenever the plant itself lives through something with that somebody, all who had
spoken gain or lose by it, together at most 1 for each testimony. Tellers with less than 2 good or bad experiences count together as
at most 0.5, all gossip as at most 1.5, and all of it is divided by 1 + own experience. It never hurts. This follows the referrals
in [Yolum and Singh 2005](https://www.csc2.ncsu.edu/faculty/mpsingh/papers/mas/tsmc-05-yolum-singh.pdf).

**Hurts.** An offence of about 0.25 or more also leaves a hurt of that size. It halves in `21 * size^2` days, so one of 0.3 shows for about a day and one of 0.7 for weeks. Below 0.5 it is
small: friendly (0.2) or funny (0.5) words take up to 0.4 of what is left, and the plant is told that it is no reason to be short. From 0.5 on
jokes take nothing: that needs an apology, a kept promise or time. Words that sting less
than about 0.5 and tease more than about 0.3 leave little or no hurt (`taken_lightly`). An apology takes `0.5 * sincerity` of
what is left, for each hurt once in 12 hours: until then a larger one adds only the difference, as if it had come instead of the
smaller one. All together take at most 0.7 of a hurt, and an apology inside an insult takes nothing. A kindness takes 0.08 of what it added that
day, a kept promise 0.3. With 0.2 or more left it is offended, after 12 hours it holds a grudge; below that the hurt is not told to the model any more, nor is one called a
grudge that began grave (0.5) and has less than 0.25 left. Such words as "grudge" are
conclusions from what happened, never stored, as the abstractions in
[Erdogan, Dignum, Verbrugge and Yolum, JAIR 2025](https://webspace.science.uu.nl/~yolum001/papers/toma-2025.pdf).

**What was meant.** Intent goes with unforgiveness more than anything else about the deed ($r = -0.49$ with forgiveness, $-0.31$ for real events:
Fehr, Gelfand and Nag 2010). An accident leaves half of the offence, the harm and the disregard (`ACCIDENT_STINGS`, a design choice), and as the
half-life goes with the square of the size, a quarter of the time. The same holds for what somebody says who may need help. Deliberate and careless
words sting as they did before, and so do words of which the listener cannot tell. After apologies took the share $q$ of a hurt, the rest halves in
$21\,size^2(1 - 0.5q)$ days: people forgive sooner after amends, but not by much (0.11, against 0.22 for closeness), so the 0.5 (`APOLOGY_HEALS`) is a design
choice on the modest side.

In a moment, kind words count for less from somebody it is hurt by; harsh words hurt up to 1.3 times as much from somebody it
believes in. What still hurts adds `-0.5 * hurt`. When the person needs help, that is left out the first time; after `n` other times
within 14 days, `n/(n+1)` of it stays. The weights are choices of this project, not measured values.

**A thick skin** (`shrugged_off`, `met_by`, `EASYGOING` in `config.py`). The living plant is born easygoing; the lab keeps the values given
in this text, so that its results stay comparable. All of these are design choices, made because it took what people said too much to heart:

| | Lab | Living plant |
|---|---|---|
| Share of offence, harm and disregard in words that is felt at all (`sting_felt`) | 1 | 0.4 |
| What harsh words did to the emotion halves in (`sting_half_life_hours`) | 3 hours | 1 hour |
| Displeasure of a talk halves in | 90 minutes | 30 minutes |
| Share of it that is left when somebody else speaks (`sting_carried`) | 1 | 0.15 |
| A hurt halves in | $21\,size^2$ days | $4\,size^2$ days |
| What still hurts adds to their words | $-0.5\,hurt$ | $-0.2\,hurt$ |
| How much less it feels like talking by it (`talk_hurt_weight`) | 3 | 1.5 |
| Friendly words, an apology, a kindness ease a hurt by | 0.4, 0.5, 0.08 | 0.6, 0.7, 0.2 |

So the listener's 0.4 leaves next to nothing, and 0.9 a hurt of 0.36 that is over within two days. Kindness, somebody's trouble, own faults and what
the body needs count in full. To tell a sting from a thirst, the mood keeps which part of the emotion harsh words did (`stung`) and who said them.
That part fades by itself, and goes when somebody else speaks, but never below what an unmet need holds. When the body makes the feeling worse
than words had, it counts as the body's.

**No sharp lines.** The listener scores in steps of a tenth, so none of these limits may decide by itself between days of soreness and
none. Around each the effect grows evenly, $\rho(x) = (x - x_0 + w)/2w$ limited to 0 to 1: $x_0 = 0.225$ and $w = 0.075$ for what
stings at all (`STINGS`, `AROUND_STINGS`), so an offence of 0.1 leaves nothing, 0.2 a hurt of 0.07 that halves in about two hours, and 0.3 one
of 0.3 that halves in about two days; $x_0 = 0.5$, $w = 0.2$ for what is grave (`AROUND_GRAVE`), and
$x_0 = 0.3$, $w = 0.2$ for what is play (`AROUND_PLAYFUL`). Play takes the share $\rho_{play}(1 - \rho_{grave})$ of offence, harm and
disregard away; a hurt has size $\rho_{offence} \cdot offence$; and friendly words ease the share
$0.4\,(1 - \rho_{small}(size))$ with $x_0 = 0.4$ and $w = 0.1$ (`AROUND_SMALL`), so nothing from size 0.5 on. A step of 0.01 changes soreness
by less than 0.07. The widths are design choices.

**Regrets** (`knowing.py`). Own words that hurt or were wrong, from 0.25, leave a regret of that size divided by 1 + the regrets of
the last 7 days with this person; at most one in 12 hours, and none just after an insult of theirs. It adds `-0.5 * size` to the
words of that moment, halves in `14 * size` days, keeps 0.6 once it has said sorry and 0.2 once it is forgiven.

**Memories with somebody.** While they speak, a memory in which they were there gets a bonus of at most a tenth of its score:
half of that at rest, `(1 + hurt)/2` of it for painful and `(1 - hurt)/2` for other ones while a hurt is sore. Like the mood
bonus it decides which memories surface, never how many.

**Who hears what.** A line, answer or unasked word that can tell something of a person's own life is shown only when that person
speaks, and in the plant's own time. A message can when the listener found a fact in it, or when it or its photo shares a word with
a known fact that says what that is about; an answer also when facts were in its prompt. Whoever gives no name is told apart from
nobody, so they get none of it, but what was said in a talk before its speaker gave a name counts as theirs. "Tell nobody" also
covers the 10 minutes before. Insults and other ordinary lines stay visible to others.

**Telling somebody's fact.** One rule (`gives_away`) holds for unasked words to people and plants, at events, and for whose a line
is. Words tell a fact when they name the person, are for that person, or speak of "somebody" or "a person", and share one word with
it that says what it is about; without that, two such words. Names of those it knows are no such words. Words such as "tired",
"night" or "house" count only in a part of a sentence that is about a person, so the plant can always speak of itself and the room.

**Telling a hurt.** The plant tells a hurt once. Unasked words repeat it when they hold half of the words that say what it was about.
A bare "it hurts" counts only when it names that person or is for them, and never at an event about an unmet need.

**A shared memory.** When several people told of their own life in one talk, its memory comes up for each of them with their own
records and the open ones, and without its story if a part was left out. In its own time the plant gets it as of one of them.
What is kept does not change.

**Forgetting** (`forgetting.py`). A message with its photo and answer goes as a whole when it is of that person and from a time at
which the fact or an earlier version was told, or shares such a word. Words are alike when one is the other with s or es, from 4 equal letters when one is the
beginning of the other, or from 5 that make up 0.6 of the longer one. Other people's own records stay as they are. What the plant
said or tried to say to somebody else goes when it names whoever asks and tells the fact.

## 9e. Wants

Home: `wants.py`. A want is worked out from what happened, so it cannot be talked up or down. It is told from 0.35, the two strongest
at a time. From 0.7 it can wake the plant before the time that it chose: once in 24 hours, by day, 3 hours after its last turn or
more, and only if it may then speak. One thing to mend wakes it once; if it does nothing about it then, it has let it go.

| Want | Size | Eased by |
|---|---|---|
| company | `0.9 * (1 - 2^(-h/48))`, `h` lived hours (9h) since a talk; at most 0.5 while two messages are unanswered | a talk; one with a plant takes half of `h` |
| curiosity | `0.6 * 2^(-n)` for a thing, `n` uses of which it saw what followed; 0.65 for how something went; 0.45 for a guess about its room | seeing that; asking |
| mending | `0.4 + 0.5 * regret`, `0.3 * regret` once it said sorry; for a hurt `hurt * (0.5 + care)`, half once told | sorry, forgiveness, time |
| change | `0.6 b`, with the dullness `b` of 9g | anything new |
| telling | `0.4 + 0.1` for each further thing `+ 0.2 * (1 - 2^(-days))` | having told it; gone after 5 days |

Care is `r/(r+3)`, and from 0.2 there is something to mend. What followed a use is compared after 30 minutes, for water after 90, or
at the next use if that is at least 10 minutes later: light by 50 lux and half as much again, soil by 2, warmth by 1, air by 5.

## 9f. How much it feels like talking

Home: `talking.py`; settings in `config.py`. On for the living plant, off in the lab (`Switches.talking`).

**Tired.** What is kept is a load `L` with its time, and nothing else. An answer to a person or something said unasked adds 1, a line with
another plant 0.3, up to 45. Words that get no answer add nothing. `L` halves in 3 hours, so it is the same however often it is worked
out. Rested `R = 1/(1 + (L/25)^3)`: a dozen exchanges hardly show, 25 in a row leave half, and a night of 9 hours gives back 7/8 of `L`.

**Three chances.** To write first (0.35), to ask something back (0.25), to carry on (0.9). Each is
`R * logistic(logit(base) + push)`, with `push = 1.5 * pleasure + 2 * (trust - a) - 3 * hurt + 1 * company`: trust and hurt of whoever
it is about, `a` from 9b, company from 9e. For asking, 1.5 is added while it is time to ask how something went. Nothing in it
goes up because somebody leaves or does not answer.

**Dice.** One number per occasion, from a hash of the life's seed and the occasion, so a restart or another look gives the same. A
message is an occasion. For writing first it is a stretch of 4 hours, until a person speaks or it has written. That decision
comes on top of the older limits, also for what it says at events. Three things pass it: a need of the event that is met less than
0.4, somebody who was in trouble in the last 12 hours, and what is still to be answered. The second passes once: after it wrote to them
it waits until they speak again (`checked_on`), and until anybody does before it writes to nobody in particular.

**An answer.** It asks only when both dice, for carrying on and for asking, say yes. Otherwise code takes a question off the end
if anything else is left. When it does not carry on, the answer has at most 18 words. With `R` below 0.8 it has at most `30 R`.
Whole sentences are kept; a first one that is too long ends at a comma. A joke, riddle or story that somebody asks for gets at most
45 words where one of these limits would hold, and may end with a question. In quiet the ordinary limit stays.

**Quiet.** With carry on below 0.3 and `R` below 0.5 it says once that it wants quiet; code adds that when the model did not. The quiet
lasts until `R` is 0.75 again, at least an hour, and what is said meanwhile does not change that. Always answered: need of help, an
apology, a wish to forget, words of its own that hurt, a goodbye, a question about how it is, the first words of somebody after 12
hours, and everything when no model could tell what the words mean. A need of help and the like have no limit on length or questions.
Without a model, plain English and Dutch words of self-harm, danger and the death of somebody close count as a need of help.
When the model then gives no words, they get one fixed line (`HELP`): that it heard them, and to call somebody who can help if they are in danger.
Where it can give a sign, as on Discord, at most 5 words that ask, tell and want nothing get only that with chance 0.25 (`nod_chance`), which does not
tire it, and only right after an answer of its own: never as the first thing in a talk, and never twice in a row. An emoji on its own words counts as 0.1 of a good or bad experience with words, within the most of a day.
**Perhaps upset.** Clear trouble (`needs_help`) is as above. When it cannot be told from a joke (`may_need_help`), nothing is kept of it and
nothing is written unasked. The answer may ask once whether they are all right, whatever the dice say, also in quiet. When one of its last
4 lines to them asked that, it asks nothing. They never get the notice that it wants quiet in place of an answer, also not after it asked.

**Words that are not for it.** Where several people talk and the caller cannot tell for whom words are, the listener does. A need of help
and its own name always count as for it. Of other words to somebody else only the line is kept, how kind it was, and that it is a secret or a goodbye:
no feeling, opinion, fact or memory comes of it, `L` stays, and it costs only the listening. Words that answer or tag another person (`to`) are
never for it otherwise, whatever the listener says. A message without `to` that begins with "what do you think", "how do you feel about",
"do you like" or "do you know" (or the same in Dutch) is for it, unless in the last 5 minutes somebody else said something to the asker or to
nobody in particular, the asker spoke to somebody else, or the message begins or ends with a name.
Somebody who said something to the plant in the last 10 minutes and asks this about another person ("how do you feel about Ben?") always means the plant.

**Whose turn it is.** When an answer in the channel ends with a question or gives the turn ("you go first", "your turn"), the plant waits for that
person for 12 hours, for at most 5 people at once. Their next words are for it, unless they are to another person or to everybody, or anybody
wrote there in between. After others wrote, when the words begin or end with the name of another person it knows, and while a game goes on (that has
its own rules for a move), the listener decides. Either way it gets back the two lines that are to be answered, because the talk
itself is over after an hour of silence. A goodbye, or an answer of the plant to their next words, ends the wait; a sign in place of an answer does not.

**Joining in.** The listener says whether it would be welcome (`joining`). The chance is `b * carry on`, for a calm plant and a stranger:

| `joining` | `b` | Chance | After an ignored remark |
|---|---|---|---|
| stay out | 0 | 0 | 0 |
| could | 0.12 (`join_in_chance`) | 0.11 | 0.05 |
| good moment | 0.75 (`join_in_good_chance`) | 0.68 | 0.34 |

It is also 0 in quiet, when somebody leaves, is perhaps upset or tells of their own life, and for 10 minutes after it joined in
(`join_rests_minutes`). What is kept is when it last joined in (`joined`), until somebody speaks to it. So an answer ends the rest, and as long
as that time is kept after the rest, people went on without its remark and the chance is half. A remark has at most 14 words and no question,
and adds 1 to `L`. The model may choose silence instead, which adds nothing and gets no second try.

**Asked of everybody.** Such a question (`asks_everybody`) is left to people first, unless it is about plants. `join_later` looks at it once more
when it is asked to: nobody but the one who asked may have spoken to them or to nobody in particular since, also not while the model writes. The chance is then that of a good
moment, unless the listener said to stay out, with one throw of the dice for each question. It listens to nothing again and keeps no second copy.

**What is kept of them.** The text of a line that tells of a private matter of anybody (`is_private`) or is a secret is not kept: a neutral one stands in its place, in
the talk and in the moment. The same goes for a line that touches on the known life of whom it was said to, for every such line when the
listening model failed, and for what somebody said to others in the 10 minutes before they call it a secret. Such words are no talk with the
plant, so the limits of a day and of the night hold while people talk with each other. When the listening model failed and the word rules only
guess that a line is for the plant, its text is kept but shown only when its speaker speaks.

**News in the open.** What somebody tells the plant of their own life where everybody can read it is in view of everybody there while that
talk lasts (`in_view_of`), so that "so sorry, Sam" is understood. An answer given with it in view, and words that share a word with it, count
as personal. After the talk, and in a talk between two, only whoever told it hears of it again. A secret is never in view of others.

**Answering later.** A question or news that got no answer waits at most 24 hours. It wakes for that when the quiet, the night and the hour after a goodbye are
over, may come back to it once, and then lets it go.

| Fast exchange | Rested | Asks back | Carries on | Most words |
|---|---|---|---|---|
| 1 | 1.00 | 0.23 (friend 0.40, hurt 0.03) | 0.90 (0.95, 0.58) | free |
| 10 | 0.96 | 0.21 (0.37, 0.03) | 0.86 (0.91, 0.55) | free |
| 15 | 0.86 | 0.17 (0.29, 0.02) | 0.77 (0.81, 0.49) | free |
| 20 | 0.71 | 0.11 (0.20, 0.01) | 0.64 (0.67, 0.41) | 21 |
| 25 | 0.55 | 0.07 (0.12, 0.01) | 0.49 (0.52, 0.32) | 16 |
| 30 | 0.41 | 0.04 (0.07, quiet) | 0.37 (0.39, quiet) | 12 |
| asks for quiet at | | | 34 (35, 27) | quiet for 2.8 hours (2.9, 1.8) |

Half a minute apart. "Asks back" has both dice in it. Friend: 5 good experiences, pleasure 0.3. Hurt: 1 good, 2 bad, a hurt of 0.5, pleasure -0.2.

## 9g. Boredom

Home: `boredom.py`. The living service has it on, the lab off (`gets_bored`), so its results do not depend on it. What happens leaves freshness $f$ from 0 to 1. A newborn has 1. It halves in 30 lived hours, and an event adds
0.5 for a talk line and 0.15 for a touch, water, a sudden change, or a need that is unmet or met again. Night, morning and quiet add
nothing, nor does a change that comes every day at this hour, because that is no event (8). Dullness is $b = 1 - f$.

- **At ease, but bored.** The gut feeling of a body that is well goes from $(0.2, -0.1, 0.1)$ at $b = 0$ to $(-0.15, -0.25, 0)$ at $b = 1$, in a
  straight line: comfort that never changes is felt less and less. Its strength stays 0.1, so it moves a feeling little. When a need is
  unmet, ease and boredom both give way.
- **Want.** For something new, $0.6b$: told from $b = 0.58$, and never enough to wake it (9e). From $b = 0.6$ dullness is also given as a reason, and
  the words say that nobody has to bring anything.
- **It ends** with the first new thing: two lines of a talk take $b$ from 0.9 to about 0.

In two simulated quiet weeks with every need met, $b$ was 0.7 on average, and the mean pleasure of the second week -0.07.
All numbers are choices, not measurements.

## 9h. Gaps

Home: `gaps.py`. A time in which the program or the computer was off, from one hour on, is a gap: it was not lived, and what happened in
it is not known. Lived hours leave gaps out. They count for quiet, company, boredom, how long a need is unmet and how long a trouble
lasted. A promise that ran out in a gap is let go, neither kept nor broken. Emotion, mood, hurts and memories fade over a gap as
always. A silent board is no gap: the plant is then awake and measures nothing.

## 9i. The room

Home: `room_day.py` for one day, `room.py` for the guesses. No model and no photo takes part. A day runs from 04:00 to 04:00 local time,
so an evening and its night are one. It is read once, two hours at a time, and leaves one `RoomDay`; 35 are kept, about 10 kB.

**A day.** All values are medians of a minute, so a single wrong reading counts for nothing.

| Found | How |
|---|---|
| step of light | the medians of 3 minutes before and after differ by 5 lux and 12% or more, and 70% of that comes between two readings |
| lamp | light that comes in a step and goes in steps, at least 10 minutes later. It has less than 0.48 blue for each red (raw counts; a lamp about 0.3, a low sun 0.55, grey sky 1), or it began in the dark, stayed within a factor 1.6 and ended |
| middle of the daylight | halfway between dawn and dusk, at 2 lux or 0.2% of a bright hour. Light that grows more than 12 times in 10 minutes is a curtain, no dawn. The middle is the median of 7 known days |
| side $a$ | $(M - A)/(M + A)$, the light at equal times before and after that middle; a time that is missing on one side is left out on both |
| heating | 1.5 degrees or more within 2 hours, begun while it was darker than 10 lux |
| airing | 1.2 degrees less within 30 minutes and 4% less vapour, with half of the warmth back within 3 hours. Vapour is humidity times the most that air of that warmth can hold |
| watering | soil 4 or more wetter within 3 hours, and it stays so for an hour |

Left out: zeros from 9 to 16 hours or beside daylight that comes or goes at once (a silent sensor), light equal for 2 hours by day or 8 at any time, the brightest value
that the sensor has, air equal for a whole day, light while the plant's own lamp or blind is not in its usual state (at most 14 days), and
air and soil until 3 hours after it used anything else.

**From days to a guess.** Only a day that *could* tell has a vote: clear enough for the sun, dark enough for the lamp, with readings. A vote
weighs $w = 2^{-age/14}$. With $K$ the weight of the days for a guess and $N$ of all days with a vote, sureness is

$$ s = \frac{K}{N + 3} \qquad \text{for what happens now and then (airing, watering)}\; s = \frac{K}{K + 1.5},\; w = 2^{-age/21} $$

The 3 stands for days that nobody saw: four good days give 0.55, fourteen 0.78. It is held from 0.5, dropped below 0.35, and never above 0.93
by the senses alone. Without readings $K$ and $N$ fade alike, so a silence of 5 days takes about 0.05.

- **Sun.** A day votes from $|a| \ge 0.15$; 5 days have to agree. The mean of $a$ over all days has to be 0.12, and 4 times its standard error.
  Clouds move $a$ both ways, so they pass neither. In a cloudy spell a guess that is held stays at 0.49 while 0.4 of that is left.
- **Lamp.** 4 days; the hour is told when 70% of them lie within an hour of the median. A day on which the light at that hour is over 6 times
  the lamp has no vote.
- **Heating, cooler nights** 5 days, **airing, watering** 3, **touches** 8. "Quiet" needs a touch felt before, because a broken sensor is silent too.
- **How light.** From 7 days, by the better ones: bright from 3000 lux, dim to 250, and dim only when days last over 10 hours.
- **Contradiction.** When the last 4 votes are all against a guess it goes at once, and that topic starts anew with those days.
  One that fades below 0.35 starts anew after the last day that supported it.

**What people say.** Their word weighs $e\,(1 - u/2)\min(1, h/o)$: trust $e$ with uncertainty $u$, honesty $h$ against the openness $o$ to strangers.
From 0.45 it settles a guess for 180 days: right makes it 0.98, wrong takes it away. Below that, right adds that share of what is missing and
wrong takes that share off, for 60 days. A stranger has 0.3 or less. What they tell instead is kept beside the guesses as their word.

It asks about one guess, at most every 4 days, and about the same one after 30. As a want this is 0.45, so it never wakes the plant.

## 9j. What a talk stirs up, and impulses

Home: `impulses.py`, and the talk layer in `mood.py`. The living plant has it on (`Switches.impulses`), the lab off. The way each push
points follows from the research below; every size is a choice.

**Liking** $l$ of a person, 0 to 1: $0.5 + (trust - openness) + 0.5\,care - soreness$; a stranger gets 0.5.

**How good words are**, from what the listener reads (kindness $e$, fun $f$, interest $i$, tease $t$, own fault $o$):

$$
g = 0.5e + 0.45f + 0.3i + t(0.35l - 0.45(1 - l)) - 0.35o
$$

So a tease is play from a friend and stings from somebody it does not like: people take teasing better from those they feel close to
(Gorman and Jordan 2015). For its own teasing the other side counts: who is teased takes it worse than who teases means it (Kruger 2006).

**Nothing twice.** The judge (8) already gives kind and harsh words a feeling that lasts for hours. So when a judge has answered, the
share of $e$ and the offence that it took in is left out of $g$, $\Delta A$ and $\Delta D$, and of own fault too when it became a regret
(`FELT_BY_JUDGE`). That share is the grip of its feeling, $\min(1, s/0.5)$ with $s$ its strength (5). For an insult it is all of it, because counting
both made one insult 1.5 times as bad. For a small unkindness it is little, which would otherwise hardly be felt at all. The rest of the
talk layer is what no judge looks at: fun, interest, teasing, surprise, and the other's mood.

**Surprise.** What is usual for a person is $u \leftarrow u + 0.2(g - u)$. Felt is $g - 0.6u$, so a compliment from somebody who always teases
does more than one from somebody who always gives them. The form is that of Rutledge 2014, a published formula in which happiness is a fading
sum of outcomes and of how far they beat expectation; the 0.6 is a choice. That it stops at 0 when $g \ge 0$, because less fun than usual is no
harm, is a design choice as well and not in that formula, where a disappointment does lower happiness. Harsh words always keep 40% of $g$. A negative $u$ counts
times $\min(1, g/0.3)$ for words that are not harsh, so that empty words of somebody harsh do not heal what they did.

**Push.** $\Delta P = 0.4\,felt + 0.24\,l\,m$ with $m$ the other's own mood, a small contagion (that moods pass over in text: Hancock 2008; the 0.24 is a design choice). $\Delta A$ is the sum of
0.2 surprise, 0.12 fun, 0.08 interest, 0.1 tease and 0.25 offence, less 0.06 for words with nothing in them and up to 0.15 for sad ones.
$\Delta D = 0.12\,regard - 0.25\max(o, offence)$.

**Talk layer** $K$, beside emotion and mood: $C = M + E + K$. A push counts times $1 - |K|/0.6$ when it goes the same way, so $K$ stays within 0.6.
Pleasure halves in 40 minutes, displeasure in 90 (sadness lasted longest of 27 emotions, Verduyn 2015, used only as an order; hurt was not among them, so that it lasts as long is a design choice), arousal in 12. The body
does not touch $K$, nor does $K$ count for the peak and end of an episode, or a joke would count as part of a drought. If the body did, feeling well would wipe out a joke or a sting between two messages. Of each move 2% settles into mood.

**Caring** (`worry_about`, `cared`). Somebody's own bad news is an event that matters to it, apart from the contagion above: feeling bad oneself
moves people to relieve themselves, concern moves them to help the other (Batson, Fultz and Schoenrade 1987). From the trouble $b$ that the
listener reads (at least 0.9 when they need help, none when it cannot be told whether they are upset):

$$
c_p \leftarrow \max\big(c_p,\; b^2 (1 - \max(offence, o)) (0.8 + 0.2\,l)\big) \qquad c_p(t) = c_0\, 2^{-t/6}
$$

Each person $p$ has their own, so the trouble of one neither hides nor ends that of another. The largest of all, $c$, times the feeling "sad"
is added to $C$. The heaviest 3 tellings of a person are kept, and 8 people. What somebody told before they gave their name in the same
talk moves to that name. Every number here is a design choice, since research gives only the direction:

- The square keeps a small grumble small: a late bus (0.1) weighs 0.01, a failed exam (0.4) 0.15, a break-up (0.7) 0.45, a death (1) 0.9.
- `CARE_FOR_ANYBODY` 0.8: need asks for no merit, so liking changes a fifth at most.
- `concern_half_life_hours` 6: twice an emotion, because sadness lasts longest (Verduyn 2015, used only as an order), and gone within a day or so.
- The largest counts and not the sum, so telling it again makes nothing worse. An attack, or what the plant did wrong itself, is no such trouble: that is
  offence and regret.
- When that person is well again (their mood $m > 0$), $1 - m^2$ of theirs is left. Nothing else touches it: no water, no joke of somebody else.
- When they want something forgotten, a trouble goes if it was told at a time that goes, with whatever of theirs is at most twice as bad
  (`SAME_TROUBLE`), because more that was said about it belongs to it. Compared is how bad each was when they told it, since an older one has faded.
  Three tellings are kept for each person; the times of others about as bad stay with the lightest of them, so that forgetting still finds them.
  To forget a joke or a failed exam does not end a grief.
- From 0.1 (`NOT_CURT`, a choice) of theirs on, it is never told to be very short with that person, also when they turned to something else.

It never makes the plant cooler: impulses, how much it feels like talking, episodes and the resting mood all use the feeling without it, and it sets the tone
only towards that person. What it does is "stay close", with a pull of $1.4\,c_p$ for the news itself. After that the pull is
$0.55\,q$ (`CONCERN_PULLS`), with $q = c_p\,2^{-t/6}\,(1 - a)$ and $t$ the hours since they told it, so that it fades twice as fast as the sadness.
Taking things lightly and letting them go lose $0.5\,q$ (`TAKES_SERIOUSLY`). How far they turned to something else is $a$ (`turned_away`):
$(\max(interest, fun, tease) - 0.2 + 0.1\,asked)/0.1$, times $1 - 2\max(b, -m)$ because words about the trouble are no other subject, each within 0
to 1. So through nearly empty words it stays close for about 5 hours after a death and about 2 after a break-up, and it goes along at once when
they turn to something else, joke or are glad.

Whoever speaks is told only their own trouble as a reason. When that of somebody else is clearly worse, they hear that "something else from
earlier" weighs on it too, never whose. That it has nothing to do with them is said only to who told of no trouble. Help in danger (`HELP`) still comes first.

**Impulses** (Frijda 2014, Scherer and Moors 2019, EMA 2009). Each has a pull from the words, the feeling, liking, soreness and tiredness;
the table is in `impulses()`. The same one from just before, towards the same person, adds $0.2 \cdot 0.5^{minutes/6}$ when these words
give it something too. Staying close goes on through nearly empty words with at least $0.4\,(1 - a)\,2^{-minutes/15}$, counted from their last sad words,
so that it does not keep itself going. The strongest is told, with a second one within 0.08 unless one is warm and the other cool. Somebody in trouble always
gives "stay close" alone, and a question how it is gives "say how it is" alone. When it cannot be told whether they are upset, there is
no impulse. At a goodbye nothing is told that would go on with the talk.

A question adds 0.2 to telling its view, since who asks wants that first, wherever in the message the listener finds it (`asks_view`); a bare "why" does not, and unasked it loses 0.04. A small thing is taken
lightly, $0.34 - 0.4\,interest - 0.2\,tease + 0.06\,asked - 0.5\,offence$. When they tell of their own, it turns to them,
$(0.22 + 0.4\,interest)(0.5 + 0.5\,l)(1 - offence)$. Soreness makes it keep its distance from 0.2 on only, and half as much towards a joke. What it wanted twice in a row, whoever it was
for, loses its bonus and pulls 0.6 times as much, and 0.2 times after three (`WEARS_OFF`: digging in, its view, playing along, teasing), until
30 minutes pass or it wants something else. Replayed over the 168 messages of the two trials of 24 December 2026, with every person as a
stranger: digging in came first in 40 instead of 97, its view in 77 instead of 4. That says what it wants to do, not that its answers are better.

**How it shows.** Shorter lines in a low mood and longer ones in a high mood, by chance, so that lengths differ; no exclamation marks below
$P = -0.12$ (Hancock 2007, where people acted the mood). It asks something back 1.2 times as often as in 9f when it is curious or close, and just after a question or
otherwise 0.3 times. That 0.3 is a design choice. Seshadri 2026 is no measure for it: there *simulated customers* of a shop asked in 18.8% of
their turns and real customers in 9.8%, which says nothing about a companion in small talk.

A question that wants an answer of its own (`asks_view`) gets that first: yes or no, which one or what it would do, then the reason, and only then
what the impulse adds. To whoever feels bad, care comes first and the answer after it. This is a rule and no pull, so no mood outweighs it. It does not
hold for what it feels, for an earlier lie, for what it thinks of somebody it knows, for insults, or while somebody needs help, so hiding (`showing.py`) goes on as before.

When one of its last 4 lines in the talk began with "it depends", it is told to take a side. A bare "why" comes with the words of its own that
it is about: the last line of all if that was its own, else its last one to whoever asks.

A reaction that names no subject, such as "haha I love that", comes with the line of its own that it follows. At the first words of a talk, unless they ask
something, it is given by one chance in two the most telling thing that happened to its body since they last talked, at most a day ago.

**What the model is told.** The impulse, never the name of the feeling. Body, feeling and its reasons are left out unless the words are about the
plant, or a need is urgent and it has not spoken in this talk yet, because a model uses whatever facts it is given (Shin 2026).

Checked by simulation in `tests/inner_life/impulses_test.py`: after six insults it stays low through the next small talk, comes round after an
apology and jokes, and does not end as high as before. That impulses make a language model sound more natural is not shown by any source here.

## 9k. Its own mind

Notes that the plant writes itself, with links between them. No formula decides what it thinks. All numbers here are our own choice.

**When.** In its own time, at least 20 h after the last look back (3 h after one that failed), when no talk goes on and there was a talk since
that may be told. It is one call, over at most the 30 liveliest exchanges of the last 7 days, up to 10 minutes ago, because "that is a
secret" can still follow. It changes at most 3 notes, of which 1 is new, at least 1.5 days after the last new one, so it needs weeks to
build up a view of the world. A note without a reason is not kept, nor one whose reason only tells that it came up in a talk (`NO_REASON`),
nor one that tells of eating, playing, watching or the like as if it did so itself (`MADE_UP`),
nor one whose reason shares 5 words in a row with that of another note: one reason for everything explains nothing.
Nor is one that claims what a body in a pot cannot have done, such as "it tastes too sharp to me" (`CLAIMS_TO_HAVE`). That finds plain claims
only; the prompt has to do the rest. While a new note has to wait, it is told so beforehand.
Words that fit any talk, such as "people", bring up nothing. A view keeps its last 6 versions.

**What is left out.** Whatever is personal, private, secret, about trouble or told in a bad mood ($m \le -0.2$), and what shares its words with a
known fact of anybody (`gives_away`, 9b). So is all that somebody says in the 30 minutes after trouble or something private, what they call a
secret within 10 minutes, what a photo showed, and an answer to "you" given while it knew things of their life. Notes that name somebody it knows, tell such a fact, hold digits or code, or pull at people are not
kept. A person that it does not know can still be named; only the prompt speaks against that.

**When a note comes to mind.** A thing or belief when somebody uses its name or one of its words and it did not come to mind already in this talk, at
most 2, the longest match first and then the last changed, each with the first note it links to and its reason. When they ask why, the one that it told in its last answer comes up again. A note about itself when the words are about it, a way of talking 35% of the time, once in a talk. None while
somebody feels bad or did in the last 30 minutes, after its own fault, or at a goodbye, and none that matches what somebody told since.

**Fading.** A note that did not change or come to mind, by itself or through a link, for 45 days is let go of, as is the longest unused one beyond 40.

## 9l. What it said before

Home: `own_words.py`, on together with its own mind. All numbers here are our own choice, tried on the 168 messages of the two trials of 24
December 2026.

**Which answers.** Its answers to people of the last 90 days, at most 3000, that say something and do not only ask. The words of a message without the
common ones, names and fillers are its subjects. Per search at most 60 answers that share a subject and the 60 newest that share none are compared by the
text model, with what was asked and with question and answer together; the higher cosine counts. An answer fits from 0.33 with a shared subject, or from
0.5 without. The newest that fits is always told, because that is where it stands, with the 3 closest others. Without the text model, a shared subject does.

**The draft.** What it is about to say is looked up as well, for subjects that were neither in the message nor in what was found for it, from
0.45 and with a shared subject only. If that finds anything, it goes over the draft once, and that is one more call (9m). In the replay 31 of 168 messages brought
earlier answers back and 22 drafts would have been gone over. That it then contradicts itself less is not shown by this.

When they tell what it said ("you say slow things are better"), it is told to check that, and to say so when it does not remember it
(`TELLS_WHAT_IT_SAID`). In the paid trial of that day it had explained what it "meant" by words that it never said.

**What stays out.** What is still in the talk; whatever is secret, private, about trouble or beside it, as in 9k; all of it while somebody feels bad or leaves,
and at a bare "why". Whoever asks may be told of their own talks with it, unless others read along. Others are told an answer only if it shares nothing with
a known fact (`gives_away`, 9b) and, when it was said to somebody whose life it knows, holds no "you".

## 9m. What it makes up

Home: `claims.py`, on together with its own mind. Word rules in English and Dutch, no chance and no model. All numbers are our own choice.

**A shared past.** "You said", "I told you", "Mila said", "the one about", "your last question was", "remember when" and "last time you" make a claim. Its
subjects (9l, without words for choosing and adverbs) are looked for in the talk, their message, recalled memories, known facts, what else the prompt told, and
then in all talks of 90 days that the ears may know. One word has to be there, two when the claim has four or more. What *you* said counts only from them, with
its own words of this talk; what *I* said only from itself; a joke or story only from people or this talk, so that its own bread is not their pun. A quote has to
be literal, and for a "last" question from their last 2 lines. A claim without a subject is let through, and so is one that only tells how somebody feels
("you said you're worn out") when they have said anything: it can be a fair way to put "I'm exhausted", which no word rule can see. "We played" names no subject.

**A life.** Walking, travelling, trains, meals, coffee, films, books, video games, errands, jobs, parties, hands, eyes and possessions, said of itself. When they ask
what it does, "I" can be left out, but not when they ask what to do themselves: "a film, then bed" is advice then. Let through: `if I`, wishes, dreams, "no" before
it, its own food (light, water), opinions, the games that it plays with people, fixed phrases ("fingers crossed", "keep my eyes open", "in mijn ogen") and baking or
cooking in the heat. The rules for notes (9k) are stricter and stay apart.

**What follows.** One more call that names the sentence. An answer has at most one: the first draft is held against everything at once, and its claims, the earlier
words of 9l, forbidden words (numbers, code) and what a game asks for go into one request. If that call fails or gives nothing, the first draft goes on. After it
words are only cut. A sentence with a forbidden word always goes; when none is left, the fine ones of the first draft are said, and else the fixed line at a goodbye,
in need or in a game. A person who would get no answer at all gets one last try, which is the only third call. If a claim is left, its sentence goes; if that would leave nothing, it stays. The reason of the reply says that it happened, never what, because `/forget` does not read it. Nothing else is kept.

**Steps aside** when they need help or may, from their mood $-0.2$ down, for 30 minutes after trouble, at an offence or own fault from 0.25, a goodbye, a secret,
a private matter, a request to forget, and when they ask for a story.

**Tried** without a model on 353 recorded answers with the talks so far as support. The rules were made on the first 185: 5 flagged, all invented (a first version flagged one good answer too). The other 168 were
looked at once; 3 were flagged wrongly, and the rules were changed for these, so the 0 of now is no independent result. A later review wrote 66 honest and 30 invented lines, difficult on purpose: 19 and 20 were flagged,
and 3 and 26 after a change of the rules. On 48 honest and 22 invented lines that no rule had been made for, 1 and 19 were flagged, before the change 7 and 12.
What is still missed: rarer lives ("I grew up in Ohio"), a feeling that they did not tell, and a game with somebody with whom it played none.

## 9n. Coming back later

Home: `later.py`, on together with impulses and wants for talk. All numbers here are our own choice.

**What is open.** The last words of somebody with a name, when they told of their own life (interest from 0.4, with a fact or an impulse to turn to them),
when a line with a subject got only a sign, or when words that it wanted to go into (interest from 0.6) got no answer. Plain thanks, a laugh,
a yes or a sign (at most 5 words, all from one list) within 15 minutes leaves the first of these open; any other word of theirs closes it. A short "all done" or
"solved" opens nothing itself. Not open is what has a time at which it asks anyway (9e), and whatever is sad ($m \le -0.2$),
private, secret, unkind, a goodbye or near trouble (3 h). Whoever asks for rest, or closes a subject ("drop it", "let's not talk
about it", "never mind", "laat maar", "forget I said that"), is not come back to for a day.

**When.** Twenty minutes after their last words one chance of 0.4 (`come_back_chance`) decides, and if so, a time between 40 minutes and 3 hours after those words.
A time in the night is no time. There is one plan at a time, and one return a day for each person. The plan lasts an hour beyond its time. It wakes the plant only when
it may write to them (night, `reach_out_per_day`, a goodbye, quiet, 9f), nothing that it said is unanswered, nobody spoke in the last 10 minutes and nobody was in trouble in the
last 30. Since 9f decides as well, it comes back less often than 0.4. In that turn it can say one line to people, or let it go.

## 9o. Jokes

Home: `jokes.py`, on together with 9n. All numbers here are our own choice.

**What is kept.** The exchange just before somebody laughs (a "haha" that comes first, "got me", 😂, or fun from 0.6 that names nothing new), within 10 minutes. And playful lines
of theirs (fun or teasing from 0.4): once is no joke yet, but a second time, at least an hour later, on a shared word is; the joke is then only about the words that came back.
Six jokes and three of such lines for each person; the weakest, laughs plus returns minus misses, goes first, then the oldest. They fade after 60 and 21 days.

**When one comes back.** In light talk (nothing sad, unkind, private or secret, no trouble in 30 minutes, nobody who hurt it, not when tired) and when their words share a word with it, or are the first of
a talk and no more than a hello. Then by chance 0.25 (`joke_chance`), at the first words never together with news of its day. After that every joke with them rests 20 hours,
used or not. When nobody laughs within 10 minutes, that joke rests 4 days; the second time in a row it is dropped, and at once when it hurt.

**Whose it is.** A joke is as open as the place where its words were said, not where they laughed: from a private talk it stays private, and so does one of which the place is not known.
It goes when they call it a secret, within 10 minutes or later with a word that it is about, or as "that joke".

**Forgetting** (`forgetting.py`). "That joke" is the last one, "forget that" what they laughed about in the last 10 minutes, and other words mean every joke that shares a word with them.
"Everything", but not "everything about my exam", takes all their jokes, looks, scores and what was left open, with all facts and all that they ever said; so does "forget me", and
`/forget` with everything. When it cannot tell what somebody means, it asks, and does not say that something is gone. The moments in which these came up go as with a fact, and so does what else is theirs and shares a word with the joke. Facts that share only such a word stay, and so do the
words of others.

Replayed over the 84 messages of two recorded trials with a guess of what each one meant, it came up 0 to 2 times in a trial, each time when Tom brought up his pineapple himself.
That it is funny is not shown by this.

## 9p. Games, and photos of itself

Homes: `games.py` with `game_lists.py`, and `photos.py`. All numbers are our own choice and not tried on real talks.

**Games.** On with `talking`, and only with people. One game at a time per place: a group is one place, a talk with one person another.

| What | Number |
|---|---|
| questions, whoever thinks | 20, then one last guess |
| rounds of would you rather | 5 |
| a game that nobody goes on with waits | 1 hour, then it ends without a word |
| things and riddles that do not come back soon | the last 25 |
| calls of the model per move | 1, and 1 more if a draft gives the answer away, changes a riddle or asks two questions; then a fixed line is said |

What it thinks of and which riddle it takes is one even draw from those not used lately. Code finds the right guess, so another name for the same thing
counts only if the model begins with "You got it". An answer that was replaced by the fixed line does not use up a question. Giving up
counts for the plant, stopping for nobody. A move sets aside whether it wants to talk, how long it answers and what it wants to bring up (9e, 9f, 9j), but
no game begins while it wants quiet.

Any sign of need, a mood of -0.4 or lower (the line at which trouble is kept), one of -0.2 or lower about their own life, an offence, a goodbye or a secret
goes before the game. Below 0, only a plain guess, question or answer is a move, and a kind answer is never replaced by a question of the game. In a group,
games neither go on nor begin for 30 minutes after anybody there was in trouble. "Is it a bomb?" is no cry for help only when a player asks it right after
the plant's move, before anybody else spoke, and the thing is on a short list of objects. Illness, violence, fire and loss always stay serious.

A game begins only when the words ask for it: not at "can you think of something?", and never at a refusal. It ends when somebody asks to stop or gives up
and asks nothing beside it. In a group, words that were not said to the plant are a move only when they are plainly one: a short question about "it", the right
guess, giving up, or a bare yes or no to its question. A name that is also an everyday word ("bij", "want", "morgen") counts as named only with an article,
behind "it is", or alone.

**Photos.** A photo counts as one of itself when the words say so, or when it shows one potted plant and neither words nor photo name another. In doubt it does not.
Kept are 12 looks of at most 400 characters. They are made only of a fixed list of words for a plant, its pot, its colour, shape and health, and a piece of a sentence with any other word is left out,
so objects of the home and written text are never in them. A look from a private talk is told only there, to whoever showed it; an older one without a mark counts as private.
A second photo within an hour in the same company replaces the first. When there are too
many, the one closest to its neighbours in time goes, never one of the last 3. It is told the last one, and of those at least 14 days old the one nearest to 30 days.

## 10. Worked examples

Both are checked in `tests/inner_life/`.

**1. Thirst, judged, with one memory.** $u = 0.5$, $h = -0.8$, $r = 0.25$, $m = 0.8$ give $w = 0.88$,
$b = 0.704$, $J = (-0.4576, 0.2464, -0.308)$ and $s_J = 0.704$. The body feels $(-0.8, 0.4, -0.3)$ with
strength 0.8, so reasoning weighs $0.704 / 1.504 = 0.468$ and $F = (-0.6397, 0.3281, -0.3037)$. One memory of
fear $(-0.64, 0.6, -0.42)$, score 0.6 and strength 1, moves it by $q = 0.15$ to $(-0.6398, 0.3689, -0.3212)$.

**2. Pleasure over time.** A newborn with $T = 0$ takes in $P = -0.6$ with strength 0.8: $C = -0.6$, $M = -0.09$,
$E = -0.51$. Three hours later $E = -0.255$, $M = -0.0862$, $C = -0.3412$. A kind word, $P = 0.4$ with strength
0.25, has grip 0.5: $C = 0.0294$ and $M = -0.0862 + 0.15 \cdot 0.3706 = -0.0306$.
