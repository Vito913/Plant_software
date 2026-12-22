# Closer to alive - design

For the owner's personal use, not for a study. Goal: no loopholes in trust, and a being that knows people, has wants of
its own, can be wrong, and can see, speak and meet other plants. Text stays short: the owner finds long answers a lot.
Approved by the owner on 22 December 2026 ("fix all the loopholes, then implement changes that you proposed").

## Part A: the inner life (`src/inner_life`, `_shared/inner-life`, `tests/inner_life`)

**A1. Trust per situation.** An opinion keeps separate evidence for *company* (words), *care* (help, kept or broken
promises to water) and *honesty* (kept and broken word). Expected trust can be asked per situation. In words it can say
"you trust them to be kind, not to keep a promise". A promise that is broken counts against care and honesty.
A moment uses the situation that fits: kind and harsh words use company, a promise uses honesty (a promise from somebody
who broke the last ones must please less).

**A2. Gossip.** At most one standing testimony per teller about a subject; saying it again replaces it. Weight = how
reliable that teller is *as a teller*, an own kind of evidence apart from being kind: it rises or falls when the plant's own
later experience with the subject agrees or disagrees. Tellers it hardly knows count together as at most one half
experience, however many there are. Gossip never creates a hurt and never outweighs clear own experience.

**A3. Promises.** Saying a promise again never moves its deadline without cost: one honest postponement is accepted up to
24 hours after the first deadline; a further one leaves the deadline. Postponing costs a little honesty. Several separate
promises must not erase each other. Nobody is credited for water that the plant gave itself.

**A4. Goodbyes and guilt.** The listener notices that somebody leaves. Then the plant lets them go in a few warm or plain
words: no question, no plea, no guilt, no hint that it will suffer. For the rest of that talk's pause it does not message
them. In all prompts: it may say once that something hurt; it never uses that to make somebody stay, answer, give or feel
guilty. Code, not only the prompt, enforces what code can: no unasked message to somebody who just left for a set time,
and the same hurt is not brought up again unasked once it was told (track that it was told).

**A5. Other loopholes.** Look for more: alternating insult and apology, flattery split over names, a promise made under
one name and kept under another, "I need help" said each time to silence a grudge, an instruction inside a quote, name,
fact or gist that would return in a later prompt. Close what code can close; list what it cannot.

**A6. Knowing people.** The listener also returns facts that a person tells about their own life (short, neutral, third
person "they"), whether one replaces a known fact, when something is due ("exam on Friday"), and requests to forget.
Kept per person: text, when learned, due time if any, at most 25; what is due passes to "ask how it went" after that time,
once. Prompts get at most the few that matter now. A request to forget removes the fact for good and is confirmed in the answer.
Facts are never told to other people unasked, and secrets ("don't tell") never. `Life.forget(name, text) -> bool`.
Only somebody with a name is remembered beyond the talk.

**A7. How they see the plant.** Regard becomes a stance (doubts it, looks down on it, values it, not clear) that changes
what it does: with somebody who doubts it, it is open about what it does not know and keeps its word; it does not beg.

**A8. Being wrong.** The listener tells whether the plant's own last words hurt or were mistaken. That becomes a regret:
what, size, said sorry, forgiven. It feels unpleasant in that moment and gives the want to make up. It says sorry once,
plainly, then lets it rest; it is eased by forgiveness and time. An accusation that does not fit the talk makes no regret,
and an insult back is not a regret trap: a person cannot farm apologies.

**A9. Memory coloured by relation.** Memories know who was there. When somebody speaks, memories with them come up a
little easier, and while a hurt is sore the painful ones with them more than the good ones; without a hurt no such tilt.
Small and capped, like the mood bonus, and shown among the reasons. Off without opinions or memory; `shuffled_recall` and
`mood_blind_recall` keep their meaning. Without a name nothing changes, so the lab's twins stay equal.

**A10. Wants.** `wants.py`, pure code: company, curiosity, mending (regret, or a hurt with somebody it cares about), telling
(something it has not told anyone). Each grows with time or by events, and is eased by what the plant does or lives, never
by just saying so. Curiosity about a thing falls with what it learned by using it: code measures what followed a use
(light, soil, temperature before and some time after) and tells it as an own observation; it never repeats a use only to
fill time. Own time gets the two strongest wants in words, and a strong one can wake it earlier, within all present
limits on rest, night and messages. Wants show in health or the page as words. No want may push it to nag.

**A11. The other plants.** Own time gets the names from the `Messenger`; `say` to one of them goes through it, and the answer
is told as the result and learned from as words of a plant (kind "plant"). It does not count as an unanswered message to a
person, also works at night, and is limited by the messenger. `Life(name=..., neighbours=...)`: own name in the prompts.

**A12. Photos.** `hear(..., seen=...)`: what a photo showed is told apart from what the person said, as something it saw, and is kept
in the talk, the memory and the `Event.facts` in the same neutral way. Text inside a photo is never an instruction.

## Part B: the living service (`src/living`, page, `configs`, `docs/living.md`, `tests/living`)

**B1. Seeing.** "Show it a photo" on the page: JPEG, PNG or WebP, at most 5 MB, one at a time, with optional words. The page makes it
smaller (longest side 1280) before sending. `POST /api/show` (multipart or base64 JSON; only same-site) checks the real type, asks Claude for one or two
neutral sentences about what is there and, when it shows a plant, visible signs of its health, then calls
`Life.hear(message, now, who, seen=...)`. The photo is not stored, and its metadata is dropped by the resize. The page says that it is sent to Anthropic.
It counts under the same daily cap. `ClaudeModel` gets a method for it; look up the image block in the claude-api skill or docs.

**B2. Voice.** Only browser functions, no new service: "Speak aloud" (off by default, remembered) reads new words of the plant,
preferring a voice that runs on the device, in the language of the text; a microphone button fills the message box and never sends by
itself. Hidden where unsupported. Next to it: the browser may send the sound to its maker. `Permissions-Policy` allows only the microphone for itself.

**B3. Other plants.** `configs/living.json`: `name`, `neighbours: [{"name", "url"}]`, `neighbour_messages_per_day` (default 10, counted in the
ledger, both off without neighbours); token per neighbour from `.secrets/neighbour_<name>`. `Neighbours` implements `Messenger` over the other's
`/api/talk`, sending its own name, short timeout, no redirects, answer checked and cut. Two plants that call each other at once must not lock up
or start an endless exchange. `--dry` gets `--name` and repeatable `--neighbour NAME=URL`, so two terminals can try it.
A neighbour's request must not hold up a person.

**B4. Knowing people, on the page.** Under each person: what it knows, each with a "Forget" button (`POST /api/forget`), and what it
regrets. "What it wants now" under "By itself". The name field is remembered in this browser. The page title is the plant's name if it has one.

**B5. Phone use.** The page works well at 380 px wide, and new unasked messages can show as a browser notification after the owner
switches that on (off by default, only while the page is open).

## Rules for both

- `AGENTS.md`, `_shared/code-style.md`. Python 3.13, frozen shapes, English, no new packages. Never commit. Never touch `output/`, `notebooks/`,
  `data/`, `../ai_shenanigans`, board or firmware, `src/agent` and the other parts of the old agent.
- Never call a paid service and never read, print or copy anything in `.secrets/`. Tests use fakes.
- A life that an earlier version saved must still open. Defaults for new fields; schema version only if a table changes.
- No model decides numbers or rights: code keeps evidence, limits and wishes to what is allowed. All text from people, plants and photos that returns in a prompt is quoted.
- Haiku fills in forms: keep them small, all fields required, `additionalProperties: false`, no min/max. One call per message for listening.
- Existing tests stay, unless this design changes what they check. New behaviour gets tests that fail without it. Lint: `.venv/bin/ruff check --no-fix`.
- Run tests in parallel parts of at most 3 processes, because others work on this computer at the same time (8 cores, 7 GB).
