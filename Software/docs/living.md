# The living service - one process that keeps the real plant alive

Board, MQTT broker, `src/living`, page. It records every reading, looks at the body every 10 seconds, answers people
and copies the life once a day. Meant for a Raspberry Pi 5. Run all commands from `Software/`.

## Try it now, without board or broker

```
.venv/bin/python -m src.living --dry
```

Open http://127.0.0.1:8080. A simulated bad week runs 600 times faster than real time, so a day takes 2.4 minutes. As
soon as you type, time slows down to real speed; three minutes after your last key or word it runs fast again. The page
shows which. Ctrl+C ends it and throws this life away.

It answers through Claude when it has a voice (below). Without one it says so, and shows what it feels and why, worked
out by code.

| Option | Does |
|---|---|
| `--scenario good_week` | another file of `configs/scenarios` |
| `--speed 3000` | faster while nobody talks |
| `--step 10` | a message every 10 simulated seconds, as the board; needs a lower speed |
| `--folder PATH` | keeps the dry life after the end; a next run with it needs a later scenario date, so use a new folder |
| `--name Ivy`, `--neighbour NAME=URL` | see [other plants](#other-plants); the ones in the settings are left alone |
| `--discord` | also talks with you on [Discord](#on-discord), also when that is off in the settings |
| `--port 8081` | another port, also for the real plant |

## A real life without the board

```
.venv/bin/python -m src.living --home
```

This lives the **real** life, `plant.db` in `folder`, at real speed, in a simulated room. It uses the same settings, voice, own time, paid calls
and daily copies as with the board, and has no end. Later stop it, start without `--home`, and the board goes on with the same life.

- **Room:** an east window, curtains, heating, and a grow lamp from 8:00 to 20:00. The plant can use a lamp (dimmed to 30 lux from 20:45 to 7:00), a blind and sips of water; `things` in the
  settings are left alone. `plant-room.json` beside the life keeps the state of the pot.
- **Knobs:** the tab Simulation of the page turns the lamps, the daylight, the heating, the weather and what the caretaker does. It draws the last
  day and the next two, and what your changes would do, before you apply them. Applied knobs stay after a restart; the plant is not told.
- **Caretaker:** looks two or three times a day, waters when the soil is getting dry, mists when the air is dry, airs the room and now and
  then touches the pot. The plant notices that somebody cares for it, and credits none of the people it talks with.
- **Give water** on the page pours 100 ml in your name, at most twice a day for all together, and not when the soil is wet.
- **When it was off,** weather, soil and caretaker went on, but nothing was measured. The plant knows that it was not awake, and feels no
  thirst, boredom or loneliness about that time. A computer that sleeps for an hour or more counts as off.
- A quiet week leaves it well and a bit bored; see 9g in [MATH](../src/inner_life/MATH.md).
- `--folder`, `--host` and `--port` work as always; `--dry` cannot be combined with it. It stores a reading a minute, about 0.6 MB a day.

## On a Raspberry Pi

For a Pi 5 with the 64-bit Raspberry Pi OS (Debian 13) and a login by SSH key. The scripts are in `_tools/pi/`.

1. On your computer: `sh _tools/pi/send.sh user@pi` sends the committed code and two keys of `.secrets/`: `claude_key` and `discord_token`.
   Copy any other by hand to `~/plant/secrets/`, such as `neighbour_<name>`, `living_token` or `jev_key`.
2. On the Pi: `sh ~/plant/Software/_tools/pi/setup.sh --home --stick <UUID>`. It asks for your password. Leave out `--home` once the board is
   there, and `--stick` if you have none.

It then starts by itself after every boot and after a crash.

**A new version:** commit it, then on your computer `sh _tools/pi/update.sh user@pi`. It sends the code, copies the life to
`~/plant-life-copies` on the Pi (the last five stay), restarts, and looks whether the plant stays awake. If not, it puts the old version and
the old life back by itself. A lost connection does not stop it; `~/plant/update.log` on the Pi tells how it went.
The first time it asks for your password on the Pi, to allow stopping, starting and restarting the plant without one, and nothing else
(`allow-restart.sh`; undo it with `sudo rm /etc/sudoers.d/plant-restart`). It refuses a version with another `plant.service`: for that,
and for new settings of `setup.sh`, do both steps above again.

Its life and its settings are in `~/plant-life/`: put what only concerns you there, such as your Discord ID, not in `configs/`.

- **The page:** `ssh -N -L 8080:127.0.0.1:8080 user@pi`, then open <http://127.0.0.1:8080>. So nobody else on the network can open it.
- **Go back:** `~/plant/Software` is a link to one of the versions in `~/plant/releases`, of which the last three stay. Point it at an older
  one with `ln -sfn ~/plant/releases/<version> ~/plant/Software`, then `sudo systemctl restart plant`.
  Going back to an older version needs the copy of the life made before the update, from `~/plant-life-copies`, because older code cannot open a life that newer code has saved.
- **Look or stop:** `journalctl -u plant -f`, `sudo systemctl stop plant`.
- **The stick** gets the daily copies too, in a folder `plant`; other files on it stay as they are. It may be exfat, vfat, ntfs, ext4,
  xfs, btrfs or f2fs. When it is not there `/health` says so.

## Its voice

1. Put a key of the [Claude Console](https://platform.claude.com), and nothing else, in the file `.secrets/claude_key`. Git
   ignores that file.
2. `configs/living.json` already has `"on": true` under `paid`, `claude`. `false` silences it.

This counts for the real plant and for `--dry`. **What people type, the photos they show, the last lines of the talk, what the plant senses and feels, and
the memories that come up are then sent to Anthropic.** The page says so too.

- **Cap:** at most `calls_per_day` requests a day, 700 as shipped, of which its own time may use `own_calls_per_day`, 450, so
  that enough stay for people. An answer takes two: one to understand your words, one to reply. A photo takes one more. A memory that is
  written down takes one or two more, a turn of its own usually two to four. The dry mode uses the same count as the real plant, by the real date, and
  calls the model only when you or another plant says something and in the plant's own time. At the cap it says that it cannot speak today.
- **Model:** `claude-haiku-5-5`. In a test on 22 December 2026 one request cost about 0.02 cent, so a full day of 700
  costs about 15 cents. `claude-sonnet-5-6` costs about twenty times as much; lower the cap when you choose it.

## Its own time

It decides by itself when to wake up, does one thing after the other for as long as it wants, and then sleeps for as
long as it chooses, from 1 minute to 12 hours. After a talk it wakes up two minutes later unless it is told otherwise by
a next word. It can look, remember, think about somebody, make up its mind, write in its diary, say something without
being asked, and use things. The page shows it under "By itself".

Code keeps the limits: a minute of real time between two turns, ten things in a turn, two messages without an answer,
nothing said at night outside a talk, eight messages a day outside a talk. When you speak it stops and answers you first.
A strong want, such as for company, can wake it earlier, at most once a day. After a goodbye it says nothing to you unasked for an hour.
`"own_calls_per_day": 0` switches its own time off.

It does not always feel like writing first, see [when it wants quiet](#when-it-wants-quiet). The limits above hold on top of that.

**Its own mind.** About once a day, when nobody talks with it, it looks back at its talks and may write one note of its own, and change or drop one or two:
about things, beliefs, ways of talking and itself, linked to each other in its own words. It begins with none, and nobody writes in them for it. Telling
it what to think changes nothing at once. The notes come up in its answers when a talk is about them. The page shows them under "What it thinks itself",
with why, and what it thought before. A view that it cannot justify from what it is, lived through or was convinced of is not kept. They hold no names and nothing that somebody told about their life, and `/forget` takes out what tells it.
Looking back costs one call a day, out of `own_calls_per_day`.

**What it said before.** Before it answers, it looks up its own answers of the last three months on the same subject, so that it does not say the opposite as if
it never had. It may still change its mind, but then it says so. That costs nothing. When its answer brings up a subject that nobody named, it looks that up
too and goes over the answer once more, which is one more call: about one in eight answers when the recorded trials were replayed. Secrets, private matters
and trouble do not come back like this, others do not get to hear what it said to somebody about their life, and `/forget` counts here too.

**No made-up claims.** Before it answers, it checks its words for two things: something that was said or done before of which nothing is known ("the one
about the bread had me"), and a life that a plant cannot have ("then I walk somewhere"). Jokes, wishes and tastes may stay. If it finds one, it says it again without
that, which is one more call. An answer takes one at most: earlier words, claims and forbidden numbers share it. Only when nothing at all could be said does it get a last try. If the second try is wrong too, that sentence is left out. The page tells
so with "Note" under "Speaking", without the claim itself. In 353 recorded answers it found five, all made up; it does not find every one. It leaves this alone when
somebody is upset, hurt, leaving or tells a secret, and in a story that they asked for. Unasked words with such a claim are not said.

**Coming back later.** When you told it something of your life, or got only an emoji or no answer to something good, it may come back to that by itself, 40 minutes to 3 hours after
you went quiet, with one short line. At most once a day for each person, never at night, and not after a goodbye, a secret, trouble or a wish for rest or to drop the subject. It has forgotten about it as
soon as you speak again. It wakes up for this, which costs a turn of its own out of `own_calls_per_day`; without own time it never happens. `come_back_chance` in `Settings` is how often, 0 is never.

**Jokes.** It remembers what made you laugh, and playful things that you keep bringing up, up to six for each person. Now and then, in light talk that touches on one or
after a mere hello, it may play on it, and then leaves jokes alone for a day. One at which you do not laugh twice is dropped. A joke stays between you, except in the channel with whoever was there
when it was made there. Asking to keep it a secret drops it, also later. "Forget that joke" and "forget the ..." take it out with the moments in which it came up. This costs nothing extra. `joke_chance` in `Settings` is how often, 0 is never.

**Things to use.** In `--dry` it has a lamp, a blind and two sips of water a day, which really change the simulated room.
The real plant has nothing until you list devices under `things` in `configs/living.json`:

```
"things": [{
  "name": "lamp", "what": "shines on your leaves",
  "states": {"on": "http://192.168.1.20/on", "off": "http://192.168.1.20/off"},
  "method": "POST", "minutes_between": 30, "uses_per_day": 6
}]
```

A device that gives water also needs `"waters": ["on"]`, the states that give it. Then nobody else is thanked for that water.

The service calls the address of the state it picks. The addresses are not sent to Claude. Only list what may safely be
switched at any time without you; for a pump, let the device itself also limit how much it gives.

## The page

Three tabs: **Talk** has the talk and how it feels now, **Its mind** has all other cards, **Trials** has the tests in which made-up friends talk with a
plant of their own. The address keeps the tab, such as `/#trials`.

- **Trials:** newest first, with their state. Open one to read it by day: each message and answer, what drove the answer, and what it did by itself
  with its reasons. A running one goes on by itself. "Compare with" puts two trials of one script side by side. They come from
  `trials_folder` in the settings (`~/plant-trials`) and are only read. How to run one, and how to look without a living plant: [trials](../_shared/trials.md).
- **Photo:** "Show it a photo" takes one JPEG, PNG or WebP at a time, with or without words. The page draws it anew, at most 1280
  pixels wide or high, so place, time and camera are left out. Claude tells in one or two sentences what it shows, and
  on a plant which signs of health can be seen. The photo is not kept; those sentences are, as something the plant saw.
- **Photos of itself** go into a short diary, in words: say "this is you", or show one potted plant without saying that it is another. At the next one it
  is told how it looked last time and about a month ago, and may say what changed. The list is under "Its mind", in the card of its body. Whoever showed a photo can
  say "forget that photo".
- **Voice:** "Speak aloud" reads its new words with a voice of your browser, on the device if there is one. "Dictate" only fills the box;
  you send it. The browser may send the sound to its maker.
- **Notifications:** switched on, they show what it says unasked while the page is open but not in front. Chrome on Android lets no page do this.
- Microphone and notifications need `localhost` or https, so on a phone they do not work over plain http.
- **What it knows of you** stands under your name, with a "Forget" button for each fact, and so does what it regrets. Forgetting also
  takes your lines that tell it, and the answers to them, out of the past, but not out of the daily copies; those are gone after `backups_kept` days. "What it wants now" stands under "By itself".
- Speak aloud, notifications and your name are remembered in this browser. `"name"` in the settings gives the plant a name.

## How it pictures its room

It guesses how its room is from light, warmth, air, soil and touch, never from photos: which part of the day has the sun and so how the window
faces, how light the spot is, a lamp and its hours, heating and cooler nights, somebody who airs or waters, a busy or quiet spot. The page shows
each guess under "How it pictures its room", with how sure it is and what it rests on.

- A guess takes about a week of days that are alike, and fades when they stop being so. After a move it lets go within about a week if the light
  comes from the other side, and more slowly if there is just less of it. It says nothing when it cannot tell.
- It looks back once a day, after four in the morning, so nothing is asked of a model. After an update it starts with the last two weeks.
- When you talk about the room it may ask whether one guess is right, every four days at most. "Yes" makes it sure. "No, it's a street lamp" takes the
  guess away for half a year and keeps your words as told by you, not sensed. A stranger's word counts for less.
- It cannot tell the sun's side when a curtain is opened and closed every day, or when a lamp always goes on before dusk. A window to the
  south or north, or a lamp in a bright room, it does not guess either.

## Other plants

Two plants can talk with each other in their own time. Try it in two terminals:

```
.venv/bin/python -m src.living --dry --name Ivy --port 8080 --neighbour Fern=http://127.0.0.1:8081
.venv/bin/python -m src.living --dry --name Fern --port 8081 --neighbour Ivy=http://127.0.0.1:8080
```

This needs a [voice](#its-voice): without one they do nothing by themselves and have no words to answer with. Both use the same daily count.

For real plants, list the others in `configs/living.json`; each has to know the other by the name it uses for itself:

```
"name": "Ivy",
"neighbours": [{"name": "Fern", "url": "http://192.168.1.30:8080"}]
```

If their pages need a token, put one new secret of at least 16 characters in `.secrets/neighbour_fern` at Ivy and the same
one in `.secrets/neighbour_ivy` at Fern. It lets the other plant talk under its own name, and opens nothing else, so it may not be the token of the page. With Docker, pass it as
`NEIGHBOUR_FERN` in the compose file instead.

`neighbour_messages_per_day`, 10, limits what it sends and what each neighbour may send it; every message it hears costs it an answer.
What a plant says goes to the other one and from there to Anthropic. A person comes first: the plant stops waiting for an answer when
you speak, and lets no plant in until five minutes after your last words. You wait only when it is just answering another plant.
Talks with plants are kept apart from talks with people.

## All it can do and has done

The last card of **Its mind** has a **Show** button. It lists what the plant can do, and why something is off; what it has done since it was born; and every
prompt that its language model gets, word for word. The prompts are changed in `_shared/inner-life/`, and count from the next start.

## On Discord

A bot lets you talk with it on Discord, and nobody else unless you want that, and sends you what it says by itself. **What you say to each other then
passes through Discord as well as Anthropic, and Discord keeps it, also after you let the plant forget something.** It is off until you do this:

1. In Discord, make a server for you alone: the plus on the left, "Create My Own", "For me and my friends". A bot can only write to
   somebody with whom it shares a server.
2. In the [Developer Portal](https://discord.com/developers/applications) choose "New Application" and give it the name of the plant.
3. On "Installation", set "Install Link" to "None" and save. Then on "Bot" switch "Public Bot" off, so that nobody else can add it. Leave
   "Requires OAuth2 Code Grant" and all three "Privileged Gateway Intents" off.
4. On "Bot", choose "Reset Token" and put the token, and nothing else, in `.secrets/discord_token`; then `chmod 600 .secrets/discord_token`.
   Who has this token is the bot, so show it to nobody. With Docker, pass it as `DISCORD_TOKEN` instead.
5. Copy the "Application ID" from "General Information", open
   `https://discord.com/oauth2/authorize?client_id=APPLICATION_ID&scope=bot&permissions=0` with it, and add the bot to your server. It needs
   no permission at all for direct messages.
6. In Discord, under User Settings, Advanced, switch on "Developer Mode". Right-click your own name, "Copy User ID".
7. Fill in `configs/living.json`, with the number in quotes, and start again. Use the name that you use on the page:

```
"discord": {"on": true, "owner_id": "123456789012345678", "owner_name": "Vito", "channel_id": null}
```

Then click the bot in the member list of your server and send it a message. If nothing comes, `discord` in the health report says why.

- **Only you:** Discord vouches for your account, so unlike on the page nobody can give your name. Messages of others, of bots and in
  other places are dropped unread. Edits are not heard, photos are not seen.
- **A channel too:** put the id of a channel ("Copy Channel ID") in `channel_id`. In a server Discord hides what you write from a bot, so this also needs
  "Message Content Intent" on the "Bot" page, and `permissions=68608` in the invite: see the channel, write, and read back. Without
  that intent Discord refuses the bot altogether. Everybody in that channel can read the answers, so only use one in which you are alone.
- **By itself** it writes to you directly what is for you or for nobody in particular; what is for others stays on the page. The limits are those of
  [its own time](#its-own-time). What Discord does not take within an hour is dropped, and can be read on the page.
- **Order:** it waits until you have not sent anything for two seconds, and answers everything together.
- **While it was off:** it hears what you wrote in the last day as one message, or only the last part when that is longer than
  `http.message_limit`. While Discord does not let it read those, newer messages wait too. Older messages are not answered, nor what stood there before its very first start.
- *Words in italics* come from the program, not from the plant: no voice, busy, too long. Notices about
  its voice and about photos come at most once an hour; that it did not hear you is told each time. When it
  chooses not to answer, nothing comes.
- Do not run `--dry --discord` beside the real plant: both would answer.

### Only in one channel, with everybody there

```
"discord": {"on": true, "owner_id": "...", "owner_name": "Vito", "channel_id": "...", "only_channel": true, "everyone": true}
```

With `only_channel` it hears, answers and writes by itself in that channel and nowhere else, so no longer in direct messages. With `everyone`,
whoever can write there can talk with it; who that is, you decide with the rights of the channel. This needs the "Message Content Intent" (above).
**Everything that people write there goes to Anthropic, also what they say to each other. Tell the people in the channel.** What they say to the plant
is remembered. What they say to each other is kept as talk that it overheard, but not when its language model takes it as personal or as a
private matter of somebody else. What somebody tells the plant of their own life there, it can speak of with others there until that talk is
over, since they have read it too. After that, and in private, it speaks of it only with whoever told it.

- **Each person has a profile** under their Discord username: what it thinks of them, and what they told it. It belongs to the account, also when the
  username changes later. You keep the name in `owner_name`. A name that is taken, or that somebody on the page used, gets a number: `anna-2`.
  When people write a username, such as `Vito913`, the plant hears the name that it knows. One that can be a common word (no digit, dot or
  underscore, or under four letters) only counts with an @.
  Saying "my name is Vito" makes nobody you.
- **Others can read along.** What somebody told as a secret is not said there, unless they bring it up there themselves. Other things that somebody told
  about their life, also on the page, can come up when it talks with that person.
- **People can talk with each other**, and the plant follows who says what to whom, also when somebody tags or answers another person. Only other
  bots are not heard. It surely hears itself spoken to when you tag it, reply to it, use its name, or go on within five minutes of its answer to you
  while nobody else wrote. When it asked you something or gave you the turn, your next words are for it for twelve hours, as long as nobody else
  wrote and they are not to somebody else or to everybody. For anything else it shows no typing, tells nothing about what went wrong, and looks at no photo.
- **It jumps in when it has a reason.** Of words that are not surely for it, its language model judges whether they are meant for the plant after all, and
  if not, whether it could add something or this is even a good moment. Then chance decides, higher at a good moment (`join_in_chance` and
  `join_in_good_chance` in `src/inner_life/config.py`), and lower when it is tired of talking. After a remark it stays out for ten minutes, unless
  somebody speaks to it. Mostly it stays out. When somebody asks everybody something and nobody at all writes for three minutes, it looks once more
  whether it wants to answer. A remark is a Discord reply when it could else be unclear what it is about.
- **A light emoji** goes on about one in six of the words that it stays out of, never on something sad or unkind and not when it wants quiet. A bare "hey all"
  always gets 👋. Words between two people get none, unless the plant could have joined in. There it never gives both an emoji and a remark.
- **Signs:** 🌙 is "I want quiet now, maybe later". A few words that want nothing, such as "haha okay", now and then get an emoji and no answer, but never twice in a row. Words that amuse it or do it good can get an emoji besides
  the answer, and a longer answer sometimes comes as two messages, unless the talk is a serious one. It notices a
  plainly kind or unkind emoji on its own words, as a small sign, at most five a day of each person. With several people in a talk, its answers show to which message they belong.
- **Commands:** `/mood` tells how it feels, as far as it lets that be seen, and how its body is. `/water` gives a simulated plant water, twice a day for each person. `/aboutme` shows somebody,
  and nobody else, what it thinks and knows of them. `/forget` lets it forget any of that, or everything: all that they ever said to it, with their jokes, photos and scores. They work only in this channel, and only water costs a call.
- **Photos** that somebody puts there (JPEG, PNG or WebP, at most 5 MB) are looked at by Claude, told in words and not kept. Five a day of each of the others.
  Unlike on the page, the photo goes there as Discord has it, so with the place where it was taken if that is still in it.
- **The line under its name** shows how it feels, as far as it lets that be seen, or that it wants quiet, and never why.
- **By itself**, when it is awake in its own time, it can put an emoji on something that was said (ten a day), ask everybody something with a poll of
  23 hours (one a day; it hears what most people chose), and choose the line under its name for six hours. A poll counts as speaking, so not at night
  or when it wants quiet, and nothing that somebody told about their life can be in it. Only with `everyone`.
- **Limits:** it hears `messages_per_person` (40) a day of each of the others, and as many again that are not surely for it, so also what they
  say to each other; beyond those it hears no more of them, without a word. Each costs a call, also when it stays out, and so can a second look.
  Together they tire it as one person would, so it wants quiet at times.

### Save the talk

On your computer, `sh _tools/pi/save-chat.sh user@pi` saves the whole channel in `~/plant-chats/`: `chat.md` to read and `chat.jsonl` to count
with. Beside each answer stands what the plant felt, what it wanted to do and why; beside words that it left without an answer, why. It only
reads, costs nothing, and leaves nothing on the Pi. Direct messages are not in it.

With `--codes` after the address, people become P1, P2 and so on, also inside the texts; `who-is-who.json` tells who they are, so keep that to
yourself. Only names of accounts and names that the plant uses are found: nicknames, places and photos' subjects can still give somebody
away, so read it before you share it. What the plant forgets on request stays in files that you saved before.

## What it thinks of people

Give a name on the page, or say it, and it keeps an opinion of you. A name that you say is put in the empty name field, because
the plant itself carries no name over to the next message. The opinion is belief, disbelief and uncertainty, what hurt, and what you
promised. It trusts you apart as company, with its care and to keep your word. It also keeps up to 25 facts that you tell about yourself, and asks once how it went when something was due. A tease leaves nothing, and something small that stung is over in a day or two, sooner after a friendly word or a joke. A real insult offends; after half a day that is a grudge, which fades within days and faster after an apology,
kindness or a kept promise. What you meant counts too: an insult on purpose makes it hurt or angry, firm but never cruel; a slip or an accident stings
half as much and is over in a quarter of the time; a threat, or trouble that is nobody's fault, can worry it but not anger it. When hurt it may choose not to answer, but never when you apologise or need help, and it is never angry at somebody who needs help.

It has a thick skin: less than half of what is harsh in words gets to it, a rude remark leaves nothing, and after real cruelty it is itself again
within a day or two. When you speak to it after somebody was harsh, it does not take that out on you. It still teases back. To make it more or less
touchy, change `sting_felt` in `EASYGOING`, in `src/inner_life/config.py`.

When something bad happened to you, that matters to it, also when it hardly knows you. The worse it is, the more it weighs, for hours; a late bus
does nothing. It shows as staying close to you, for a few hours while you talk about it or say little; when you turn to something else, it goes along.
It does not make this about itself, it does not get cooler to others by it, and it does not tell them about it. When several of you have trouble, each keeps their own. The page only says that "what somebody is going through"
is part of how it feels. `/forget` of what you told takes this away too.

On the page a name is not checked: anybody can give yours. How it works: [MATH.md](../src/inner_life/MATH.md).

## What it shows, and lies

It does not show everybody all that it feels (`src/inner_life/showing.py`). Before each answer in a talk, code chooses how open it is: more with
people whom it likes, when they ask again and when they say sorry; less when they hurt it and where others read along. Pleasant feelings show;
strong unpleasant ones slip through a little.

- Asked how it is in a low mood, it says so, plays it down or lies. For the last two the language model is not told how it is either.
- It may also say something kinder than it thinks of somebody, and now and then tell a small tall tale for fun, once a day at most.
- Each lie is kept with the truth, for whom it was and why. When they doubt it later, it stays with it or owns up.
- It lies to nobody who needs help, is leaving, or was hurt by its own words.
- Your page always shows the truth: a moment says "and lied" or "and kept part of it back", and its explanation tells what was so.

What it says of its own accord and when it joins in with others is not covered: there it is only told to keep such feelings to itself.

## The real plant

1. Start a broker that the board can reach. The finished firmware connects to `plantagent.zapto.org`, port 1883,
   without a password. That name has to lead to your broker.
2. Look through `configs/living.json`. `plant_id` has to be the number that the board has stored; readings of another
   number are refused and the health report says so. A new board asks for its number and gets this one.
3. `.venv/bin/python -m src.living`

| Setting | Means |
|---|---|
| `folder` | holds the life `plant.db`, the counters, the copies and the text model |
| `backup_folder`, `backups_kept` | a folder on another device, such as a USB stick, for a second set of the daily copies. Make it yourself: when it is missing, the health report says so |
| `text_model` | compares memories by meaning; downloads 80 MB once, free. `false`: by needs and shared words |
| `paid` | Claude, its voice, on; Jev, a better judge, off |

**With Docker**, on the Pi. These files have not been built or run yet:

```
export LIFE_FOLDER=/home/pi/plant-life LIVING_TOKEN=$(openssl rand -hex 24)
mkdir -p $LIFE_FOLDER; echo $LIVING_TOKEN
docker compose -f dockerfiles/living.compose.yml up -d --build
```

Keep the token: the same one is needed at the next start. `LIFE_FOLDER` must belong to user 1000. This stack reads
`dockerfiles/living.settings.json`, not `configs/living.json`: there the voice is off until you turn it on and set `ANTHROPIC_API_KEY`. Its broker takes port 1883, so stop the old one first. To live beside
the old agent, start only this service and point `mqtt` at the old broker.

## Talking

- It is given up to 40 lines of the present talk, at most 6,000 characters, and knows who said what. What happens around it is added,
  but cannot push the talk out.
- A talk is over after an hour of silence (in the dry mode an hour of its own, fast time). If something in it mattered, it becomes one
  memory. Small talk does not. A talk in progress survives a restart.
- It tells people apart only by the name that comes with each message. Without one you are unknown to it, and it brings up nothing
  personal that you told before.

## Games

Ask "let's play a game", "20 questions", "give me a riddle" or "would you rather" ("zullen we een spel doen", "raadsel"). In twenty questions it thinks of something, or you
do ("I'm thinking of something"). Say "I give up" or "stop" at any time. Other talk may come in between; after an hour the game is over
without a word. On Discord everybody in the channel can join in, and a game in a private talk stays there. "What's the score" tells who won how often, and
"forget my score" removes yours. It proposes no games itself, and games in the
channel rest for half an hour after anybody there was in trouble. Limits: section 9p of [MATH](../src/inner_life/MATH.md).

## When it wants quiet

It is not there to be used all the time. Most answers end without a question, and it may let a talk end; that does it no harm, and it
never holds it against you. How much it feels like talking follows from its mood, its trust in you, what still hurts, its want for
company and how much it talked lately. The page says it in a line under "By itself".

A talk of 10 to 15 exchanges is fine. After about 20 in a row its answers get shorter, and after about 35 it says once that it wants to be left alone for a while.
Then it is quiet for some 2 to 3 hours. It still hears, remembers and judges what you say, but gives no answer, which also saves that
call. The page then says "Ian heard you and wants quiet now. It may answer later." If you asked or told something, it wakes when it is
rested, by day, and may come back to it once.

It always answers when you need help, say sorry, want something forgotten, say goodbye, or ask how it is, and it answers your first words after 12 hours.
When Claude cannot read what your words mean, it answers too. An urgent need of its body it tells anyway.

The numbers are in `Settings` in [config.py](../src/inner_life/config.py) under "how much it feels like talking":

| Setting | Means |
|---|---|
| `write_first_chance`, `ask_back_chance`, `carry_on_chance` | how often, when calm and rested, with a stranger |
| `talk_..._weight` | how strongly mood, trust, hurt, company and something due move these |
| `talk_tires_after`, `talk_rest_half_life_hours` | how soon talking tires it, and how soon quiet restores it |
| `short_below`, `words_when_tired` | from when its answers get shorter, and how short |
| `quiet_below`, `enough_below`, `rested_again` | when it asks for quiet, and how rested it is when that ends |

How it works: section 9f of [MATH](../src/inner_life/MATH.md).

## Character

What it lives through shapes it, slowly: one small step each night, noticeable after about three weeks and clear after about three
months. Its resting mood, its trust that trouble passes, and how strongly it feels each need can shift, within fixed limits.
One terrible day hardly counts, and equal days the other way undo any change. The page shows what has changed and
through what, and under "What the last night changed" every step with its reason. Ask "have you changed?" and it gets the same reasons
to answer from. How it works: section 9 of [MATH](../src/inner_life/MATH.md).

A life from before this opens as born, and its file is then brought up to date: older code cannot open it any more. The
daily copies from before stay as they were.

## Costs

Nothing paid is called until `paid.jev.on` or `paid.claude.on` is `true` **and** a key exists: `TYPESAFE_API_KEY` or
`.secrets/jev_key`, `ANTHROPIC_API_KEY` or `.secrets/claude_key`. What people say then leaves the house.

`calls_per_day` counts every request before it is sent, second tries too. The count survives restarts. At the limit,
simple rules judge instead of Jev, and without Claude the plant feels and remembers but says nothing. The page
tells why. It limits calls, not money: also set a limit at the provider.

## Who can reach it

Only this computer, by default. From elsewhere, a tunnel is safest: `ssh -L 8080:127.0.0.1:8080 pi@raspberrypi`.
To serve others, set `http.host` and a token of at least 16 characters in `LIVING_TOKEN` or `.secrets/living_token`;
it does not start without. The connection is not encrypted, so keep it inside a network that you trust.

The broker accepts anyone who can reach port 1883, because the board has no password. A stranger could send false
readings. `MQTT_USERNAME` and `MQTT_PASSWORD` are for a broker that asks this service for them.

## HTTP

Send `Authorization: Bearer <token>` when there is a token. Errors are `{"error": "..."}`.

| Request | Gives |
|---|---|
| `POST /api/talk` with `{"message": "...", "name": "..."}` | the moment with its answer, the name that was used in `who`, or `no_voice` with what to do; `because` holds the reasons; without an answer `silent` is `wants_quiet` or `hurt` if it chose that, and `note` says the first in words; waits while the plant thinks |
| `POST /api/show` with `{"photo": "<base64>", "message": "...", "name": "..."}` | the same, with what it saw in `seen`; at most 5 MB, sent within a minute, words are optional |
| `POST /api/forget` with `{"name": "...", "text": "..."}` | forgets that fact, or 404 |
| `POST /api/water` with `{"name": "..."}` | only with `--home` (`can_water` in `/health`), else 404: the moment in which it was watered; 409 when the soil is wet or it had enough today |
| `GET /api/simulation` | only with `--home` (`can_turn_knobs` in `/health`), else 404: the knobs with their limits and usual values, the last day, and a forecast of two days |
| `POST /api/simulation/forecast` with `{"lamp_lux": 300}` | how the next two days go with these knobs; changes nothing. Knobs that are not named stay as they are |
| `POST /api/simulation` with the same | turns them, and gives the same as `GET` |
| `POST /api/listen` with `{}` | somebody is typing; slows down the dry mode |
| `GET /api/feeling` | present feeling and its causes |
| `GET /api/character` | what life has made of it, through what, and the steps of the last night |
| `GET /api/opinions` | what it thinks of everybody, knows of them and regrets |
| `GET /api/own-mind` | what it thinks by itself, and how that changed |
| `GET /api/trials`, `GET /api/trials/<name>` | every trial with its state; one trial with all its events |
| `GET /api/own-time?limit=20` | what it wants and did by itself, and in `talking` how much it feels like talking |
| `GET /api/room` | how it pictures its room: guesses with reasons, and what people told it |
| `GET /api/body` | needs and facts |
| `GET /api/moments?limit=20`, `GET /api/memories?limit=20` | newest first, at most 100 |
| `GET /api/why?moment=<id>` | why that moment felt as it did |
| `GET /health` | age of the last reading, broker, judge, model, paid calls, copies, memory, last error; without the token only `alive` |

## When something goes wrong

| Happens | Then |
|---|---|
| broker away | tried again within a minute, for ever; the board keeps nothing, so readings of that time are lost |
| board silent | needs become old after 5 minutes and unknown after 30 |
| broken message | refused, counted, shown in the health report; taps wait for the next good one |
| Discord away | tried again within five minutes, for ever; the rest goes on as usual |
| Discord refuses the bot | not tried again before the next start; the health report says what to change |
| disk full or failing | readings of up to a day wait in memory; failing moments are tried less and less often |
| SIGTERM or Ctrl+C | a moment in progress gets 8 seconds, else it never happened |
| `plant-room.json` damaged (`--home`) | kept aside as `.damaged`; the room begins again with what was measured last |
| crash | the life goes on from the last complete moment; taps not stored yet are kept |
| power cut | the same, but the last readings and taps can be lost |
| second start on the same life | refused |

**Put a copy back:** stop the service, move `plant.db`, `plant.db-wal` and `plant.db-shm` away, copy the file from
`backups` to `plant.db`, and start.

The board sends no times, so a wrong clock gives wrong times. On the Pi each start therefore waits until the network has set the clock,
but at most 90 seconds, because the plant also lives without network.

## Measured, and not

On a PC (WSL2, 8 threads), simulated readings every 10 seconds, stand-in for the text model:

| What | Measured |
|---|---|
| memory after 5,091 readings | 72 MB; loading onnxruntime adds about 15 MB, the text model itself was not there to measure |
| storing a reading | 0.3 ms median, 46 ms at most |
| a look at the body | 13 ms median, 125 ms at most |
| life file | 3.3 MB a day, so about 1.2 GB a year, and as much for each copy |

Only the real Pi, broker and board can show: memory and speed there (`memory_mb` and `last_look_ms` in `/health`),
whether Mosquitto and the containers start as written, reconnection of the real board, taps that the board itself misses while it
measures, a real power cut, and wear of the SD card. An SSD is safer.
