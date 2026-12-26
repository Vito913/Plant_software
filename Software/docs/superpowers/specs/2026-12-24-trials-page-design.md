# Trials on the page: see how the plant was tested

Approved in the talk of 24 December 2026 ("send it").

**Why.** Claude tests the plant by letting made-up friends talk with it for simulated weeks. The result was a text file outside the
repo, so the owner had to ask how a run went. The owner wants to see the runs, and so judge whether it sounds natural and has
good reasons for its views. (That reason is our reading; the owner did not correct it.)

**Goals.** Every trial is on the page while it runs and after it. The page is easier to use: three tabs instead of one long page.

**Not goals.** Starting a trial from the page. Trials on the Pi. Any change to Discord. Changing how the plant feels or answers.

**It has failed if** a trial reaches the real life or its memory, looking at trials costs money, or a run that died looks as if it still runs.

**Approaches.**
1. Show the text files as they are: quick, but no filters, no comparing, and each script writes them differently.
2. One recorded form for every trial, one command that runs them, and a tab that reads it: chosen.
3. Give each trial a whole living service of its own: shows everything, but is heavy, and past runs could not be read without starting them.

**What the owner sees.**
- Tabs **Talk** (chat, how it feels now), **Its mind** (all other cards), **Trials**. The tab is in the address, so a reload keeps it.
- Trials: a list, newest first, with name, state (running, finished, stopped), day and calls used. A running one updates by itself.
- An opened trial, by day: each message and answer, what drove the answer, which of its notes it used, and what it did by itself that night: views
  formed, changed, dropped or refused, with the reason. At the end, its notes.
- Two trials of the same script can be put side by side, message by message.

**Rules.**
- A trial is a folder in `~/plant-trials` (a setting): what it is, then one line for each event, added as it happens.
- "Running" is known from a lock that the running process holds, so a crash or a stop shows as stopped.
- The command refuses to call a paid model without `--paid`, always has a limit on calls, and goes on after the last whole day when it was stopped.
- The page only reads trials, behind the same token as everything else. A broken trial shows as broken and hides no other.
- The two runs of 24 December are copied into the new form. The originals are not changed.

**Our calls, not asked.** A way to open only the trials, without a life, because opening the page otherwise starts a life that can make paid
calls. The command uses `src/` alone, not the fakes of the tests. Names and layout of the files are left to the builder.

**Built apart.** Branch `trials-page`, on a snapshot of the unfinished `feelings-as-impulses`, because another session works there. The
snapshot commit has to be replaced by the real commits of that branch before this is merged.
