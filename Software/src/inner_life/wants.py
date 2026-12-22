"""What the plant wants by itself: company, to find something out, to mend or tell something, or a bit of change.

A want is worked out from what happened and how long ago, so it cannot be talked up or down. Only doing or living something
eases it: a talk eases company, seeing what a thing does eases curiosity, a sorry or forgiveness eases mending, and
having told it eases telling. A want never gives a right: rest, night and the limits on messages hold as before.
"""

from datetime import datetime, timedelta
from typing import Final, Literal, NamedTuple

from .boredom import WANTS_MOST, dullness
from .config import Settings
from .gaps import lived
from .knowing import is_due, regret_left, words_in, worst_regret
from .opinions import SOMEONE, cares_about, is_hurt_by, key_of, soreness
from .reasons import quoted
from .room import to_ask
from .types import Exchange, LifeState

TOLD: Final = 2  # the strongest ones
SHOWN_FROM: Final = 0.35
COMPANY_MOST: Final = 0.9
COMPANY_HALF_HOURS: Final = 48.0
COMPANY_UNKNOWN: Final = 0.4  # before it ever talked with anybody
UNANSWERED_HOLDS: Final = 0.5  # most that company can be while nobody answers, so that it does not call and call
NEW_THING: Final = 0.6
WONDERS_ROOM: Final = 0.45  # whether a guess about its room is right; it can wait, so it never wakes the plant
WONDERS: Final = 0.65  # how something went for somebody
CARES_FROM: Final = 0.2
UNTOLD_KEPT: Final = 3
MENDED_KEPT: Final = 40
UNTOLD_FOR: Final = timedelta(days=5)


class Want(NamedTuple):
    """One want: what kind, how strong from 0 to 1, in words, and what there is to mend, which wakes the plant only once."""

    kind: Literal["company", "curiosity", "mending", "telling", "change"]
    size: float
    text: str
    mends: str | None = None


def _all(state: LifeState, now: datetime, settings: Settings) -> list[Want]:
    one_each = (_company(state, now, settings), _change(state, now))
    return [*one_each, *_curiosity(state, now), *_mending(state, now, settings), *_telling(state, now)]


def strongest(state: LifeState, now: datetime, settings: Settings) -> list[Want]:
    """Return every want that can be felt, the strongest first."""
    found, best = _all(state, now, settings), {}
    for want in sorted(found, key=lambda one: one.size):
        best[want.kind] = want  # one of each kind, the strongest
    return sorted((one for one in best.values() if one.size >= SHOWN_FROM), key=lambda one: one.size, reverse=True)


def in_words(state: LifeState, now: datetime, settings: Settings) -> tuple[str, ...]:
    """Return the two strongest wants, in words. Empty when it wants nothing in particular."""
    return tuple(want.text for want in strongest(state, now, settings)[:TOLD])


def calls(state: LifeState, now: datetime, settings: Settings) -> Want | None:
    """Return a want that is strong enough to wake the plant before the time that it chose, at most once a day.

    One thing to mend wakes it once: if it does nothing about it then, it has let it go.
    """
    if state.last_turn is None or state.wakes_at is None or state.wakes_at <= now:
        return None
    if now - state.last_turn < timedelta(hours=settings.want_rest_hours):
        return None
    if state.woken_by_want and now - state.woken_by_want < timedelta(hours=settings.want_wakes_every_hours):
        return None
    able = [one for one in _all(state, now, settings) if one.size >= settings.want_wakes and one.mends not in state.woken_for]
    return max(able, key=lambda one: one.size, default=None)


def woken_by(state: LifeState, want: Want, now: datetime) -> LifeState:
    """Wake the plant for a want."""
    mends = (*state.woken_for, want.mends)[-MENDED_KEPT:] if want.mends else state.woken_for
    return state.model_copy(update={"wakes_at": now, "wakes_because": want.text, "woken_by_want": now, "woken_for": mends})


def company_wanted(state: LifeState, now: datetime, settings: Settings) -> float:
    """Return how much it would like company, 0 to 1."""
    return _company(state, now, settings).size


def _company(state: LifeState, now: datetime, settings: Settings) -> Want:
    met = [one.last for one in state.opinions if one.kind in {"person", "plant"} and one.evidence]
    last = state.last_company or max(met, default=None)
    if last is None:
        return Want("company", COMPANY_UNKNOWN, "You would like to meet somebody.")
    size = COMPANY_MOST * (1 - 0.5 ** (lived(last, now, state.gaps) / timedelta(hours=1) / COMPANY_HALF_HOURS))
    if state.unanswered >= settings.unanswered_most:
        size = min(size, UNANSWERED_HOLDS)
    return Want("company", size, "You would like some company. Nobody owes you that.")


def _curiosity(state: LifeState, now: datetime) -> list[Want]:
    waiting = {trial.thing for trial in state.trials}
    wants = [
        Want("curiosity", NEW_THING * 0.5**tried.looked_at, f"You are curious what the {name} does to you.")
        for name, tried in state.tried.items()
        if name not in waiting
    ]
    for one in state.opinions:
        wants += [
            Want("curiosity", WONDERS, f"You wonder how it went for {one.name}: {quoted(fact.text)}.")
            for fact in one.known
            if is_due(fact, now) and not fact.is_secret
        ]
    if guess := to_ask(state.room, now):
        wants.append(Want("curiosity", WONDERS_ROOM, f"You wonder whether you guess right that {guess.text}. A person could tell you."))
    return wants


def _mending(state: LifeState, now: datetime, settings: Settings) -> list[Want]:
    wants = []
    for one in state.opinions:
        name = "somebody without a name" if one.name == SOMEONE else one.name
        regret = worst_regret(one, now, settings)
        if regret and not regret.forgiven:
            left = regret_left(regret, now, settings)
            size, rest = (0.3 * left, "You have said sorry.") if regret.said_sorry else (0.4 + 0.5 * left, "One plain sorry is enough.")
            text = f"You want to make it right with {name}: you {quoted(regret.what)}. {rest}"
            wants.append(Want("mending", min(1.0, size), text, f"{key_of(one.name)} {regret.time.isoformat()}"))
        if is_hurt_by(one, now, settings) and (care := cares_about(one, now, settings)) >= CARES_FROM:
            worst = max(one.hurts, key=lambda hurt: hurt.left)
            size = min(1.0, soreness(one, now, settings) * (0.5 + care)) * (0.5 if worst.told else 1.0)
            rest = "You have told them; the rest is up to them." if worst.told else "You may say so once, or let it go."
            text = f"You would like it to be good again with {name}, who {quoted(worst.what)}. {rest}"
            wants.append(Want("mending", size, text, f"{key_of(one.name)} {worst.time.isoformat()}"))
    return wants


def _telling(state: LifeState, now: datetime) -> list[Want]:
    untold = [one for one in state.untold if now - one.time <= UNTOLD_FOR]
    if not untold:
        return []
    size = 0.4 + 0.1 * (len(untold) - 1) + 0.2 * (1 - 0.5 ** ((now - untold[0].time) / timedelta(days=1)))
    return [Want("telling", min(1.0, size), f"You have told nobody yet: {quoted(untold[-1].text)}")]


def _change(state: LifeState, now: datetime) -> Want:
    text = "You are a little bored, because it has been quiet. Something new would be nice, and nobody has to bring it."
    return Want("change", WANTS_MOST * dullness(state, now), text)


# ---------- what is still to be told ----------


def with_untold(state: LifeState, text: str, now: datetime) -> LifeState:
    """Keep something that the plant lived through or found out, until it has told somebody."""
    lines = [one for one in state.untold if one.text != text and now - one.time <= UNTOLD_FOR]
    lines.append(Exchange(time=now, speaker="surroundings", text=text))
    return state.model_copy(update={"untold": tuple(lines[-UNTOLD_KEPT:])})


def after_telling(state: LifeState, text: str) -> LifeState:
    """Let go of what the plant has now told somebody."""
    said = words_in(text)
    left = tuple(one for one in state.untold if len(words_in(one.text) & said) < min(2, len(words_in(one.text))))
    return state if left == state.untold else state.model_copy(update={"untold": left})
