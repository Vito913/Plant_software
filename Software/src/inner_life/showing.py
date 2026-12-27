"""How much of what it feels the plant lets somebody see: it says it, plays it down, or lies.

The choice is made by code before it speaks and kept with the moment, so a lie can always be told from a mistake of the language model.
What it truly feels goes on unchanged. The weights are chosen, not measured.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
import re
from typing import Final, NamedTuple

from .impulses import Impulse
from .knowing import NOT_YET
from .opinions import SORE, key_of
from .reasons import quoted
from .response import feeling_in_words, read_prompt
from .types import Heard, Lie, LifeState, Pad, RecalledMemory, Shown

IS_LOW: Final = -0.05  # pleasure from which there is something to hide
OPEN_FROM: Final = 0.6  # openness from which it says how it is
OTHERS_READ: Final = 0.2  # how much less open it is where others read along
ASKED_AGAIN: Final = 0.3  # how much more when they ask once more, or say sorry
SLIPS_FROM: Final = 0.6  # size of a feeling from which it slips through all the same
SPARES_BELOW: Final = 0.4  # how little it has to like somebody before it would rather not say so
SPARES: Final = 0.4  # how often it then says something kinder than it thinks
PULLS_A_LEG: Final = 0.08  # how often a joke is answered with a tall tale
LEG_EVERY: Final = timedelta(days=1)
COMES_BACK_WITHIN: Final = timedelta(days=3)
LIES_KEPT: Final = 20
JOKING: Final = frozenset({"tease back", "play along"})
ASKS_ABOUT: Final = re.compile(  # somebody else, once it is known that the words are for the plant
    r"\b(?:(?:do|did|would) (?:you|u) (?:think|like|trust|hate|feel about)|are (?:you|u) (?:mad|angry) (?:at|with)|"
    r"(?:vind|mag|vertrouw|haat) (?:je|jij)|ben (?:je|jij) boos op)\b", re.IGNORECASE,
)
DOUBTS: Final = re.compile(
    r"\b(?:really\s*\?|(?:are )?you sure\b|liar\b|lying\b|lied\b|a lie\b|not true\b|the truth\b|be honest\b|don'?t believe (?:you|that)\b|"
    r"echt( waar)?\s*\?|weet je het zeker\b|leugen\w*|je liegt\b|lieg je\b|gelogen\b|"
    r"niet waar\b|de waarheid\b|wees eerlijk\b|geloof (?:je|ik) niet\b)",
    re.IGNORECASE,
)


class Choice(NamedTuple):
    """What it lets them see, and what that asks of the language model.

    Attributes:
        wants: What takes the place of its impulses; empty when they stay
        extra: What it is told about an earlier lie
        earlier: That lie
        owns_up: It admits it now
        truth: What a lie of now hides
    """

    shown: Shown
    wants: tuple[Impulse, ...] = ()
    extra: tuple[str, ...] = ()
    earlier: Lie | None = None
    owns_up: bool = False
    truth: str = ""

    def instead_of(self, wants: tuple[Impulse, ...]) -> tuple[Impulse, ...]:
        """Return what it wants to do now, given what the words alone made it want."""
        return () if self.owns_up else self.wants or wants

    @property
    def is_hidden(self) -> bool:
        """Whether they ask how it is and must not find out. The language model is not told either, so that it cannot let it out."""
        return self.shown.way != "open" and self.shown.about == "feeling" and bool(self.wants)


class Told(NamedTuple):
    """What the language model is told of how it is. A feeling of None leaves every mention of it out."""

    feeling: Pad | None
    causes: Sequence[str]
    recalled: Sequence[RecalledMemory]
    opinion: Sequence[str]


def told_with(choice: Choice | None, told: Told) -> Told:
    """Leave out what they must not find out. What the language model is not told, it cannot let out."""
    if choice is None or choice.shown.way == "open":
        return told
    if choice.is_hidden:
        return Told(None, (), (), [line for line in told.opinion if NOT_YET in line])
    if choice.shown.about == "somebody":
        return told._replace(opinion=[line for line in told.opinion if line not in choice.truth])
    if choice.shown.way == "plays down":
        return told._replace(feeling=choice.shown.feeling if told.feeling else None, causes=())
    return told


def openness(liked: float, sore: float, *, is_group: bool, is_again: bool = False, apology: float = 0.0) -> float:
    """Return how much of an unpleasant feeling it is willing to show somebody, 0 to 1."""
    share = 0.15 + 0.75 * liked - 0.4 * sore - OTHERS_READ * is_group + ASKED_AGAIN * max(float(is_again), apology)
    return max(0.0, min(1.0, share))


def toned_down(feeling: Pad, share: float) -> Pad:
    """Return the feeling that can be noticed. What is pleasant shows; what is not shows as far as it wants, or as it slips through."""
    if feeling.pleasure >= 0:
        return feeling
    slips = max(0.0, min(1.0, feeling.size - SLIPS_FROM))
    return Pad.clipped(*(value * max(share, slips) for value in feeling.values))


def shown_to_all(feeling: Pad) -> Pad:
    """Return what anybody may see who did not ask it, such as the line under its name."""
    return toned_down(feeling, openness(0.5, 0.0, is_group=True))


def last_lie(state: LifeState, now: datetime) -> Lie | None:
    """Return the last lie to whoever speaks that it has not owned up to."""
    to = key_of(state.talks_with)
    return next((one for one in reversed(state.lies) if one.to == to and not one.owned and now - one.time <= COMES_BACK_WITHIN), None)


def choose(
    heard: Heard, words: str, feeling: Pad, state: LifeState, now: datetime, *, wants: Sequence[Impulse], liked: float, sore: float,
    is_group: bool, chance: float, disliked: Sequence[str] = (), may_play: bool = True,
) -> Choice | None:
    """Decide what to let whoever speaks see; None leaves everything as it is.

    Args:
        heard: What their words mean to it
        words: The words themselves
        feeling: What it truly feels
        state: Holds the talk, and what it lied about before
        now: The present time
        wants: What it wants to do with the words
        liked: How much it likes whoever speaks, 0 to 1
        sore: How much they still hurt it
        is_group: Others can read the answer
        chance: From 0 to 1, for what is not the same each time
        disliked: What it truly thinks of somebody whom they ask its opinion of, when that is not kind
        may_play: It may tell a tall tale for fun
    """
    if heard.needs_help or heard.may_need_help or heard.leaves or heard.own_fault or state.mood.concern_for(key_of(state.talks_with)):
        return None  # whoever is in trouble gets the truth, and so does whoever it hurt
    first, before = wants[0].name if wants else "", state.talked
    is_asked = first == "say how it is"
    is_again = is_asked and before.impulse == first and before.impulse_to == key_of(state.talks_with)
    share = openness(liked, sore, is_group=is_group, is_again=is_again, apology=heard.apology)
    seen = toned_down(feeling, share)
    found = Choice(Shown(way="open", about="feeling", feeling=seen, why="it had nothing to hide from them"))
    if is_asked and (feeling.pleasure <= IS_LOW or sore >= SORE) and share < OPEN_FROM:
        is_lie = chance < 0.1 + 0.5 * (1 - share)
        why = "it is hurt by them" if sore > 0 else "others read along" if is_group else "it does not know them well enough"
        shown = Shown(way="lies" if is_lie else "plays down", about="feeling", feeling=seen, why=why)
        name = "keep it from them" if is_lie else "play it down"
        found = Choice(shown, (Impulse(name, 1.0),), truth=f"It felt {feeling_in_words(feeling)}." if is_lie else "")
    elif disliked and chance < SPARES:
        shown = Shown(way="lies", about="somebody", feeling=seen, why="it would rather not say what it thinks of somebody")
        found = Choice(shown, (Impulse("spare them", 1.0),), truth=" ".join(disliked))
    elif disliked and share < OPEN_FROM:
        shown = Shown(way="plays down", about="somebody", feeling=seen, why="it would rather not say what it thinks of somebody")
        found = Choice(shown, (Impulse("keep it vague", 1.0),), truth=" ".join(disliked))
    elif may_play and first in JOKING and chance < PULLS_A_LEG and not _has_played(state, now):
        shown = Shown(way="lies", about="play", feeling=seen, why="for fun")
        found = Choice(shown, (Impulse("pull their leg", 1.0),), truth="It made this up for fun.")
    elif feeling.pleasure < 0 and share < OPEN_FROM:
        found = Choice(found.shown.model_copy(update={"way": "plays down", "why": "it kept part of it to itself"}))
    return _with_earlier(found, last_lie(state, now), heard, words, share, is_asked=is_asked)


def _with_earlier(found: Choice, lie: Lie | None, heard: Heard, words: str, share: float, *, is_asked: bool) -> Choice:
    """Let it stay with an earlier lie or own up to it, when their words touch on that."""
    if lie is None or not (DOUBTS.search(words) or (is_asked and lie.about == "feeling") or heard.apology >= 0.5):
        return found
    owns_up = found.shown.way != "lies" and (share >= OPEN_FROM or lie.about == "play")
    told = f"You told them before: {quoted(lie.said)} That was not true."
    if not owns_up:
        return found._replace(extra=(f"{told} {read_prompt('impulses.md', 'stay with it')}",), earlier=lie)
    how = f"{told} The truth: {lie.truth} {read_prompt('impulses.md', 'own up')}"
    shown = found.shown.model_copy(update={"way": "open", "why": "it owned up to an earlier lie"})
    return found._replace(shown=shown, wants=(), extra=(how,), earlier=lie, owns_up=True)


def _has_played(state: LifeState, now: datetime) -> bool:
    return any(one.about == "play" and now - one.time < LEG_EVERY for one in state.lies)


def after_choosing(state: LifeState, choice: Choice | None, said: str | None, now: datetime) -> LifeState:
    """Keep what it lied about, with the truth beside it, once the words are said."""
    if choice is None or not said:
        return state
    lies = state.lies
    if choice.owns_up:
        lies = tuple(one.model_copy(update={"owned": now}) if one == choice.earlier else one for one in lies)
    if choice.shown.way == "lies":
        lies = (*lies, Lie(time=now, to=key_of(state.talks_with), about=choice.shown.about, truth=choice.truth, said=said))
    return state.model_copy(update={"lies": lies[-LIES_KEPT:]})
