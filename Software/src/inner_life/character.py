"""How months of life slowly shape the plant: its resting mood, its trust that help comes, and what it feels strongly.

Once a night the day that ended teaches one small step, however good or terrible it was. A day that teaches nothing about
a part lets it fade back towards what the plant was born with. Every part is kept as the sum of what each kind of day did
to it, so the plant can always tell why it is as it is.

Three things keep this from running away:
- The day counts as its distance from the present resting mood, so a low resting mood cannot make itself lower. What is
  left of the day before does not make a day bad, so one terrible day counts once.
- Trust and sensitivity learn from what happened to the needs, never from how that felt.
- Every goal lies within the limits, so no step can pass them, and equal days in the other direction undo any step.

What is normal for the plant is not here: `body` lets a change that comes back every day at the same hour fade as news.
Formulas and reasons: MATH.md.
"""

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
import math
import re
from typing import Final, NamedTuple

from .config import Settings
from .mood import CLEARLY_UNMET, NEED_MET, apart_from_concern, faded
from .reasons import pull_of_words
from .talk import is_moving
from .types import (
    BodyState,
    Character,
    CharacterStep,
    EventKind,
    Exchange,
    Influence,
    Judgement,
    Moment,
    Need,
    NeedState,
    Pad,
    Part,
    Situation,
    Traits,
)

type Key = tuple[Part, Need | None]

RESTING: Final[tuple[Part, ...]] = ("pleasure", "arousal", "dominance")
SAMPLES: Final = 24  # looks at the feeling of a day, one an hour
FULL_NEGLECT_DAYS: Final = 21  # days in a row that ended unmet, from which each counts fully against trust
LATE_HELP: Final = 0.75  # what help counts for that came very late; at once counts 1
HELP_HALF_HOURS: Final = 24.0
LONG: Final = 12.0  # hours unmet that count as a full hardship
HARMFUL: Final = 0.25  # hardship from which a day makes the plant more sensitive; below it, less
KIND_OR_NOT: Final = 0.2  # effect of the strongest words of a day, from which it says something about people
TINY: Final = 1e-6  # smaller shifts are forgotten
TOLD: Final[tuple[tuple[float, str], ...]] = ((0.7, "much "), (0.35, "clearly "), (0.1, "a little "))  # share of the limit
REASONS_TOLD: Final = 2
WORTH_TELLING: Final = 0.25  # of what the main reason did; smaller ones are not told

UNTAUGHT: Final = "Nothing that day was about it, so it moved back towards how it began."
UNSEEN: Final = "Nothing is known of that time, so it moved back towards how it began."
_LACKS: Final[dict[Need, str]] = {
    Need.WATER: "water was not right",
    Need.WARMTH: "the warmth was not right",
    Need.AIR_MOISTURE: "the air was not right",
    Need.LIGHT: "the light was not right",
    Need.REST: "the night was not dark",
    Need.CALM: "it was moved about",
}
_ABOUT: Final[dict[Need, str]] = {
    Need.WATER: "water",
    Need.WARMTH: "warmth",
    Need.AIR_MOISTURE: "the air",
    Need.LIGHT: "light",
    Need.REST: "light at night",
    Need.CALM: "being moved",
}
# What a part has become: above and below what it was born with
_BECAME: Final[dict[Part, tuple[str, str]]] = {
    "pleasure": ("The resting mood is {}more pleasant", "The resting mood is {}less pleasant"),
    "arousal": ("The resting mood is {}more stirred", "The resting mood is {}quieter"),
    "dominance": ("The resting mood is {}surer of itself", "The resting mood is {}less sure of itself"),
    "trust": ("Trust that trouble with {need} passes is {}greater", "Trust that trouble with {need} passes is {}smaller"),
    "openness": ("Trust in people it does not know yet is {}greater", "Trust in people it does not know yet is {}smaller"),
    "sensitivity": ("Trouble with {need} is felt {}more strongly", "Trouble with {need} is felt {}less strongly"),
}

# A person who asks how the plant has changed or what it is like. "The weather has changed" does not
_ASKS: Final = re.compile(
    r"\b(?:have|has|did|do|are|were) (?:you|your \w+)\b.{0,30}\b(?:chang\w*|different|become|trust\w*)\b"
    r"|\bhow (?:have )?(?:you|your \w+)\b.{0,20}\bchang\w*"
    r"|\bwhat (?:has |have )?(?:changed|shaped|made) (?:in |about )?you\b"
    r"|\bwhat are you like\b|\b(?:what|which) (?:kind|sort) of \w+ (?:are|have) you\b|\bwho (?:are|have) you become\b"
    r"|\byour (?:character|personality|temperament)\b"
    r"|\b(?:ben|bent|was) (?:je|jij)\b.{0,30}\b(?:veranderd|anders|geworden)\b|\b(?:je|jij) (?:\w+ )?veranderd\b"
    r"|\bvertrouw (?:je|jij)\b|\bwat voor \w+ ben (?:je|jij)\b|\b(?:je|jouw) (?:karakter|persoonlijkheid|aard)\b",
    re.IGNORECASE,
)
_GOES_ON: Final = re.compile(
    r"^\W*(?:and |but |so |en |maar |dus )?(?:why|how|what|since|in what|really|hoe|hoezo|waarom|waardoor|wat|sinds|echt)\b",
    re.IGNORECASE,
)
_SHORT: Final = 6  # words of a question that can still be about the one before


class _Lesson(NamedTuple):
    """What a day teaches about one part: where to, seen from birth, how clearly, and why."""

    goal: float
    weight: float
    reason: str


class _NeedDay(NamedTuple):
    """How one need fared in a day."""

    is_met: bool  # at the end
    lack: float  # largest, 1 from half unmet on
    hours: float  # longest time unmet
    was_met_again: bool
    is_named: bool  # something happened to it, harmful or not

    @property
    def hardship(self) -> float:
        return self.lack * min(1.0, self.hours / LONG)


# ---------- what character comes down to ----------


def traits_of(character: Character, settings: Settings) -> Traits:
    """Add up the influences. `settings` are those that the plant was born with."""
    shifts = _shifts(character)
    rest = Pad.clipped(*(
        born + _limited(shifts.get((part, None), 0.0), settings.resting_limit)
        for part, born in zip(RESTING, settings.temperament.values, strict=True)
    ))
    trust, sensitivity = {}, {}
    for (part, need), shift in shifts.items():
        if part == "trust" and need:
            trust[need] = max(0.0, min(1.0, settings.trust_born + shift))
        elif part == "sensitivity" and need:
            sensitivity[need] = 1 + _limited(shift, settings.sensitivity_limit)
    met = shifts.get(("openness", None))
    openness = None if met is None else max(0.0, min(1.0, settings.openness + _limited(met, settings.openness_limit)))
    return Traits(rest=rest, trust=trust, sensitivity=sensitivity, openness=openness)


def settled(settings: Settings, character: Character) -> Settings:
    """Return the settings with the resting mood of this character as the temperament, to which feelings fade."""
    if not character.influences:
        return settings
    traits = traits_of(character, settings)
    openness = settings.openness if traits.openness is None else traits.openness
    return settings.model_copy(update={"temperament": traits.rest, "openness": openness})


def trusting(judgement: Judgement, body: BodyState | None, traits: Traits, settings: Settings) -> Judgement:
    """Let trust colour the relief that is expected for the worst unmet need. Nothing else of the judgement changes."""
    unmet = [state for state in _known(body) if (state.comfort or 0.0) < NEED_MET]
    if not unmet:
        return judgement
    born = settings.trust_born
    shift = traits.trust.get(min(unmet, key=lambda state: state.comfort or 0.0).need, born) - born
    if not shift:
        return judgement
    counted_on = judgement.relief + settings.trust_reach * shift / (1 - born if shift > 0 else born)
    return judgement.model_copy(update={"relief": max(0.0, min(1.0, counted_on))})


def is_well(body: BodyState | None) -> bool:
    """Tell whether every need that is known is met, and at least one is known."""
    known = _known(body)
    return bool(known) and all((state.comfort or 0.0) >= NEED_MET for state in known)


# ---------- a night ----------


def after_night(
    character: Character,
    day: Sequence[Moment],
    now: datetime,
    settings: Settings,
    *,
    nights: int = 1,
) -> tuple[Character, tuple[CharacterStep, ...]]:
    """Take one step for the day that ended, and one for every night that was missed before it.

    Args:
        character: Character before this night
        day: Moments since the last night, at most a day back, oldest first
        now: The present
        settings: Those that the plant was born with
        nights: Nights since the last step; more than 1 when the plant was not awake for a while

    Returns:
        The new character, and every change with its reason
    """
    kept = {(one.part, one.need, one.reason): one for one in character.influences}
    steps = []
    if nights > 1:
        before = _shifts(character)
        kept = _faded_back(kept, nights - 1, settings)
        steps += _steps(before, kept.values(), dict.fromkeys(before, UNSEEN), settings, nights=nights - 1)

    needs = {need: one for need in Need if (one := _need_day(need, day))}
    unmet_days = character.unmet_days
    lessons = {
        **_of_mood(day, needs, now, settled(settings, character), settings),
        **_of_people(day, settings),
        **{("trust", need): lesson for need, one in needs.items() if (lesson := _of_help(need, one, unmet_days.get(need, 0), settings))},
        **{("sensitivity", need): lesson for need, one in needs.items() if (lesson := _of_hardship(need, one, settings))},
    }
    before = _shifts_of(kept.values())
    after: dict[tuple[Part, Need | None, str], Influence] = {}
    for key, one in kept.items():
        lesson = lessons.get(key[:2])
        left = 1 - _share(key[0], settings) * lesson.weight if lesson else 0.5 ** (1 / settings.character_half_life_days)
        after[key] = one.model_copy(update={"shift": one.shift * left})
    for (part, need), (goal, weight, reason) in lessons.items():
        key = (part, need, reason)
        old = after.get(key) or Influence(part=part, need=need, reason=reason, shift=0.0, nights=1, first=now, last=now)
        update = {"shift": old.shift + _share(part, settings) * weight * goal, "nights": old.nights + (key in after), "last": now}
        after[key] = old.model_copy(update=update)
    reasons = dict.fromkeys(before, UNTAUGHT) | {key: lesson.reason for key, lesson in lessons.items()}
    steps += _steps(before, after.values(), reasons, settings)
    influences = tuple(one for one in after.values() if abs(one.shift) >= TINY)
    still = {need: days for need, days in unmet_days.items() if need not in needs}  # not known today, so nothing has ended
    still |= {need: unmet_days.get(need, 0) + 1 for need, one in needs.items() if not one.is_met}
    return Character(influences=influences, unmet_days=still), tuple(steps)


def _faded_back(kept: dict, nights: int, settings: Settings) -> dict:
    left = 0.5 ** (nights / settings.character_half_life_days)
    return {key: one.model_copy(update={"shift": one.shift * left}) for key, one in kept.items()}


def _steps(
    before: dict[Key, float],
    after: Iterable[Influence],
    reasons: dict[Key, str],
    settings: Settings,
    *,
    nights: int = 1,
) -> list[CharacterStep]:
    now = _shifts_of(after)
    return [
        CharacterStep(
            part=key[0],
            need=key[1],
            old=_born(key[0], settings) + before.get(key, 0.0),
            new=_born(key[0], settings) + now[key],
            reason=reasons[key],
            nights=nights,
        )
        for key in now
        if abs(now[key] - before.get(key, 0.0)) >= TINY
    ]


def _of_mood(
    day: Sequence[Moment],
    needs: dict[Need, _NeedDay],
    now: datetime,
    present: Settings,
    born: Settings,
) -> dict[Key, _Lesson]:
    """Teach the resting mood how the whole day felt. A day that nobody could feel teaches nothing, a part of one less."""
    lived = min(1.0, (now - day[0].time) / timedelta(days=1)) if day else 0.0
    if not lived or not any(one.appraisal and (_known(one.situation.body) or one.situation.event.message is not None) for one in day):
        return {}
    away = _whole_day(day, now, present)
    reason = _kind_of_day(away[0], day, needs)
    return {(part, None): _Lesson(_limited(value, born.resting_limit), lived, reason) for part, value in zip(RESTING, away, strict=True)}


def _of_people(day: Sequence[Moment], settings: Settings) -> dict[Key, _Lesson]:
    """Teach how far strangers can be trusted: a day by its strongest words, and a day without people teaches nothing."""
    effects = [one.heard.effect for one in day if one.heard]
    most = max(effects, key=abs, default=0.0)
    if abs(most) < KIND_OR_NOT:
        return {}
    reason = "days in which people were kind to it" if most > 0 else "days in which people were unkind to it"
    return {("openness", None): _Lesson(math.copysign(settings.openness_limit, most), abs(most), reason)}


def _whole_day(day: Sequence[Moment], now: datetime, settings: Settings) -> list[float]:
    """Return how far a whole day felt from the resting mood, by the hours that lasted and not by the number of moments.

    What was left from the day before must not make a day good or bad: the mood after one terrible day would count as a
    second one. So where a day brought nothing, or went the other way than it felt, what it brought itself counts instead.
    """
    start = day[0].time
    # The first of several moments is that of the night before, which counted its event already. A single one is new itself
    untouched = day[0].mood_before if len(day) == 1 else day[0].mood_after
    distances, brought, place = [], [], 0
    for sample in range(SAMPLES):
        time = start + (now - start) * ((sample + 0.5) / SAMPLES)
        while place + 1 < len(day) and day[place + 1].time <= time:
            place += 1
        felt = apart_from_concern(faded(day[place].mood_after, time, settings)).values
        left = apart_from_concern(faded(untouched, time, settings)).values  # if nothing had happened since
        distances.append([value - rest for value, rest in zip(felt, settings.temperament.values, strict=True)])
        brought.append([value - rest for value, rest in zip(felt, left, strict=True)])
    means = ([sum(axis) / SAMPLES for axis in zip(*rows, strict=True)] for rows in (distances, brought))
    return [distance if distance * own > 0 else own for distance, own in zip(*means, strict=True)]


def _kind_of_day(pleasure: float, day: Sequence[Moment], needs: dict[Need, _NeedDay]) -> str:
    """Name what explains best on which side of the resting mood a day was."""
    worst = max(needs, key=lambda need: needs[need].hardship, default=None)
    hardship = needs[worst].hardship if worst else 0.0
    pulls = (pull_of_words(one.judgement, one.appraisal) for one in day if one.situation.event.message is not None)
    words = [pull for pull in pulls if is_moving(pull)]
    if pleasure < 0:
        hurt = -min(words, default=0.0)
        if worst and hardship >= max(HARMFUL, hurt):
            return f"days in which {_LACKS[worst]}"
        return "days in which words of a person hurt" if hurt > 0 else "days that felt less good without one clear cause"
    if max(words, default=0.0) > 0:
        return "days in which a person said something kind"
    if hardship >= HARMFUL:
        return "days that were hard, but better than it was used to"
    return "days in which it had what it needed" if needs else "days that felt good"


def _of_help(need: Need, day: _NeedDay, unmet_days: int, settings: Settings) -> _Lesson | None:
    """Teach trust: a need that is met again raises it, days that end unmet lower it, more the more of them there were.

    `unmet_days` counts those in a row up to the day before.
    """
    if not day.is_met:
        weight = day.lack * min(1.0, (unmet_days + 1) / FULL_NEGLECT_DAYS)
        return _Lesson(-settings.trust_born, weight, f"days that ended while {_LACKS[need]}")
    if not day.was_met_again and not unmet_days:
        return None
    waited = max(day.hours, 24.0 * unmet_days)
    lack = day.lack or 1.0  # met again before the first look of the day: how bad it was is not known any more
    weight = lack * (LATE_HELP + (1 - LATE_HELP) * 0.5 ** (waited / HELP_HALF_HOURS))
    return _Lesson(1 - settings.trust_born, weight, f"relief that came after {_LACKS[need]}")


def _of_hardship(need: Need, day: _NeedDay, settings: Settings) -> _Lesson | None:
    """Teach sensitivity: a long or severe lack raises it, the same thing without harm lowers it."""
    if day.hardship >= HARMFUL:
        return _Lesson(settings.sensitivity_limit, day.hardship, f"days in which {_LACKS[need]} for long")
    if not day.is_named:
        return None
    return _Lesson(-settings.sensitivity_limit, 1 - day.hardship / HARMFUL, f"days in which {_LACKS[need]}, but it did no harm")


def _need_day(need: Need, day: Sequence[Moment]) -> _NeedDay | None:
    """Return how a need fared, None when nothing certain is known about it that day."""
    seen = [(one, state) for one in day for state in _known(one.situation.body) if state.need == need]
    if not seen:
        return None
    lack = hours = 0.0
    was_met_again = is_named = False
    before: tuple[Moment, NeedState] | None = None
    for moment, state in seen:
        event = moment.situation.event
        is_named |= need in event.needs and event.kind in {EventKind.TOUCHED, EventKind.SUDDEN_CHANGE}
        if (state.comfort or 0.0) < NEED_MET:
            is_named = True
            lack = max(lack, min(1.0, (1 - (state.comfort or 0.0)) / (1 - CLEARLY_UNMET)))
            hours = max(hours, state.unmet_hours)
        elif before and (before[1].comfort or 0.0) < NEED_MET:
            was_met_again = True
            hours = max(hours, before[1].unmet_hours + (moment.time - before[0].time) / timedelta(hours=1))
        before = (moment, state)
    return _NeedDay((seen[-1][1].comfort or 0.0) >= NEED_MET, lack, hours, was_met_again, is_named)


# ---------- telling it ----------


def is_asked(situation: Situation, talk: Sequence[Exchange]) -> bool:
    """Tell whether a person asks how the plant has changed or what it is like, also with a short "why?" after that."""
    message = situation.event.message
    if message is None:
        return False
    if _ASKS.search(message):
        return True
    if len(message.split()) > _SHORT or not _GOES_ON.match(message):
        return False
    before = next((line.text for line in reversed(talk) if line.speaker == "person"), "")
    return bool(_ASKS.search(before))


def changes(character: Character, settings: Settings) -> tuple[str, ...]:
    """Say in neutral sentences what has clearly changed since the start and through what, the largest change first."""
    shares = {key: shift / _limit(key[0], settings) if _limit(key[0], settings) else 0.0 for key, shift in _shifts(character).items()}
    told = sorted((key for key, share in shares.items() if abs(share) >= TOLD[-1][0]), key=lambda key: -abs(shares[key]))
    return tuple(_change_in_words(key, shares[key], character) for key in told)


def rest_in_words(character: Character, settings: Settings) -> tuple[str, float] | None:
    """Say how the resting mood has shifted to the pleasant or unpleasant side, with the shift; None when it hardly has."""
    shift = _shifts(character).get(("pleasure", None), 0.0)
    share = shift / settings.resting_limit if settings.resting_limit else 0.0
    return (_change_in_words(("pleasure", None), share, character), shift) if abs(share) >= TOLD[-1][0] else None


def _change_in_words(key: Key, share: float, character: Character) -> str:
    part, need = key
    degree = next(words for least, words in TOLD if abs(share) >= least)
    became = _BECAME[part][share < 0].format(degree, need=_ABOUT[need] if need else "")
    causes = [one for one in character.influences if (one.part, one.need) == key and one.shift * share > 0]
    most = max(abs(one.shift) for one in causes)
    causes = sorted((one for one in causes if abs(one.shift) >= WORTH_TELLING * most), key=lambda one: -abs(one.shift))
    through = " and ".join(f"{one.reason} ({_lasted(one)})" for one in causes[:REASONS_TOLD])
    return f"{became} than at the start, through {through}."


def _lasted(one: Influence) -> str:
    if one.nights == 1:
        return "one day"
    days = round((one.last - one.first) / timedelta(days=1)) + 1
    return f"{one.nights} days in a row" if one.nights >= days else f"{one.nights} of {days} days"


# ---------- small helpers ----------


def _known(body: BodyState | None) -> list[NeedState]:
    return [state for state in body.needs if state.reliable and state.comfort is not None] if body else []


def _shifts(character: Character) -> dict[Key, float]:
    return _shifts_of(character.influences)


def _shifts_of(influences: Iterable[Influence]) -> dict[Key, float]:
    total: dict[Key, float] = {}
    for one in influences:
        total[one.part, one.need] = total.get((one.part, one.need), 0.0) + one.shift
    return total


def _born(part: Part, settings: Settings) -> float:
    if part == "trust":
        return settings.trust_born
    if part == "openness":
        return settings.openness
    return 1.0 if part == "sensitivity" else float(getattr(settings.temperament, part))


def _share(part: Part, settings: Settings) -> float:
    return settings.resting_share if part in RESTING else settings.character_share


def _limit(part: Part, settings: Settings) -> float:
    if part == "trust":
        return min(settings.trust_born, 1 - settings.trust_born)
    if part == "openness":
        return settings.openness_limit
    return settings.sensitivity_limit if part == "sensitivity" else settings.resting_limit


def _limited(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))
