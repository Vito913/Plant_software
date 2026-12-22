"""How the plant pictures the room it lives in: guesses from its own senses, never from a photo and never by a model.

Once a day the day that ended becomes a `RoomDay`, see `room_day.py`, and the guesses are worked out anew from the last
days. A guess needs the same thing on several days, fades when it stops, and goes when the days contradict it. What a
person says about a guess counts as far as they are believed. What they tell instead is kept as told, not as sensed.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import date, datetime, timedelta
from itertools import pairwise
import re
from statistics import mean, median, stdev
from typing import Final, Literal, NamedTuple, Protocol
from zoneinfo import ZoneInfo

from .config import Settings
from .knowing import JUST_SAID
from .opinions import SOMEONE, beside_stranger, key_of, trust_in
from .reasons import ago, quoted
from .room_day import DayHistory, begins, day_at, look_back, uses_in
from .types import Heard, Opinion, OwnTurn, RoomAnswer, RoomDay, RoomGuess, RoomPicture, RoomTold, RoomTopic

DAYS_KEPT: Final = 35
LOOKS_BACK: Final = 14  # days that a life without any picture starts with, and most that are made up for after a silence
TURNS_READ: Final = 400  # of its own time, for what it changed itself
SETTLES: Final = timedelta(minutes=10)  # after a day, for readings that come late

HALF_LIFE: Final = 14.0  # days in which the weight of a day halves
RARE_HALF_LIFE: Final = 21.0  # the same for what happens only now and then
TOLD_OF: Final = 14  # days of which a reason tells
SHOWN_FROM: Final = 0.5  # sureness from which a guess is made
FAIRLY_SURE: Final = 0.8
THINKS: Final = 0.62
KEPT_FROM: Final = 0.35  # below this it is dropped
SENSED_MOST: Final = 0.93  # its senses alone never make it quite sure
SURE: Final = 0.98
CONTRADICTED: Final = 4  # days in a row against a guess, after which everything before counts no more
CLOCK_NEAR: Final = 60  # minutes around the usual time
AT_FIXED_TIME: Final = 0.7  # share of the days that has to be that near

# From how many days each guess can come
SUN_DAYS: Final = 5
SUN_SIDE: Final = 0.15  # a day whose halves differ less tells nothing of the sun
SUN_MEAN: Final = 0.12  # the least that the days differ on average
SUN_CLEAR: Final = 4.0  # how many times its own uncertainty the mean difference has to be
LAMP_DAYS: Final = 4
SEEN_BESIDE: Final = 6.0  # a lamp is lost in light this many times its own
LIGHT_DAYS: Final = 7
BRIGHT: Final = 3000.0  # lux in the middle of a good day
DIM: Final = 250.0
LONG_DAY: Final = 600.0  # minutes of daylight, below which every room is dim
NIGHT_DAYS: Final = 5
COOLER: Final = 1.5  # degrees
HEAT_DAYS: Final = 5
AIRED_DAYS: Final = 3
WATER_DAYS: Final = 3
TOUCH_DAYS: Final = 8
STILL_DAYS: Final = 14

# What people say about it
BELIEVED: Final = 0.45  # from which their word settles a guess
SETTLED_FOR: Final = timedelta(days=180)
DOUBTED_FOR: Final = timedelta(days=60)  # after the word of somebody it hardly knows
ANSWERS_KEPT: Final = 12
TOLD_KEPT: Final = 6
ASKS_AGAIN: Final = timedelta(days=30)  # about the same guess
ASKS_EVERY: Final = timedelta(days=4)  # about any
ANSWERED_WITHIN: Final = timedelta(days=1)
ASKED_UNTIL: Final = 0.9  # it does not ask about what it is sure of
SHOWN_MOST: Final = 5  # guesses in one prompt

type Sureness = Literal["sure", "fairly sure", "thinks so", "has a feeling"]
_YOU: Final[dict[Sureness, str]] = {
    "sure": "You are sure", "fairly sure": "You are fairly sure", "thinks so": "You think", "has a feeling": "You have a feeling",
}
NUMBERS: Final = (
    "no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
)
ABOUT: Final = re.compile(
    r"\b(?:rooms?|windows?|lamps?|lights?|lit|curtains?|blinds?|sunn?y?|sunlight|sunshine|daylight|heating|heater|radiator|surroundings|"
    r"around you|(?:where|how) (?:do|are) you (?:live|living|stand|standing)|where are you|what (?:do|can) you see|can you see|"
    r"your (?:place|spot|home)|look(?:s)? like (?:there|here|where)|"
    r"kamer|raam|ramen|venster|lampen?|licht|gordijn(?:en)?|zon|zonlicht|zonnig|verwarming|omgeving|om je heen|"
    r"waar (?:woon|sta|ben) je|wat zie je|je plek)\b",
    re.IGNORECASE,
)
# Words with which its own question can be about a guess
_NAMES: Final[dict[RoomTopic, str]] = {
    "sun": r"window|sun\w*|faces?|facing|east|west|raam|zon\w*|oost\w*|west\w*",
    "light": r"bright|dim|dark|light|spot|licht|donker|plek",
    "early lamp": r"lamps?|lights?|licht\w*",
    "late lamp": r"lamps?|lights?|licht\w*",
    "nights": r"nights?|cooler|colder|nacht\w*|koeler|kouder",
    "heating": r"heat\w*|radiator|warm\w*|verwarming",
    "airing": r"air\w*|window|open\w*|raam|lucht\w*",
    "watering": r"water\w*|giet\w*",
    "touches": r"busy|touch\w*|bump\w*|people|druk|aangeraakt",
}


class RoomHistory(DayHistory, Protocol):
    """The part of a stored life that is needed here."""

    def turns(self, limit: int) -> list[OwnTurn]:
        """Return the last turns of its own, oldest first."""
        ...


class _Found(NamedTuple):
    """What the days say on one topic. `votes` holds each day that could tell, True when it supports the guess."""

    value: str
    text: str
    sureness: float
    reasons: tuple[str, ...]
    last: date


# ---------- once a day ----------


def _next_day(room: RoomPicture, now: datetime, zone: ZoneInfo) -> tuple[date, date]:
    """Return the first day that was not looked at yet, and the one that goes on now."""
    today = day_at(now - SETTLES, zone)
    earliest = today - timedelta(days=LOOKS_BACK)
    return max(room.until or earliest, earliest), today


def without_day(room: RoomPicture, now: datetime, zone: ZoneInfo) -> RoomPicture:
    """Pass over the next day."""
    return room.model_copy(update={"until": _next_day(room, now, zone)[0] + timedelta(days=1)})


def with_day_that_ended(room: RoomPicture, now: datetime, history: RoomHistory, zone: ZoneInfo) -> RoomPicture:
    """Take in one day that has ended, if there is one; else return the same picture. Costs one day of readings at most."""
    day, today = _next_day(room, now, zone)
    if day > today:
        # The clock was set back: what is still to come again must not count twice
        since = {topic: min(first, today) for topic, first in room.since.items()}
        return room.model_copy(update={"until": today, "days": tuple(one for one in room.days if one.day < today), "since": since})
    if day == today:
        return room
    after = begins(day + timedelta(days=1), zone)
    turns = history.turns(TURNS_READ)
    start = begins(day, zone)
    seen = None
    if len(turns) < TURNS_READ or turns[0].time <= start:  # else it cannot know what it did itself that day
        uses = [one for one in uses_in(turns) if start <= one.time < after]
        seen = look_back(day, history, zone, uses, room.left_so, room.days)
    days = room.days if seen is None or seen.day is None else (*room.days, seen.day)
    kept = tuple(one for one in days if (day - one.day).days < DAYS_KEPT)
    update = {"days": kept, "until": day + timedelta(days=1), "left_so": seen.left_so if seen else room.left_so}
    return worked_out(room.model_copy(update=update), after)


def worked_out(room: RoomPicture, now: datetime) -> RoomPicture:
    """Work out every guess from the days that are kept and from what people said."""
    today = room.until - timedelta(days=1) if room.until else now.date()
    since, answers = dict(room.since), list(room.answers)
    guesses = []
    for topic, rule in _RULES.items():
        old = next((one for one in room.guesses if one.topic == topic), None)
        days = [one for one in room.days if topic not in since or one.day >= since[topic]]
        if old and (turned := _turned(old, days)):
            since[topic] = turned
            days = [one for one in days if one.day >= turned]
            answers = [one for one in answers if one.topic != topic or not one.is_right]  # they were right about how it was
            old = None
        found = rule(days, today)
        if guess := _held(topic, found, old, answers, now, today):
            guesses.append(guess)
        elif old:
            since[topic] = old.last.date()  # what was let go begins anew, or days long past would hold back what comes instead
    ranked = tuple(sorted(guesses, key=lambda one: one.sureness, reverse=True))
    return room.model_copy(update={"guesses": ranked, "since": since, "answers": tuple(answers)})


def _held(
    topic: RoomTopic, found: _Found | None, old: RoomGuess | None, answers: Iterable[RoomAnswer], now: datetime, today: date,
) -> RoomGuess | None:
    """Weigh what the days say with what people said, and with what it held before."""
    value = found.value if found else old.value if old else ""
    said = [one for one in answers if one.topic == topic and one.value == value]
    believed = [one for one in said if one.weight >= BELIEVED and now - one.time < SETTLED_FOR]
    settled = max(believed, key=lambda one: one.time, default=None)
    if settled and not settled.is_right:
        return None
    is_same = old is not None and old.value == value
    if found is None and not (settled and is_same):
        return None
    sureness = found.sureness if found else 0.0
    for one in said:
        if one.weight < BELIEVED and now - one.time < DOUBTED_FOR:
            sureness = min(0.9, sureness + one.weight * (1 - sureness)) if one.is_right else sureness * (1 - one.weight)
    if settled:
        sureness = SURE
    if sureness < (KEPT_FROM if is_same else SHOWN_FROM):
        return None
    before = old if old is not None and is_same else None
    if found is None:
        return before.model_copy(update={"sureness": sureness, "confirmed_by": settled.by if settled else None}) if before else None
    return RoomGuess(
        topic=topic,
        value=value,
        text=found.text,
        sureness=round(min(SURE if settled else SENSED_MOST, sureness), 3),
        reasons=found.reasons,
        first=before.first if before else now,
        last=now - timedelta(days=(today - found.last).days),
        asked=before.asked if before else None,
        confirmed_by=settled.by if settled else None,
    )


def _turned(old: RoomGuess, days: Sequence[RoomDay]) -> date | None:
    """Return the first of the last days that all contradict a guess, None when they do not."""
    against = _AGAINST.get(old.topic)
    if against is None:
        return None
    votes = [(one.day, vote) for one in days if (vote := against(one, days, old)) is not None][-CONTRADICTED:]
    return votes[0][0] if len(votes) == CONTRADICTED and all(vote for _, vote in votes) else None


# ---------- what each topic needs ----------


def _weight(day: date, today: date, half_life: float = HALF_LIFE) -> float:
    return 0.5 ** (max(0, (today - day).days) / half_life)


def _share(votes: Sequence[tuple[date, bool]], today: date, doubt: float = 3.0) -> float:
    """Return how sure the days that could tell make it. `doubt` counts as so many days against it, so a few days are not enough."""
    good = sum(_weight(day, today) for day, is_so in votes if is_so)
    return good / (sum(_weight(day, today) for day, _ in votes) + doubt)


def _lately(votes: Sequence[tuple[date, bool]], today: date, what: str) -> str:
    """Tell on how many of the last days something was so."""
    near = [is_so for day, is_so in votes if (today - day).days < TOLD_OF]
    if not near:
        return f"lately nothing could be sensed of it, but before that {what}"
    good, of = sum(near), len(near)
    count = "each" if good == of else NUMBERS[good]
    first = min(day for day, _ in votes if (today - day).days < TOLD_OF)
    could_tell = "" if of == (today - first).days + 1 else " that could tell"  # nights in between with no readings, or clouds
    return f"on the last day {what}" if of == 1 else f"on {count} of the last {NUMBERS[of]} days{could_tell} {what}"


def _sun(days: Sequence[RoomDay], today: date) -> _Found | None:
    sides = [(one.day, one.side) for one in days if one.side is not None]
    clear = [(day, side) for day, side in sides if abs(side) >= SUN_SIDE]
    if len(sides) < SUN_DAYS + 1 or not clear:
        return None
    middle = sum(side * _weight(day, today) for day, side in sides) / sum(_weight(day, today) for day, _ in sides)
    votes = [(day, (side > 0) == (middle > 0)) for day, side in clear]
    good = sum(is_so for _, is_so in votes)
    spread = stdev(side for _, side in sides) / len(sides) ** 0.5
    clearness = min(abs(middle) / SUN_MEAN, abs(mean(side for _, side in sides)) / (SUN_CLEAR * spread) if spread else 1.0)
    if good < SUN_DAYS or clearness < 0.4:
        return None
    against = sum(_weight(day, today) for day, is_so in votes if not is_so)
    sureness = _share(votes, today) - against / (len(votes) + 3)
    if clearness < 1:
        sureness = min(sureness, SHOWN_FROM - 0.01)  # enough to go on with it in a cloudy week, not to begin
    part, half, side = ("morning", "first", "east") if middle > 0 else ("afternoon", "second", "west")
    reasons = [_lately(votes, today, f"the {half} half of the daylight was clearly brighter than the other")]
    if len(clear) < len(sides):
        reasons.append("on the other days both halves were about equally bright, as under clouds")
    text = f"the window here gets the {part} sun, so it faces more or less {side}"
    return _Found(part, text, sureness, tuple(reasons), max(day for day, is_so in votes if is_so))


def _is_against_sun(day: RoomDay, _: Sequence[RoomDay], old: RoomGuess) -> bool | None:
    if day.side is None or abs(day.side) < SUN_SIDE:
        return None
    return (day.side > 0) != (old.value == "morning")


def _midday(day: RoomDay) -> float | None:
    found = [one for one in day.light[10:16] if one is not None]
    return median(found) if len(found) >= 4 else None


def _light(days: Sequence[RoomDay], today: date) -> _Found | None:
    levels = [(one.day, level) for one in days if (level := _midday(one)) is not None]
    if len(levels) < LIGHT_DAYS:
        return None
    ordered = sorted(level for _, level in levels)
    good_day = ordered[len(ordered) * 3 // 4]
    last = levels[-1][0]
    if good_day >= BRIGHT:
        votes = [(day, level >= BRIGHT / 2) for day, level in levels]
        reason = _lately(votes, today, "there was plenty of light in the middle of the day")
        return _Found("bright", "this is a bright spot by day", _share(votes, today), (reason,), last)
    lengths = [one.daylight for one in days if one.daylight is not None]
    if good_day <= DIM and lengths and median(lengths) >= LONG_DAY:
        votes = [(day, level <= DIM * 1.5) for day, level in levels]
        reason = _lately(votes, today, "little light came in the middle of the day")
        reasons = (reason, "the days are long now, so it is not the season")
        return _Found("dim", "this is a rather dim spot, even by day", _share(votes, today), reasons, last)
    return None


def _late(minute: int) -> int:
    """Return minutes on a scale on which an evening and the night after it are one."""
    return minute + 1440 if minute < 240 else minute


def _lamp_of(day: RoomDay, *, is_late: bool) -> tuple[int, int, float] | None:
    """Return when the longest lamp of a part of the day went on and off, and how bright it was."""
    found = [(_late(one.on), _late(one.off), one.lux) for one in day.lamps if (_late(one.on) >= 720) == is_late]
    return max(found, key=lambda one: one[1] - one[0], default=None)


def _could_show_lamp(day: RoomDay, on: float, lux: float) -> bool:
    """Tell whether a lamp of the usual kind would have been noticed on a day, had it been lit at its usual time."""
    around = [day.light[int(on // 60 + step) % 24] if day.light else None for step in (0, 1)]
    return day.sees_steps and all(light is not None and light < SEEN_BESIDE * lux for light in around)


def _lamp_votes(days: Sequence[RoomDay], *, is_late: bool) -> tuple[list[tuple[int, int, float]], list[tuple[date, bool]]]:
    lamps = {one.day: lamp for one in days if (lamp := _lamp_of(one, is_late=is_late))}
    if not lamps:
        return [], []
    on, lux = median(lamp[0] for lamp in lamps.values()), median(lamp[2] for lamp in lamps.values())
    votes = [(one.day, one.day in lamps) for one in days if one.day in lamps or _could_show_lamp(one, on, lux)]
    return list(lamps.values()), votes


def _lamp(days: Sequence[RoomDay], today: date, *, is_late: bool) -> _Found | None:
    lamps, votes = _lamp_votes(days, is_late=is_late)
    if len(lamps) < LAMP_DAYS:
        return None
    on, off = (median(lamp[place] for lamp in lamps[-TOLD_OF:]) for place in (0, 1))
    near = sum(abs(lamp[0] - on) <= CLOCK_NEAR for lamp in lamps[-TOLD_OF:]) / len(lamps[-TOLD_OF:])
    ends = sum(abs(lamp[1] - off) <= CLOCK_NEAR for lamp in lamps[-TOLD_OF:]) / len(lamps[-TOLD_OF:])
    part = "in the evening" if is_late else "in the morning"
    is_regular = near >= AT_FIXED_TIME
    goes_off = f" and off {in_words_of_clock(off)}" if is_regular and ends >= AT_FIXED_TIME else ""
    text = f"a lamp goes on {in_words_of_clock(on)}{goes_off}" if is_regular else f"a lamp burns {part}, not always at the same time"
    reasons = (
        _lately(votes, today, f"it became light in one step{f' {in_words_of_clock(on)}' if is_regular else ''}"),
        "it went dark again in one step too, which daylight never does",
    )
    return _Found("", text, _share(votes, today), reasons, max(day for day, is_so in votes if is_so))


def _is_against_lamp(day: RoomDay, days: Sequence[RoomDay], old: RoomGuess) -> bool | None:
    _, votes = _lamp_votes(days, is_late=old.topic == "late lamp")
    return next((not is_so for when, is_so in votes if when == day.day), None)


def _is_against_nights(day: RoomDay, _: Sequence[RoomDay], __: RoomGuess) -> bool | None:
    if day.warmth is None or day.warmth_at_night is None:
        return None
    return day.warmth - day.warmth_at_night < COOLER / 2


def _nights(days: Sequence[RoomDay], today: date) -> _Found | None:
    cooler = [(one.day, one.warmth - one.warmth_at_night) for one in days if one.warmth is not None and one.warmth_at_night is not None]
    votes = [(day, by >= COOLER) for day, by in cooler]
    good = [day for day, is_so in votes if is_so]
    if len(good) < NIGHT_DAYS:
        return None
    reason = _lately(votes, today, "the night after it was clearly cooler")
    return _Found("", "it is warm here by day and cooler at night", _share(votes, today), (reason,), good[-1])


def _heat_votes(days: Sequence[RoomDay]) -> tuple[list[int], list[tuple[date, bool]]]:
    times = [one.warmed for one in days if one.warmed is not None]
    if not times:
        return [], []
    at = median(times)

    def could_tell(day: RoomDay) -> bool:
        light = day.light[int(at // 60)] if day.light else None
        return day.felt_morning and light is not None and light <= 10

    return times, [(one.day, one.warmed is not None) for one in days if one.warmed is not None or could_tell(one)]


def _heating(days: Sequence[RoomDay], today: date) -> _Found | None:
    times, votes = _heat_votes(days)
    if len(times) < HEAT_DAYS:
        return None
    at = median(times[-TOLD_OF:])
    if sum(abs(one - at) <= CLOCK_NEAR for one in times[-TOLD_OF:]) < AT_FIXED_TIME * len(times[-TOLD_OF:]):
        return None
    reasons = (_lately(votes, today, f"it became warmer {in_words_of_clock(at)}"), "it was still dark then, so it was not the sun")
    text = f"the heating comes on {in_words_of_clock(at)}"
    return _Found("", text, _share(votes, today), reasons, max(day for day, is_so in votes if is_so))


def _is_against_heating(day: RoomDay, days: Sequence[RoomDay], _: RoomGuess) -> bool | None:
    return next((not is_so for when, is_so in _heat_votes(days)[1] if when == day.day), None)


def _rarely(days: Sequence[date], today: date) -> float:
    """Return how sure something makes that happens only now and then: by how often it did, not by how often it did not."""
    known = sum(_weight(day, today, RARE_HALF_LIFE) for day in days)
    return known / (known + 1.5)


def _airing(days: Sequence[RoomDay], today: date) -> _Found | None:
    aired = [(one.day, one.aired) for one in days if one.aired is not None]
    if len(aired) < AIRED_DAYS:
        return None
    parts = Counter(_part_of_day(minute) for _, minute in aired if minute is not None).most_common(1)[0]
    mostly = f", mostly {parts[0]}" if parts[1] >= AT_FIXED_TIME * len(aired) else ""
    near = [day for day, _ in aired if (today - day).days < TOLD_OF]
    often = "on most days" if len(near) >= TOLD_OF / 2 else "now and then"
    count = NUMBERS[len(near)] if near else "no"
    reasons = (
        f"on {count} of the last fourteen days warmth and moisture dropped at once",
        "both came back within a few hours, as after an open window",
    )
    return _Found("", f"somebody airs the room {often}{mostly}", _rarely([day for day, _ in aired], today), reasons, aired[-1][0])


def _watering(days: Sequence[RoomDay], today: date) -> _Found | None:
    watered = [one.day for one in days if one.watered]
    if len(watered) < WATER_DAYS:
        return None
    between = median((after - before).days for before, after in pairwise(watered))
    waited = (today - watered[-1]).days
    sureness = _rarely(watered, today) * 0.5 ** max(0.0, waited / (2 * between) - 1)
    often = next(
        (words for most, words in ((1, "nearly every day"), (2, "every other day"), (4, "every few days"), (5, "once or twice a week"),
                                   (8, "about once a week")) if between <= most),
        "every week or two",
    )
    count = NUMBERS[len(watered)] if len(watered) < len(NUMBERS) else "many"
    reason = f"the soil became wetter at once on {count} days of the last weeks, and that was not its own doing"
    return _Found("", f"somebody gives water {often}", sureness, (reason,), watered[-1])


def _touches(days: Sequence[RoomDay], today: date) -> _Found | None:
    votes = [(one.day, one.touches > 0) for one in days if one.touches is not None]
    near = [is_so for day, is_so in votes if (today - day).days < 2 * TOLD_OF]
    touched = [day for day, is_so in votes if is_so]
    if len(near) >= TOUCH_DAYS and (sureness := _share(votes, today)) >= KEPT_FROM and sum(near) > len(near) / 2:
        reason = _lately(votes, today, "something touched the pot")
        return _Found("busy", "this is a busy spot, where people or animals pass close by", sureness, (reason,), touched[-1])
    # Silence tells something only when touches were felt before: a broken sensor is silent too
    still = [is_so for day, is_so in votes if (today - day).days < STILL_DAYS]
    if touched and len(still) >= STILL_DAYS - 1 and sum(still) <= 1:
        sureness = _share([(day, not is_so) for day, is_so in votes], today)
        reason = "in the last two weeks hardly anything touched the pot, and before that something did"
        return _Found("quiet", "this is a quiet corner, where hardly anybody touches anything", sureness, (reason,), votes[-1][0])
    return None


_RULES: Final[dict[RoomTopic, Callable[[Sequence[RoomDay], date], _Found | None]]] = {
    "sun": _sun,
    "light": _light,
    "early lamp": lambda days, today: _lamp(days, today, is_late=False),
    "late lamp": lambda days, today: _lamp(days, today, is_late=True),
    "nights": _nights,
    "heating": _heating,
    "airing": _airing,
    "watering": _watering,
    "touches": _touches,
}
# Whether a day speaks against a guess; None when it cannot tell
_AGAINST: Final[dict[RoomTopic, Callable[[RoomDay, Sequence[RoomDay], RoomGuess], bool | None]]] = {
    "sun": _is_against_sun,
    "early lamp": _is_against_lamp,
    "late lamp": _is_against_lamp,
    "nights": _is_against_nights,
    "heating": _is_against_heating,
}


def in_words_of_clock(minute: float) -> str:
    """Say a time without digits and only as exact as it is known: "around half past six in the evening"."""
    half_hours = round(minute % 1440 / 30) % 48
    hour, is_half = divmod(half_hours, 2)
    name = "midnight" if hour == 0 else "noon" if hour == 12 else NUMBERS[hour % 12 or 12]
    if name in {"midnight", "noon"}:
        return f"around half past twelve {'at night' if hour == 0 else 'in the afternoon'}" if is_half else f"around {name}"
    return f"around {'half past ' if is_half else ''}{name} {_part_of_day(60 * hour)}"


def _part_of_day(minute: float) -> str:
    parts = ((5, "at night"), (12, "in the morning"), (17, "in the afternoon"), (23, "in the evening"), (24, "at night"))
    return next(name for until, name in parts if minute < 60 * until)


# ---------- in words ----------


def how_sure(guess: RoomGuess) -> Sureness:
    """Say how sure a guess is. Only a person's word makes it quite sure."""
    if guess.confirmed_by:
        return "sure"
    return "fairly sure" if guess.sureness >= FAIRLY_SURE else "thinks so" if guess.sureness >= THINKS else "has a feeling"


def is_about_room(message: str) -> bool:
    """Tell whether words are about the room or what is around the plant."""
    return bool(ABOUT.search(message))


def in_words(room: RoomPicture, now: datetime, *, with_reasons: bool = False) -> tuple[str, ...]:
    """Tell what it believes of its room, the surest first, and what people told it."""
    told = [f"{who_told(one)} told you, {ago(one.time, now)}: {quoted(one.text)}. {_belief(one)}" for one in reversed(room.told)]
    guesses = [_guess_in_words(one, with_reason=with_reasons) for one in room.guesses]
    return (*guesses[:SHOWN_MOST], *told[: SHOWN_MOST - 2])


def _guess_in_words(guess: RoomGuess, *, with_reason: bool) -> str:
    said = f", and {_name(guess.confirmed_by)} said that this is right" if guess.confirmed_by else ""
    why = f" What you felt: {guess.reasons[0]}." if with_reason and guess.reasons else ""
    return f"{_YOU[how_sure(guess)]} that {guess.text}{said}.{why}"


def who_told(told: RoomTold) -> str:
    """Return the name of whoever told something."""
    name = _name(told.by)
    return name[0].upper() + name[1:]


def _name(by: str | None) -> str:
    return "somebody without a name" if by is None or key_of(by) == key_of(SOMEONE) else by


def _belief(told: RoomTold) -> str:
    return "You did not sense that yourself." if told.weight >= BELIEVED else "You did not sense that yourself, and you hardly know them."


# ---------- asking, and what people say ----------


def to_ask(room: RoomPicture, now: datetime) -> RoomGuess | None:
    """Return the one guess about which it may ask somebody now. That is seldom, and never twice in a month about the same."""
    if room.asked and now - room.asked < ASKS_EVERY:
        return None
    heard = {(one.topic, one.value) for one in room.answers if now - one.time < SETTLED_FOR}
    open_ones = [
        one for one in room.guesses
        if not one.confirmed_by and one.sureness < ASKED_UNTIL and (one.topic, one.value) not in heard
        and (one.asked is None or now - one.asked >= ASKS_AGAIN)
    ]
    return max(open_ones, key=lambda one: one.sureness, default=None)


def after_asking(room: RoomPicture, text: str, now: datetime) -> RoomPicture:
    """Keep that its own words asked about a guess, if they did."""
    questions = " ".join(re.findall(r"(?:[^.!?]*[.!])?[^.!?]*\?", text))  # each with the sentence before it: "It is a lamp. Right?"
    if not questions or not room.guesses or (guess := to_ask(room, now)) is None:
        return room
    open_ones = [guess, *(one for one in room.guesses if one is not guess and not one.confirmed_by)]
    asked = next((one for one in open_ones if re.search(rf"\b(?:{_NAMES[one.topic]})\b", questions, re.IGNORECASE)), None)
    if asked is None:
        return room
    guesses = tuple(one.model_copy(update={"asked": now}) if one is asked else one for one in room.guesses)
    return room.model_copy(update={"guesses": guesses, "asked": now})


def for_listener(room: RoomPicture, message: str, now: datetime) -> dict[str, bool]:
    """Return the guesses that words can be about, and of each whether the plant has just asked about it. Mostly there are none."""
    asked = {one.text for one in room.guesses if one.asked and not one.confirmed_by and now - one.asked < ANSWERED_WITHIN}
    if not asked and not is_about_room(message):
        return {}
    return {one.text: one.text in asked for one in sorted(room.guesses, key=lambda one: one.text not in asked)}


def belief_in(person: Opinion | None, now: datetime, settings: Settings) -> float:
    """Return how far somebody's word about the room counts, 0 to 1. A stranger counts for little, and so does one who breaks their word."""
    if person is None or key_of(person.name) == key_of(None):
        return 0.5 * settings.openness * 0.6
    trust, honesty = trust_in(person, now, settings), trust_in(person, now, settings, "honesty")
    return min(1.0, trust.expected * (1 - trust.uncertainty / 2) * min(1.0, beside_stranger(honesty.expected, settings.openness)))


def after_words(room: RoomPicture, heard: Heard, person: Opinion | None, who: str | None, now: datetime, settings: Settings) -> RoomPicture:
    """Take in what somebody said about the room. `person` is what it thought of them before these words.

    What the plant believes of its room is told to anybody, so nothing of a secret is kept, nor what they said just before it.
    """
    if heard.is_secret:
        return _without_secret(room, who, now)
    right, wrong = (next((one for one in room.guesses if one.text == text), None) for text in (heard.room_right, heard.room_wrong))
    text = heard.room_told
    if right is wrong and not text:
        return room
    weight, by = round(belief_in(person, now, settings), 3), who or SOMEONE
    answers = list(room.answers)
    for guess, is_right in ((right, True), (wrong, False)):
        if guess is None or right is wrong:
            continue
        answers = [one for one in answers if (one.topic, one.value, key_of(one.by)) != (guess.topic, guess.value, key_of(by))]
        answers.append(RoomAnswer(topic=guess.topic, value=guess.value, is_right=is_right, by=by, weight=weight, time=now))
    told = list(room.told)
    if text:
        topic = wrong.topic if wrong else None
        told = [
            one for one in told
            if one.text.casefold() != text.casefold() and not (topic and one.instead_of == topic and one.weight <= weight)
        ]
        told.append(RoomTold(text=text, by=by, weight=weight, time=now, instead_of=topic))
    after = room.model_copy(update={"answers": tuple(answers[-ANSWERS_KEPT:]), "told": tuple(told[-TOLD_KEPT:])})
    return worked_out(after, now) if answers != list(room.answers) else after


def _without_secret(room: RoomPicture, who: str | None, now: datetime) -> RoomPicture:
    """Take out what somebody has just told, and what they have just said about a guess."""

    def is_kept(one: RoomTold | RoomAnswer) -> bool:
        return key_of(one.by) != key_of(who) or now - one.time > JUST_SAID

    after = without_told(room, lambda one: not is_kept(one))
    answers = tuple(filter(is_kept, room.answers))
    return after if answers == room.answers else worked_out(after.model_copy(update={"answers": answers}), now)


def without_told(room: RoomPicture, is_gone: Callable[[RoomTold], bool]) -> RoomPicture:
    """Return the picture without what somebody told and wants forgotten."""
    told = tuple(one for one in room.told if not is_gone(one))
    return room if told == room.told else room.model_copy(update={"told": told})
