"""What the page shows: a feeling with its causes, the body, moments and memories, as plain values for JSON."""

from datetime import datetime, timedelta
import re
from typing import TYPE_CHECKING, Any, Final

from src.inner_life.body import look
from src.inner_life.boredom import dullness
from src.inner_life.config import Comfort
from src.inner_life.emotions import closest_emotion, describe
from src.inner_life.fading import strength_now
from src.inner_life.moment import Life
from src.inner_life.mood import current, faded
from src.inner_life.opinions import SOMEONE, in_words, soreness, stance, trust_in
from src.inner_life.response import feeling_in_words
from src.inner_life.room import how_sure, who_told
from src.inner_life.showing import shown_to_all
from src.inner_life.store import SqliteStore
from src.inner_life.types import (
    BodyState,
    CharacterStep,
    Heard,
    Judgement,
    Moment,
    Need,
    NeedState,
    OwnMind,
    Pad,
    RoomPicture,
    Sensor,
    Shown,
)
from src.inner_life.wants import in_words as wants_in_words

if TYPE_CHECKING:
    from .home import HomeRoom

WINDOWS: Final = (1, 7, 60)  # days to look back for recent moments, so that not all of them are read each time
JOINING: Final = {"stay out": (), "could": ("A remark would do no harm.",), "good moment": ("It was a good moment to join in.",)}
WANTS_QUIET: Final = "{} heard you and wants quiet now. It may answer later."  # page.js says it in the same words
HOW_SURE: Final = {
    "sure": "It is sure of this", "fairly sure": "It is fairly sure of this", "thinks so": "It thinks so",
    "has a feeling": "It has a feeling that this is so",
}
NAMELESS: Final = "somebody without a name"  # how the page calls them
WEIGHS: Final = 0.2  # somebody's trouble from which the page says so, without a name
MEASURED: Final = timedelta(hours=24)  # before now, on the charts of the simulated room
MOMENT_TIME: Final = re.compile(r"(\S+?[+-]\d\d:\d\d)-[a-z_]+(?:-\d+)?")  # a moment's id begins with its time


def feeling_now(life: Life, store: SqliteStore, now: datetime) -> dict[str, Any]:
    """Return the present feeling and what it comes from."""
    state = life.state
    if state is None:
        return {"words": "not awake yet", "feeling": None, "because": [], "episodes": [], "last_moment": None}
    mood = faded(state.mood, now, life.settings)
    feeling = current(mood)
    body = _look(life, store, now)
    last = find_moment(store, state.last_moment) if state.last_moment else None
    because = [f"{episode.cause}, since {episode.started.astimezone(now.tzinfo):%A %H:%M}" for episode in mood.episodes]
    because += [f"the need for {need['name']} is {need['state']}" for need in _needs(body) if need["is_unmet"]]
    because += ["what somebody is going through"] if mood.concern >= WEIGHS else []
    if last:
        because += [f"last moment: {text}" for text in _happened(last)[:2]]
    if feeling.size > 0.01:
        lasting = "mostly a mood that lasts for days" if mood.mood.size > mood.emotion.size else "mostly an emotion that passes in hours"
        because.append(lasting)
    return {
        "words": describe(feeling),
        "shows": describe(shown_to_all(feeling)) if life.switches.hides else describe(feeling),  # what anybody may see
        "emotion": closest_emotion(feeling),
        "feeling": _pad(feeling),
        "passing_emotion": _pad(mood.emotion),
        "lasting_mood": _pad(mood.mood),
        "because": because,
        "episodes": [
            {"cause": one.cause, "since": one.started, "at_its_strongest": describe(one.peak), "facts": one.facts} for one in mood.episodes
        ],
        "last_moment": state.last_moment,
    }


def body_now(life: Life, store: SqliteStore, now: datetime) -> dict[str, Any]:
    """Return the needs and the facts, worked out afresh from the stored readings, and how it looked on photos, newest first."""
    body = _look(life, store, now)
    looks = [
        {"time": one.time, "text": one.text, "by": one.by or NAMELESS} for one in reversed(life.state.looks if life.state else ())
    ]
    if body is None:
        return {"time": None, "needs": [], "facts": [], "gut_feeling": None, "looks": looks}
    return {
        "time": body.time,
        "age_minutes": round(body.readings_age_minutes, 1),
        "needs": _needs(body),
        "facts": [fact.text for fact in body.facts],
        "gut_feeling": describe(body.gut),
        "looks": looks,
    }


def _look(life: Life, store: SqliteStore, now: datetime) -> BodyState | None:
    before = life.state.body if life.state else None
    dull = dullness(life.state, now)
    return look(now, store, before, comfort=life.comfort, settings=life.settings, sensitivity=life.traits.sensitivity, dullness=dull)


def character_now(life: Life, store: SqliteStore) -> dict[str, Any]:
    """Return what life has made of the plant: in words with the reasons, in numbers, and what the last night changed."""
    traits, state = life.traits, life.state
    last = state.last_night_step if state else None
    night = find_moment(store, last) if last else None
    return {
        "is_on": life.switches.character,
        "changes": life.how_it_changed(),
        "resting_mood": _pad(traits.rest),
        "trust": _by_need(traits.trust),
        "sensitivity": _by_need(traits.sensitivity),
        "last_night": night.time if night else None,
        "last_steps": [_step_in_words(step) for step in night.character_steps] if night else [],
    }


def opinions_now(life: Life, now: datetime) -> dict[str, Any]:
    """Return what it thinks of everybody and everything it knows, the last met first."""
    settings, state = life.settings, life.state
    known = sorted(state.opinions, key=lambda one: one.last, reverse=True) if state else []
    opinions = []
    for one in known:
        trust = trust_in(one, now, settings)
        opinions.append({
            "name": NAMELESS if one.name == SOMEONE else one.name,
            "kind": one.kind,
            "stance": stance(one, now, settings),
            **{name: round(value, 2) for name, value in trust._asdict().items()},
            "hurt": round(soreness(one, now, settings), 2),
            "why": in_words(one, now, settings)[1:],
            "knows": [{"text": fact.text, "learned": fact.learned, "due": fact.due, "is_secret": fact.is_secret} for fact in one.known],
            "regrets": [
                {"what": regret.what, "time": regret.time, "said_sorry": regret.said_sorry, "forgiven": regret.forgiven}
                for regret in one.regrets
            ],
            "last": one.last,
        })
    return {"is_on": life.switches.opinions, "opinions": opinions}


def own_time_now(life: Life, store: SqliteStore, now: datetime, limit: int) -> dict[str, Any]:
    """Return what it wants, what it did by itself, newest first, and when it wants to wake up again."""
    state = life.state
    return {
        "wakes_at": state.wakes_at if state else None,
        "why_then": state.wakes_because if state else "",
        "wants": list(wants_in_words(state, now, life.settings)) if state else [],
        "turns": [turn.model_dump(mode="json") for turn in reversed(store.turns(limit))],
        "talking": life.feels_like_talking(now),
        "diary": [{"time": line.time, "text": line.text} for line in reversed(state.diary)] if state else [],
    }


def own_mind_now(life: Life) -> dict[str, Any]:
    """Return what it thinks by itself, the last changed first, with how that came about."""
    mind = life.state.own_mind if life.state else OwnMind()
    notes = sorted(mind.notes, key=lambda one: one.changed, reverse=True)
    return {
        "is_on": life.switches.own_mind,
        "looked_back": mind.looked_back,
        "notes": [note.model_dump(mode="json") for note in notes],
        "gone": [note.model_dump(mode="json", include={"name", "text"}) for note in reversed(mind.gone)],
    }


def room_now(life: Life) -> dict[str, Any]:
    """Return how it pictures its room: its own guesses, the surest first, and what people told it."""
    room = life.state.room if life.state else RoomPicture()
    guesses = [
        {
            "text": _sentence(one.text),
            "how_sure": HOW_SURE[how_sure(one)],
            "sureness": round(one.sureness, 2),
            "source": "sensed",
            "reasons": list(one.reasons),
            "confirmed_by": one.confirmed_by and (NAMELESS if one.confirmed_by == SOMEONE else one.confirmed_by),
            "first": one.first,
            "last": one.last,
        }
        for one in room.guesses
    ]
    told = [{"text": _sentence(one.text), "source": "told", "by": who_told(one), "time": one.time} for one in reversed(room.told)]
    return {"is_on": life.switches.memory, "days": len(room.days), "guesses": guesses, "told": told}


def simulation_now(room: "HomeRoom", comfort: Comfort, store: SqliteStore, now: datetime) -> dict[str, Any]:
    """Return the knobs of the simulated room, what the board measured in the last day, and how the coming days go."""
    knobs = room.knobs
    limits = type(knobs).model_json_schema()["properties"]
    measured: dict[int, dict[str, Any]] = {}
    for one in store.between(now - MEASURED, now):  # the first of every ten minutes
        measured.setdefault(int(one.time.timestamp() // 600), {
            "time": one.time,
            "light": one.values.get(Sensor.LIGHT),
            **{str(sensor): one.values.get(sensor) for sensor in (Sensor.SOIL_MOISTURE, Sensor.TEMPERATURE, Sensor.HUMIDITY)},
        })
    return {
        "knobs": knobs.model_dump(),
        "usual": type(knobs)().model_dump(),
        "limits": {name: [one["minimum"], one["maximum"]] for name, one in limits.items() if "minimum" in one},
        "comfort": comfort.model_dump(include={"temperature", "humidity", "soil_moisture", "day_light_lux", "night_light_lux"}),
        "measured": list(measured.values()),
        "forecast": room.forecast(),
    }


def _sentence(text: str) -> str:
    return f"{text[:1].upper()}{text[1:].rstrip('.')}."


def _by_need(values: dict[Need, float]) -> dict[str, float]:
    return {need.replace("_", " "): round(value, 3) for need, value in values.items()}


def _step_in_words(step: CharacterStep) -> str:
    part = f"{step.part}, {step.need.replace('_', ' ')}" if step.need else f"resting mood, {step.part}"
    nights = f" over {step.nights} nights" if step.nights > 1 else ""
    return f"{part}: {step.old:.4f} became {step.new:.4f}{nights}. {step.reason[0].upper()}{step.reason[1:].rstrip('.')}."


def recent_moments(store: SqliteStore, now: datetime, limit: int) -> list[dict[str, Any]]:
    """Return the last moments of the last weeks, newest first."""
    found: list[Moment] = []
    for days in WINDOWS:
        found = store.moments(now - timedelta(days=days), now)
        if len(found) >= limit:
            break
    return [short(moment) for moment in reversed(found[-limit:])]


def short(moment: Moment) -> dict[str, Any]:
    """Return a moment in a few lines."""
    event, reply = moment.situation.event, moment.reply
    return {
        "id": moment.id,
        "time": moment.time,
        "kind": event.kind,
        "happened": _happened(moment),
        "heard": event.message,
        "seen": event.seen,
        "who": event.who or (moment.heard.name if moment.heard else None),  # a name in the words themselves counts too
        "said": reply.text if reply else None,
        "why_silent": reply.reason if reply and not reply.text else None,
        "silent": reply.kind if reply and not reply.text else None,  # the same for code: "wants_quiet" or "hurt"
        "felt": describe(moment.feeling),
        "showed": moment.shown.way if moment.shown else None,
        "because": moment.reasons,
    }


def find_moment(store: SqliteStore, moment_id: str) -> Moment | None:
    """Return a moment by its id."""
    if not (found := MOMENT_TIME.fullmatch(moment_id)):
        return None
    try:
        time = datetime.fromisoformat(found[1])
        return next((moment for moment in store.moments(time, time) if moment.id == moment_id), None)
    except (ValueError, OverflowError):
        return None


def _shown_in_words(shown: Shown) -> list[str]:
    way = {
        "open": "It was open.",
        "plays down": "It kept something to itself.",
        "lies": "It chose to say something untrue. This is a lie of its own, not a mistake.",
    }[shown.way]
    return [f"{way} Why: {shown.why}.", f"What could be noticed: {feeling_in_words(shown.feeling)}."]


def why(moment: Moment) -> dict[str, Any]:  # noqa: C901 - one step after the other
    """Explain why a moment felt as it did, in the order in which the feeling came about."""
    appraisal, judgement, body, reply = moment.appraisal, moment.judgement, moment.situation.body, moment.reply
    steps = [_step("What happened", _happened(moment) or ["Nothing that the sensors saw."])]
    if body:
        steps.append(_step("What the body told", [fact.text for fact in body.facts] or ["Nothing special."]))
    if appraisal and appraisal.gut:
        steps.append(_step("Gut feeling", [f"By itself the body felt {feeling_in_words(appraisal.gut)}."]))
    if judgement:
        told = [f"{judgement.judge} judged: {_judged(judgement)}."]
        if appraisal and appraisal.reasoned:
            told.append(f"By itself the reasoning felt {feeling_in_words(appraisal.reasoned)}.")
        if appraisal and appraisal.expected_relief is not None:
            side = "more" if appraisal.expected_relief > judgement.relief else "less"
            told.append(f"What it has lived through made it count on relief {side} than that: {_degree(appraisal.expected_relief)}.")
        steps.append(_step("Reasoning", told))
    if moment.heard:
        steps.append(_step("What the words meant to it", _meant(moment.heard)))
    if moment.opinion:
        steps.append(_step("What it thinks of them", list(moment.opinion)))
    if moment.recalled:
        share = round(100 * appraisal.recalled_share) if appraisal else 0
        lines = [
            f"{' '.join(one.memory.facts)} It felt {describe(one.memory.peak)}. Came up because of: {', '.join(one.reasons) or 'likeness'}."
            for one in moment.recalled
        ]
        steps.append(_step("Memories that came up", [*lines, f"They count for {share}% of the feeling."]))
    before, after = current(moment.mood_before), current(moment.mood_after)
    together = [f"Before, it felt {feeling_in_words(before)}."]
    if appraisal:
        together.append(f"This moment called for: {feeling_in_words(appraisal.feeling)}, {_degree(appraisal.importance)} important.")
    steps.append(_step("Together", [*together, f"So it felt {feeling_in_words(moment.feeling)}."]))
    if moment.impulses:
        steps.append(_step("What it wanted to do", [f"{' and '.join(moment.impulses).capitalize()}."]))
    if moment.shown:
        steps.append(_step("What it let them see", _shown_in_words(moment.shown)))
    if reply:
        said = [f'It said: "{reply.text}"' if reply.text else f"It stayed silent: {reply.reason}."]
        steps.append(_step("Speaking", [*said, *([f"Note: {reply.reason}."] if reply.text and reply.reason else [])]))
    if moment.reflection:
        steps.append(_step("Hearing itself", [f"Its own words left it feeling {feeling_in_words(after)}."]))
    if moment.character_steps:
        steps.append(_step("What the day changed in its character", [_step_in_words(step) for step in moment.character_steps]))
    if moment.notes:
        steps.append(_step("Problems", list(moment.notes)))
    numbers = {
        "before": _pad(before),
        "gut": _pad(appraisal.gut) if appraisal else None,
        "reasoned": _pad(appraisal.reasoned) if appraisal else None,
        "recalled": _pad(appraisal.recalled) if appraisal else None,
        "felt": _pad(moment.feeling),
        "after": _pad(after),
    }
    return {**short(moment), "steps": steps, "numbers": numbers, "remembered": moment.remembered}


def _meant(heard: Heard) -> list[str]:
    def sign(value: float) -> str:
        return "neutral" if abs(value) < 0.1 else f"{_degree(abs(value))} {'kind' if value > 0 else 'unkind'}"

    told = [f"{heard.listener} listened: {sign(heard.effect)}{f' ({heard.gist})' if heard.gist else ''}."]
    told += [f"An offence, {_degree(heard.offence)}."] if heard.offence >= 0.1 else []
    told += [f"An apology, {_degree(heard.apology)} sincere."] if heard.apology >= 0.1 else []
    told += ["They need help."] if heard.needs_help else []
    told += ["They may be upset, or joking."] if heard.may_need_help else []
    told += [] if heard.is_for_plant else ["The words were not meant for it.", *JOINING[heard.joining]]
    told += ["They asked everybody who was there."] if heard.asks_everybody else []
    told += ["They promised water."] if heard.waters_within_hours else []
    return [*told, *(f"About {one.name}: {one.what}." for one in heard.about_others)]


def memories_now(store: SqliteStore, life: Life, now: datetime, limit: int) -> dict[str, Any]:
    """Return the newest memories, and how many there are."""
    memories = store.memories()
    return {
        "count": len(memories),
        "memories": [
            {
                "id": one.id,
                "time": one.time,
                "kind": one.kind,
                "facts": one.facts,
                "story": None if one.story_warning else one.story or None,
                "felt": describe(one.peak),
                "ended": describe(one.end),
                "strength": round(strength_now(one, now, life.settings), 2),
                "times_recalled": one.times_recalled,
            }
            for one in reversed(memories[-limit:])
        ],
    }


def _happened(moment: Moment) -> list[str]:
    event = moment.situation.event
    if event.message is not None:
        spoke = f"{event.who or 'A person'} spoke{f' to {event.to}' if event.to else ''}."
        return [spoke, f"A photo that they held up showed: {event.seen}"] if event.seen else [spoke]
    return [fact.text for fact in event.facts]


def _needs(body: BodyState | None) -> list[dict[str, Any]]:
    return [
        {
            "name": need.need.replace("_", " "),
            "comfort": None if need.comfort is None else round(need.comfort, 2),
            "state": _need_in_words(need),
            "is_unmet": _is_unmet(need),
            "trend": need.trend,
            "unmet_hours": round(need.unmet_hours, 1),
        }
        for need in (body.needs if body else ())
    ]


def _is_unmet(need: NeedState) -> bool:
    return need.reliable and need.comfort is not None and need.comfort < 0.9


def _need_in_words(need: NeedState) -> str:
    if not need.reliable:
        return "unknown"
    if need.comfort is None:
        return "not asked for at this hour"
    if not _is_unmet(need):
        return "met"
    return f"{'hardly' if need.comfort < 0.4 else 'partly'} met: {need.side.replace('_', ' ')}"


def _judged(judgement: Judgement) -> str:
    side = "helpful" if judgement.helps > 0 else "harmful"
    helps = "no help or harm" if abs(judgement.helps) < 0.1 else f"{_degree(abs(judgement.helps))} {side}"
    return (
        f"{helps}, {_degree(judgement.unexpected)} unexpected, {_degree(judgement.matters)} important, "
        f"relief {_degree(judgement.relief)} likely, caused by {'something ' if judgement.cause == 'unknown' else ''}{judgement.cause}"
    )


def _degree(value: float) -> str:
    return next(word for limit, word in ((0.2, "hardly"), (0.5, "somewhat"), (0.8, "clearly"), (2.0, "very")) if value < limit)


def _pad(feeling: Pad | None) -> dict[str, float] | None:
    return {name: round(value, 3) for name, value in feeling.model_dump().items()} if feeling else None


def _step(title: str, lines: list[str]) -> dict[str, Any]:
    return {"title": title, "lines": lines}
