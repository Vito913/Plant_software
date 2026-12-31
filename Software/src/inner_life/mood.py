"""One state, three speeds: what a talk stirs up passes in minutes, emotion in hours, and mood in days.

What `MoodState` holds:
- `mood` is a feeling in its own right. It rests at the temperament; a newborn has exactly that.
- `emotion` is what the moment adds to the mood, a difference. It rests at zero; a newborn has zero.
- `concerns` is how much the trouble of each person weighs on it. It is theirs, so neither the body nor a joke of others touches it.
  Only the worst is felt.
- `held` is where a need that stays unmet keeps the emotion. Until it is met, the emotion fades to that instead of to zero.
- `talk` is what words stir up, a difference too. Nothing but words and time moves it, so a comfortable body cannot
  wash away a joke or a sting between two messages.
- `stung` is the part of the emotion that harsh words did, so that it can pass sooner than a thirst and is not taken out on others.
- The one current feeling is the sum of the three.
- `end` of an open episode is that episode's own feeling, which fades like an emotion.

Formulas and reasons: MATH.md.
"""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
import math
from typing import Final

from .body import NEED_NAMES, SENSOR_OF, discomfort_of
from .config import Settings
from .emotions import EMOTIONS
from .opinions import key_of
from .types import (
    NEUTRAL,
    Appraisal,
    BodyState,
    Concern,
    Episode,
    EventKind,
    MoodState,
    Need,
    NeedState,
    Pad,
    Reflection,
    Situation,
)

FULL_GRIP: Final = 0.5  # a feeling this strong takes over at once; weaker ones in proportion
SIZE_PER_STRENGTH: Final = 2.0  # largest feeling that a strength can back; 0.5 carries a full fear of size 0.97
SAME_KIND: Final = 0.05  # own pleasure or displeasure from which an event is good or bad news
WORDS_REACH: Final = 0.5  # the plant's own words alone make no feeling stronger than this
NEED_MET: Final = 0.9  # comfort from which a need counts as met
HOLDS_ROUNDS: Final = 2.0  # times `repeat_hours`: a body that has not told of an unmet need for this long holds nothing any more
CONCERN: Final = EMOTIONS["sad"]  # what the worst trouble of somebody adds to the feeling
CONCERN_GONE: Final = 0.02
CONCERNS_EACH: Final = 3  # troubles kept of one person
SAME_TROUBLE: Final = 2.0  # times as bad as a trouble that is forgotten, up to which another of theirs is taken as part of it
CONCERNS_MOST: Final = 8  # people of whom one is kept
CLEARLY_UNMET: Final = 0.5  # comfort up to which a need can be what hurts in a moment about something else

# What an unmet need is called: too little, too much
_NEED_CAUSES: Final[dict[Need, tuple[str, str]]] = {
    Need.WATER: ("dry soil", "wet soil"),
    Need.WARMTH: ("cold", "heat"),
    Need.AIR_MOISTURE: ("dry air", "humid air"),
    Need.LIGHT: ("too little light", "too much light"),
    Need.REST: ("light at night", "light at night"),
    Need.CALM: ("being moved", "being moved"),
}
_EVENT_CAUSES: Final[dict[EventKind, str]] = {
    EventKind.NEED_UNMET: "something outside its usual range",
    EventKind.NEED_MET: "something back in its usual range",
    EventKind.SUDDEN_CHANGE: "a sudden change",
    EventKind.WATERED: "watering",
    EventKind.TOUCHED: "a touch",
    EventKind.NIGHT_BEGAN: "nightfall",
    EventKind.NIGHT_ENDED: "daybreak",
    EventKind.QUIET: "a quiet time",
    EventKind.CHAT: "words of a person",
    EventKind.REFLECTION: "looking back",
}
# Events of the body as a whole. When they name no need, the worst one is meant
_BODILY: Final = frozenset({
    EventKind.NEED_UNMET,
    EventKind.SUDDEN_CHANGE,
    EventKind.QUIET,
    EventKind.NIGHT_BEGAN,
    EventKind.NIGHT_ENDED,
})
# These only mark the time, so a trouble in them has another cause
_NO_CAUSE: Final = frozenset({EventKind.QUIET, EventKind.NIGHT_BEGAN, EventKind.NIGHT_ENDED})
_RELIEVING: Final = frozenset({EventKind.NEED_MET, EventKind.WATERED})
_DAYS_BY_NAME: Final = 6  # further back a weekday would be ambiguous


def _limited(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


# ---------- fading ----------


def faded(state: MoodState, now: datetime, settings: Settings) -> MoodState:
    """Let time pass: emotion fades to nothing, mood to the temperament. A clock that goes back changes nothing."""
    # In UTC, because two times in the same zone are otherwise subtracted without summer time
    hours = (now.astimezone(UTC) - state.updated.astimezone(UTC)).total_seconds() / 3600
    if hours <= 0:
        return state
    emotion_gone = 1 - 0.5 ** (hours / settings.emotion_half_life_hours)
    emotion, is_held = _emotion_faded(state, hours, settings), state.held_until is not None and now < state.held_until
    mood_gone = 1 - 0.5 ** (hours / settings.mood_half_life_hours)
    rest = settings.temperament
    slowly = 0.5 ** (hours / settings.emotion_half_life_hours)
    left = 0.5 ** (hours / (settings.sting_half_life_hours or settings.emotion_half_life_hours))
    if left < slowly:
        emotion = _without_sting(emotion, _times(state.stung, slowly - left), state.held if is_held else NEUTRAL)
    return MoodState(
        updated=now,
        stung=_times(state.stung, left),
        stung_by=state.stung_by,
        talk=_talk_faded(state.talk, 60 * hours, settings),
        talk_by=state.talk_by,
        concerns=_concerns_eased(state.concerns, 0.5 ** (hours / settings.concern_half_life_hours)),
        emotion=emotion,
        held=state.held if is_held else NEUTRAL,
        held_until=state.held_until if is_held else None,
        mood=state.mood.towards(rest, mood_gone),
        episodes=tuple(episode.model_copy(update={"end": episode.end.towards(rest, emotion_gone)}) for episode in state.episodes),
    )


def _emotion_faded(state: MoodState, hours: float, settings: Settings) -> Pad:
    """Let an emotion fade: to what an unmet need holds it at, as long as that counts, and after that to nothing."""
    held = 0.0
    if state.held_until is not None:
        held = min(hours, max(0.0, (state.held_until - state.updated) / timedelta(hours=1)))
    half = settings.emotion_half_life_hours
    emotion = state.emotion.towards(state.held, 1 - 0.5 ** (held / half)) if held else state.emotion
    return emotion.towards(NEUTRAL, 1 - 0.5 ** ((hours - held) / half))


def _times(feeling: Pad, share: float) -> Pad:
    return Pad.clipped(*(share * value for value in feeling.values))


def _without_sting(emotion: Pad, gone: Pad, held: Pad) -> Pad:
    """Take some of what words did out of an emotion, but nothing of what an unmet need holds, and never past calm."""
    left = []
    for at, sting, need in zip(emotion.values, gone.values, held.values, strict=True):
        above = at - need
        left.append(at - math.copysign(min(abs(sting), abs(above)), above) if above * sting > 0 else at)
    return Pad.clipped(*left)


def met_by(state: MoodState, key: str, settings: Settings) -> MoodState:
    """Leave behind most of what somebody else's words did to its mood when this person speaks, who has nothing to do with it."""
    share = settings.sting_carried
    if share < 1 and state.talk.pleasure < 0 and state.talk_by != key:
        state = state.model_copy(update={"talk": _times(state.talk, share)})
    if share < 1 and state.stung != NEUTRAL and state.stung_by != key:
        emotion = _without_sting(state.emotion, _times(state.stung, 1 - share), state.held)
        state = state.model_copy(update={"emotion": emotion, "stung": _times(state.stung, share)})
    return state


def _concerns_eased(concerns: Mapping[str, tuple[Concern, ...]], left: float) -> dict[str, tuple[Concern, ...]]:
    """Leave this share of each trouble, and none of what then hardly weighs any more."""
    kept = {
        who: tuple(one.model_copy(update={"size": left * one.size}) for one in told if left * one.size >= CONCERN_GONE)
        for who, told in concerns.items()
    }
    return {who: told for who, told in kept.items() if told}


def _talk_faded(talk: Pad, minutes: float, settings: Settings) -> Pad:
    """Let what a talk stirred up pass; what is unpleasant in it lingers longer."""
    left = 0.5 ** (minutes / settings.talk_half_life_minutes)
    hurt_left = 0.5 ** (minutes / settings.talk_hurt_half_life_minutes)
    return Pad(
        pleasure=talk.pleasure * (hurt_left if talk.pleasure < 0 else left),
        arousal=talk.arousal * 0.5 ** (minutes / settings.talk_arousal_half_life_minutes),
        dominance=talk.dominance * (hurt_left if talk.dominance < 0 else left),
    )


def current(state: MoodState) -> Pad:
    """Return the one current feeling: the mood plus what the moment, the talk and somebody's trouble add to it."""
    parts = zip(state.mood.values, state.emotion.values, state.talk.values, CONCERN.values, strict=True)
    return Pad.clipped(*(mood + emotion + talk + state.concern * sad for mood, emotion, talk, sad in parts))


def apart_from_concern(state: MoodState) -> Pad:
    """Return the feeling without somebody's trouble. That one goes by, as being sad for them makes it no less willing or warm."""
    return current(state.model_copy(update={"concerns": {}}))


def with_concern_for(state: MoodState, key: str) -> Pad:
    """Return the feeling with the trouble of one person only, which is what may show towards them."""
    return current(state.model_copy(update={"concerns": {key: state.concerns.get(key, ())}}))


def lasting(state: MoodState) -> Pad:
    """Return the feeling without what a talk stirred up and without somebody's trouble, which are no part of what a drought felt like."""
    return current(state.model_copy(update={"talk": NEUTRAL, "concerns": {}}))


def stirred(state: MoodState, push: Pad, settings: Settings, by: str = "") -> MoodState:
    """Let words push the feeling. Each push counts for less the further it is already that way, and a little settles into mood."""
    if push == NEUTRAL:
        return state
    most = settings.talk_most
    talk = Pad(**{
        name: _limited(at + by * (max(0.0, 1 - abs(at) / most) if at * by > 0 else 1.0), most)
        for name, at, by in zip(("pleasure", "arousal", "dominance"), state.talk.values, push.values, strict=True)
    })
    moved = (mood + settings.talk_uptake * (new - at)
             for mood, new, at in zip(state.mood.values, talk.values, state.talk.values, strict=True))
    by = by if abs(push.pleasure) >= abs(state.talk.pleasure) else state.talk_by
    return state.model_copy(update={"talk": talk, "talk_by": by, "mood": Pad.clipped(*moved)})


def cared(state: MoodState, worry: float, by: str, now: datetime) -> MoodState:
    """Let somebody's trouble weigh on it, or less so when they are well again: `worry` below 0 takes that share away.

    Everybody has their own, so that of one person neither hides nor ends that of another. The worst counts, so telling of it again
    adds nothing. When more than a few are told, the lightest go.
    """
    if worry < 0 and by in state.concerns:
        eased = _concerns_eased({by: state.concerns[by]}, 1 + max(-1.0, worry))
        others = {who: told for who, told in state.concerns.items() if who != by}
        return state.model_copy(update={"concerns": others | eased})
    if worry < CONCERN_GONE:
        return state
    return _with_concerns(state, by, (Concern(size=min(1.0, worry), time=now, told=min(1.0, worry)),))


def concern_moved(state: MoodState, old: str, new: str, since: datetime) -> MoodState:
    """Move what was told under one name since some time to another name: that of whoever only now says who they are."""
    theirs = tuple(one for one in state.concerns.get(old, ()) if one.time >= since)
    if not theirs or old == new:
        return state
    kept = tuple(one for one in state.concerns[old] if one not in theirs)
    others = {who: told for who, told in state.concerns.items() if who != old} | ({old: kept} if kept else {})
    return _with_concerns(state.model_copy(update={"concerns": others}), new, theirs)


def _with_concerns(state: MoodState, who: str, told: tuple[Concern, ...]) -> MoodState:
    every = sorted((*state.concerns.get(who, ()), *told), key=lambda one: (one.size, one.time))
    lighter, kept = every[:-CONCERNS_EACH], every[-CONCERNS_EACH:]
    if joined := [one for one in lighter if SAME_TROUBLE * one.told >= kept[0].told]:  # a small one is no part of a grief
        times = {time for one in (*joined, kept[0]) for time in (one.time, *one.also)} - {kept[0].time}
        kept[0] = kept[0].model_copy(update={"also": tuple(sorted(times))})
    concerns = state.concerns | {who: tuple(kept)}
    if len(concerns) > CONCERNS_MOST:
        lightest = min(concerns, key=lambda key: max(one.size for one in concerns[key]))
        concerns = {key: kept for key, kept in concerns.items() if key != lightest}
    return state.model_copy(update={"concerns": concerns})


# ---------- taking in a feeling ----------


def _own_pleasure(appraisal: Appraisal) -> float:
    """Return the pleasure of the event itself, without what memories added."""
    share, pleasure = appraisal.recalled_share, appraisal.feeling.pleasure
    if appraisal.recalled is None:
        return pleasure
    return (pleasure - share * appraisal.recalled.pleasure) / (1 - share) if share < 1 else 0.0


def grip_of(strength: float) -> float:
    """Return how far a feeling of this strength takes over from the one before it, 0 to 1."""
    return min(1.0, strength / FULL_GRIP)


def _take_in(state: MoodState, appraisal: Appraisal, situation: Situation, settings: Settings) -> MoodState:
    """Move the current feeling to the new one, and the mood by a share of that movement."""
    is_relief = situation.event.kind in _RELIEVING
    rest, now = settings.temperament, lasting(state)
    grip = grip_of(appraisal.strength)
    distance = rest.distance(appraisal.feeling)
    backed = min(1.0, SIZE_PER_STRENGTH * appraisal.strength / distance) if distance else 1.0
    goal = rest.towards(appraisal.feeling, backed)

    left = state.emotion.pleasure
    if situation.event.kind in _NO_CAUSE and abs(left) >= SAME_KIND and left * (goal.pleasure - now.pleasure) < 0:
        return state  # that nothing happens takes nothing away: what still hurts or pleases passes with time

    own, present = _own_pleasure(appraisal) - rest.pleasure, now.pleasure - rest.pleasure
    is_same_kind = abs(own) >= SAME_KIND and own * present > 0
    milder_of_the_same = is_same_kind and abs(goal.pleasure - rest.pleasure) < abs(present)
    if is_relief and present < 0:
        milder_of_the_same = False  # something got better, so what still hurts is no bad news

    emotions, moods = [], []
    for at, to, base, mood in zip(now.values, goal.values, rest.values, state.mood.values, strict=True):
        same_side = (at - base) * (to - base) >= 0
        if same_side and abs(to - base) >= abs(at - base):
            new = to  # stronger: felt at once, so a repetition adds nothing
        elif same_side and milder_of_the_same:
            new = at  # mild bad news does not cheer up
        else:
            new = at + (to - at) * grip
        new = mood + _limited(new - mood, 1.0)  # what an emotion can hold
        moved = mood + _limited(to - mood, settings.mood_uptake * abs(new - at))
        emotions.append(new - moved)
        moods.append(moved)
    held = Pad.clipped(*(to - mood for to, mood in zip(goal.values, moods, strict=True))) if goal.pleasure < rest.pleasure else NEUTRAL
    return _holding(state.model_copy(update={"emotion": Pad.clipped(*emotions), "mood": Pad.clipped(*moods)}), held, situation, settings)


def _holding(state: MoodState, held: Pad, situation: Situation, settings: Settings) -> MoodState:
    """Keep what the emotion fades to from now on: what the body told of an unmet need, until it is met.

    Without this a thirst that stays the same would fade between two looks and come back with each, by the clock.
    """
    event, body = situation.event, situation.body
    if event.kind == EventKind.NEED_UNMET and any(need != Need.CALM for need in event.needs):  # a touch is over at once
        until = situation.time + timedelta(hours=HOLDS_ROUNDS * settings.repeat_hours)
        return state.model_copy(update={"held": held, "held_until": until})
    if not _any_unmet(body):
        return state.model_copy(update={"held": NEUTRAL, "held_until": None})
    if event.kind in _RELIEVING and body and state.held.pleasure < 0:
        # Something else is still off, so it holds on, but only as much as that hurts by itself
        left = min(1.0, discomfort_of(body) / -state.held.pleasure)
        return state.model_copy(update={"held": state.held.towards(NEUTRAL, 1 - left)})
    return state


def _with_sting(before: MoodState, after: MoodState, situation: Situation) -> MoodState:
    """Keep which part of the emotion harsh words did. What lifts it takes from that too; what the body made worse hides it."""
    moved = after.emotion.pleasure - before.emotion.pleasure
    if moved < 0 and situation.event.message is None:
        return after.model_copy(update={"stung": NEUTRAL})
    if moved < 0:
        changes = zip(before.stung.values, before.emotion.values, after.emotion.values, strict=True)
        pleasure, arousal, dominance = (sting + new - old for sting, old, new in changes)
        stung = Pad.clipped(min(0.0, pleasure), max(0.0, arousal), min(0.0, dominance))
        return after.model_copy(update={"stung": stung, "stung_by": key_of(situation.event.who)})
    if moved > 0 and before.stung.pleasure < 0:
        return after.model_copy(update={"stung": _times(before.stung, max(0.0, 1 + moved / before.stung.pleasure))})
    return after


def released(state: MoodState, body: BodyState | None, now: datetime, settings: Settings) -> MoodState:
    """Let go of what an unmet need held, once no need is unmet any more, also when that was no event of its own."""
    if state.held_until is None or body is None or not any(_known(body, need) for need in Need) or _any_unmet(body):
        return state
    return faded(state, now, settings).model_copy(update={"held": NEUTRAL, "held_until": None})


def felt(
    state: MoodState,
    appraisal: Appraisal,
    situation: Situation,
    settings: Settings,
    *,
    is_small_talk: bool = False,
) -> MoodState:
    """Take in the feeling of a moment, after fading to its time, and open or extend an episode.

    `is_small_talk` says that a person's words did neither good nor harm, so that they are no cause of what is felt.
    """
    state = faded(state, situation.time, settings)
    after = _with_sting(state, _take_in(state, appraisal, situation, settings), situation)
    episodes = _with_episode(state, lasting(after), appraisal, situation, settings, is_small_talk=is_small_talk)
    return after.model_copy(update={"episodes": episodes})


def reflected(state: MoodState, reflection: Reflection, settings: Settings) -> MoodState:
    """Apply the correction of the plant's own words to the emotion, never to the mood.

    Words may weaken any feeling. They strengthen one only up to WORDS_REACH, however often they are repeated.
    """
    limits = (settings.reflection_limit_pleasure, settings.reflection_limit_other, settings.reflection_limit_other)
    shifts = (reflection.pleasure, reflection.arousal, reflection.dominance)
    emotions = []
    for at, emotion, shift, limit in zip(current(state).values, state.emotion.values, shifts, limits, strict=True):
        new = _limited(at + _limited(shift, limit), max(abs(at), WORDS_REACH))
        emotions.append(emotion + new - at)
    return state.model_copy(update={"emotion": Pad.clipped(*emotions)})


# ---------- episodes ----------


def _known(body: BodyState | None, need: Need) -> NeedState | None:
    """Return the state of a need, or None when nothing certain is known about it."""
    found = next((state for state in body.needs if state.need == need), None) if body else None
    return found if found and found.reliable and found.comfort is not None else None


def _is_met(state: NeedState) -> bool:
    return state.comfort is not None and state.comfort >= NEED_MET


def _any_unmet(body: BodyState | None) -> bool:
    return any((state := _known(body, need)) is not None and not _is_met(state) for need in Need)


def _need_behind(situation: Situation, episodes: tuple[Episode, ...]) -> Need | None:
    """Return the need that a moment is about: the worst unmet one, else one whose episode is still open."""
    event, body = situation.event, situation.body
    named = event.needs or (tuple(Need) if event.kind in _BODILY else ())
    unmet = [state for need in named if (state := _known(body, need)) and not _is_met(state)]
    if unmet:
        worst = min(unmet, key=lambda state: state.comfort or 0.0)
        is_mild = event.kind == EventKind.TOUCHED and (worst.comfort or 0.0) > CLEARLY_UNMET
        return unmet[0].need if is_mild else worst.need  # a touch stays a touch when the soil is only a little dry
    if body is None and event.kind == EventKind.NEED_UNMET and event.needs:
        return event.needs[0]
    open_needs = {episode.need for episode in episodes}
    return next((need for need in event.needs if need in open_needs), None)


def _need_that_hurts(situation: Situation, appraisal: Appraisal, settings: Settings, *, is_small_talk: bool) -> Need | None:
    """Return the need that makes a moment about something else important, as when a touch or a word comes in a drought.

    Without this, the pain of a drought would be told as "a need met again" or "words of a person".
    """
    body = situation.body
    unmet = [state for need in Need if (state := _known(body, need)) and not _is_met(state)]
    if not body or not unmet:
        return None
    worst = min(unmet, key=lambda state: state.comfort or 0.0)
    is_grave = body.gut_strength >= settings.episode_importance or is_small_talk
    explains_all = is_grave and (worst.comfort or 0.0) <= CLEARLY_UNMET
    return worst.need if explains_all or _is_sad_relief(situation, appraisal, settings) else None


def _is_sad_relief(situation: Situation, appraisal: Appraisal, settings: Settings) -> bool:
    """Tell whether a need was met while the moment is unpleasant, which something else must be the cause of."""
    return situation.event.kind == EventKind.NEED_MET and appraisal.feeling.pleasure < settings.temperament.pleasure


def _day(time: datetime, now: datetime) -> str:
    return f"{time:%A}" if (now.date() - time.date()).days <= _DAYS_BY_NAME else f"{time.day} {time:%B}"


def _cause(situation: Situation, need: Need | None) -> str:
    """Name what an episode is about in neutral words, such as "dry soil since Tuesday"."""
    now = situation.time
    if need is None and situation.event.kind == EventKind.NEED_MET and situation.event.needs:
        return f"the need for {NEED_NAMES[situation.event.needs[0]]} met again on {_day(now, now)}"
    if need is None:
        return f"{_EVENT_CAUSES[situation.event.kind]} on {_day(now, now)}"
    state = _known(situation.body, need)
    too_little, too_much = _NEED_CAUSES[need]
    since = now - timedelta(hours=state.unmet_hours if state else 0.0)
    return f"{too_much if state and state.side == 'too_much' else too_little} since {_day(since, now)}"


def _facts_about(situation: Situation, need: Need | None) -> tuple[str, ...]:
    """Return the facts of a moment with those about the episode's own need first, so that a touch does not hide a drought."""
    if need is None or need in situation.event.needs[:1]:
        return situation.fact_texts
    body = situation.body.facts if situation.body else ()
    # What a photo showed is told by the memory of the talk, which knows for whom it was
    facts = body if situation.event.message is not None else (*situation.event.facts, *body)
    return tuple(dict.fromkeys(fact.text for fact in sorted(facts, key=lambda fact: SENSOR_OF[need] not in fact.sensors)))


def _with_episode(
    state: MoodState,
    now_felt: Pad,
    appraisal: Appraisal,
    situation: Situation,
    settings: Settings,
    *,
    is_small_talk: bool,
) -> tuple[Episode, ...]:
    """Return the open episodes after a moment: one extended, one opened, or no change."""
    need, kind = _need_behind(situation, state.episodes), situation.event.kind
    if need is None and appraisal.importance >= settings.episode_importance:
        need = _need_that_hurts(situation, appraisal, settings, is_small_talk=is_small_talk)
    for place, episode in enumerate(state.episodes):
        if episode.need != need or (need is None and episode.event_kind != kind):
            continue
        rest = settings.temperament
        changes: dict[str, object] = {"end": now_felt, "importance": max(episode.importance, appraisal.importance)}
        if now_felt.distance(rest) > episode.peak.distance(rest):
            changes |= {"peak": now_felt, "facts": _facts_about(situation, need)}
        return (*state.episodes[:place], episode.model_copy(update=changes), *state.episodes[place + 1 :])
    if appraisal.importance < settings.episode_importance:
        return state.episodes
    if need is None and (kind in _NO_CAUSE or _is_sad_relief(situation, appraisal, settings)):
        return state.episodes  # nightfall or good news is not the cause of a bad feeling
    if need is None and is_small_talk:
        return state.episodes  # something else makes this moment grave, not what was said in it
    opened = Episode(
        id=f"{situation.time.isoformat()}-{need or kind}",
        cause=_cause(situation, need),
        need=need,
        event_kind=kind if need is None or need in situation.event.needs[:1] else EventKind.NEED_UNMET,
        facts=_facts_about(situation, need),
        started=situation.time,
        before=lasting(state),
        peak=now_felt,
        end=now_felt,
        importance=appraisal.importance,
    )
    return (*state.episodes, opened)


def close_episodes(
    state: MoodState,
    body: BodyState | None,
    now: datetime,
    settings: Settings,
) -> tuple[MoodState, tuple[Episode, ...]]:
    """Close the episodes that are over.

    An episode of a need is over when that need is known to be met. When the need cannot be known any more, it is over
    once its own feeling is weaker than `episode_floor`. Any other is over when its own feeling,
    or everything the plant feels, is weaker than `episode_floor`.

    Returns:
        The state faded to `now` with the episodes still open, and the closed ones with `ended` and `end`
    """
    state = faded(state, now, settings)
    feeling, rest = lasting(state), settings.temperament

    def is_over(episode: Episode) -> bool:
        if episode.need is not None:
            state_now = next((one for one in body.needs if one.need == episode.need), None) if body else None
            if state_now and state_now.reliable:
                return _is_met(state_now)  # None by night for light: it does not apply, so nothing has ended
            return episode.end.distance(rest) < settings.episode_floor  # not known any more, as with a dead sensor
        return min(episode.end.distance(rest), feeling.distance(rest)) < settings.episode_floor

    closed = tuple(episode.model_copy(update={"ended": now, "end": feeling}) for episode in state.episodes if is_over(episode))
    still_open = tuple(episode for episode in state.episodes if not is_over(episode))
    return state.model_copy(update={"episodes": still_open}), closed
