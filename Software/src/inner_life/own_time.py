"""The plant's own time: awake without being asked, it does one thing after the other until it wants to sleep.

The environment and the plant take turns. The environment tells what there is and what came of the last act; the plant
answers with one act, in a fixed form. Code carries the act out and checks it, so the plant can wish for anything but do
only what is listed here. It ends its turn itself by sleeping, for as long as it likes within SHORTEST to LONGEST.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
import re
from typing import Any, Final, NamedTuple

from .config import Settings
from .fading import strength_now
from .knowing import (
    SAYS_SORRY,
    STILL_REGRETS,
    about_words,
    after_asking,
    after_saying_sorry,
    facts_in_words,
    gives_away,
    is_named,
    regret_left,
    words_of_names,
)
from .later import MAY_COME_BACK, in_words as left_open_in_words
from .opinions import (
    SOMEONE,
    Opinions,
    find,
    in_words,
    key_of,
    matches,
    says_again,
    stance,
    told_what_hurt,
)
from .ports import FormFiller, Group, ServiceError, Thing, World
from .reasons import ago, quoted, straight
from .response import (
    FORBIDDEN,
    FORBIDDEN_AT_EVENTS,
    FORBIDDEN_UNASKED,
    PICTURED,
    may_reach_out,
    names_in,
    read_prompt,
    who_just_left,
    without_names,
)
from .room import after_asking as after_asking_on_room, in_words as room_in_words
from .talk import goes_on, in_group, to_whom
from .talking import answered, let_go, waiting
from .trying import after_use, is_too_soon, what_it_learned
from .types import Act, Exchange, LeftOpen, LifeState, Memory, Opinion, OwnTurn, Sensor
from .wants import after_telling, in_words as wants_in_words

SHORTEST: Final = 1.0  # minutes of sleep
LONGEST: Final = 12 * 60.0
GO_ON_AFTER: Final = 1.0  # minutes, when it was not finished
ITSELF: Final = "You did this yourself:"
LINE_KEPT: Final = 500  # characters of what it writes or says
MEMORIES_TOLD: Final = 3
OPINIONS_TOLD: Final = 8
FACTS_OF: Final = 3  # people met last, of whom it is told what they said about their life
ANSWER_KEPT: Final = 500
SIDE_TALK_KEPT: Final = 8  # lines with each other plant
TURNS_TOLD: Final = 3

TO_ANSWER: Final = "Said to you while you wanted quiet, and not answered yet. You may come back to it now, once, or let it go:"

ACTS: Final[dict[str, str]] = {
    "look": "look at your body and surroundings once more",
    "remember": "let something come back: `text` says what about",
    "think_of": "go over what you know and think of somebody or something: `to` is the name",
    "make_up_mind": "put into words what you think of somebody or something: `to` is the name, `text` your view",
    "write": "write something down for yourself: `text`",
    "say": "say something to a person, or to another plant, without being asked: `to` is the name, or empty, `text` your words",
    "use": "use something around you: `to` is its name, `text` the state it should have",
    "sleep": "end this turn: `minutes` until you want to wake up, `text` why then",
}
GROUP_ACTS: Final[dict[str, str]] = {  # only where there is a group
    "react": "put an emoji on something that was said in the channel: `to` is its number, `text` the emoji",
    "poll": "ask everybody in the channel something, and hear tomorrow what most of them chose: `text` is the question and then "
    "two to five short answers, with a | before each",
    "show": "change the line under your name for some hours: `text`, a few words",
}
MOST_CHOICES: Final = 5
LONGEST_QUESTION, LONGEST_CHOICE, LONGEST_LINE = 200, 50, 60  # characters
FORM: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": list(ACTS)},
        "to": {"type": "string"},
        "text": {"type": "string"},
        "minutes": {"type": "number"},
    },
    "required": ["thought", "action", "to", "text", "minutes"],
    "additionalProperties": False,
}


class Surroundings(NamedTuple):
    """What the environment can tell, worked out before the turn.

    Attributes:
        now: The present, in the plant's timezone
        look: Neutral sentences about the body and what is around it, looked up again at each call
        feeling: The present feeling in words, None when feelings are off
        reasons: Where it comes from
        recall: Finds memories about a text
        is_night: People are asleep
        name: What people call the plant
        plants: Names of the other plants that can be reached
        ask_plant: Says something to one of them; returns whether it arrived, and the answer or why there is none
        learn_from: Learns from what another plant answered, given the name, what was said to it, and the answer
        measure: What the sensors say now, to compare it later with what followed a use
        group: People in a channel, whom it can reach without talking to one of them
        own_notes: What it thinks by itself
        made_up: Tells what words for somebody, or for nobody in particular, make up; None when that is nothing
        may_write: Whether it feels like writing to somebody unasked, or to nobody in particular, and why not
        left_open: What a talk left open, to which it may come back now
    """

    now: datetime
    look: Callable[[], Sequence[str]]
    feeling: str | None
    reasons: Sequence[str]
    recall: Callable[[str], Sequence[Memory]]
    is_night: bool
    name: str | None = None
    plants: tuple[str, ...] = ()
    ask_plant: Callable[[str, str], tuple[bool, str]] | None = None
    learn_from: Callable[[LifeState, str, str, str], LifeState] | None = None
    measure: Callable[[], dict[Sensor, float]] = dict
    may_write: Callable[[LifeState, str | None], tuple[bool, str]] = lambda _state, _name: (True, "")
    group: Group | None = None
    own_notes: Callable[[LifeState], Sequence[str]] = lambda _state: ()
    made_up: Callable[[LifeState, str | None, str], str | None] = lambda _state, _name, _text: None
    left_open: LeftOpen | None = None


class Result(NamedTuple):
    """What a turn did, and the state after it."""

    turn: OwnTurn
    state: LifeState


def take_turn(
    state: LifeState,
    around: Surroundings,
    *,
    mind: FormFiller,
    world: World,
    settings: Settings,
    earlier: Sequence[OwnTurn],
    may_go_on: Callable[[], bool],
) -> Result:
    """Let the plant do what it wants until it sleeps, has done `acts_most` things, or somebody needs it.

    Raises:
        ServiceError: The model could not answer the first time; nothing has been done then
    """
    acts: list[Act] = []
    wakes_at, why = around.now + timedelta(minutes=GO_ON_AFTER), "You were not finished."
    woke = state.wakes_because or "You woke up by yourself."
    called = f"People call you {around.name}.\n\n" if around.name else ""
    can_do, form, in_group = ACTS, FORM, ""
    if around.group:
        can_do, in_group = ACTS | GROUP_ACTS, f"{read_prompt('own_time.md', 'with a group')}\n\n"
        form = FORM | {"properties": FORM["properties"] | {"action": {"type": "string", "enum": list(can_do)}}}
    abilities = "\n".join(f"- {name}: {what}" for name, what in can_do.items())
    system = f"{read_prompt('own_time.md', 'own time')}\n\n{in_group}{called}{abilities}"
    while len(acts) < settings.acts_most and (not acts or may_go_on()):
        prompt = _environment(state, around, world, settings, earlier, woke, acts)
        try:
            wish = _Wish.read(mind.fill(system, prompt, form))
        except ServiceError:
            if not acts:
                raise
            break  # what is done is done, and is kept
        if wish.action == "sleep":
            minutes = max(SHORTEST, min(LONGEST, wish.minutes))
            wakes_at, why = around.now + timedelta(minutes=minutes), wish.text or "You wanted to look again."
            acts.append(Act(thought=wish.thought, action="sleep", text=wish.text, result=f"You sleep for {_minutes(minutes)}."))
            break
        if wish.action == "use" and (used := _used_now(acts)):
            is_done = False
            result = f"Nothing happened: the {wish.to} is as it was. You used the {used} just now. Sleep until you can feel what that did."
        else:
            is_for_group = around.group is not None and wish.action in GROUP_ACTS
            state, is_done, result = (
                _with_group(wish, state, around, around.group, settings) if is_for_group
                else _carry_out(wish, state, around, world, settings)
            )
        acts.append(Act(thought=wish.thought, action=wish.action, to=wish.to, text=wish.text, result=result, is_done=is_done))
    turn = OwnTurn(
        id=f"{around.now.isoformat()}-own-time", time=around.now, woke_because=woke, acts=tuple(acts), wakes_at=wakes_at, why=why,
    )
    return Result(turn, state.model_copy(update={"wakes_at": wakes_at, "wakes_because": why, "last_turn": around.now}))


def _used_now(acts: Sequence[Act]) -> str | None:
    """Return what it used in this turn; it can use only one thing in each."""
    return next((one.to for one in acts if one.action == "use" and one.is_done), None)


class _Wish(NamedTuple):
    thought: str
    action: str
    to: str
    text: str
    minutes: float

    @classmethod
    def read(cls, given: dict[str, Any]) -> "_Wish":
        def line(name: str) -> str:
            text = " ".join(str(given.get(name, "")).split())
            return text if len(text) <= LINE_KEPT else f"{text[:LINE_KEPT].rstrip()}…"

        action = given.get("action")
        minutes = given.get("minutes")
        return cls(
            line("thought"),
            action if action in ACTS | GROUP_ACTS else "look",
            line("to"),
            line("text"),
            float(minutes) if isinstance(minutes, int | float) and minutes == minutes else SHORTEST,  # noqa: PLR0124 - not a number
        )


# ---------- what the plant does ----------


def _carry_out(  # noqa: PLR0911 - one answer for each thing it can do
    wish: _Wish, state: LifeState, around: Surroundings, world: World, settings: Settings,
) -> tuple[LifeState, bool, str]:
    """Do one thing; return the state after it, whether it worked, and what the environment answers."""
    now = around.now
    match wish.action:
        case "remember" if wish.text:
            found = around.recall(wish.text)[:MEMORIES_TOLD]
            told = " ".join(f"{ago(one.time, now)}: {one.story or ' '.join(one.facts)}" for one in found)
            return state, True, told or "Nothing comes back."
        case "think_of" if wish.to:
            known = find(state.opinions, wish.to)
            told = " ".join([*in_words(known, now, settings), *_facts(known, now)]) if known else ""
            return state, True, told or f"You know nothing of {wish.to}."
        case "make_up_mind" if wish.to and wish.text:
            if (known := find(state.opinions, wish.to)) is None:
                return state, False, f"You know nothing of {wish.to}, so there is nothing to make up your mind about."
            if _is_told_by_another(state, wish.text, wish.to):  # they get to hear what it thinks of them
                return state, False, "Not kept: somebody else told you that about their own life. It is no part of what you think of them."
            opinions: Opinions = tuple(one.model_copy(update={"view": wish.text}) if one is known else one for one in state.opinions)
            return state.model_copy(update={"opinions": opinions}), True, "That is what you think of it now."
        case "write" if wish.text:
            diary = (*state.diary, Exchange(time=now, speaker="plant", text=wish.text))
            kept = diary[max(0, len(diary) - settings.diary_kept) :]
            return state.model_copy(update={"diary": kept}), True, "It is written down."
        case "say" if wish.text:
            plant = next((name for name in around.plants if key_of(name) == key_of(wish.to)), None) if wish.to else None
            return _say_to_plant(plant, wish.text, state, around) if plant else _say(wish, state, around, settings)
        case "use" if wish.to:
            thing = next((one for one in world.things() if one.name.casefold() == wish.to.casefold()), None)
            if thing is None:
                return state, False, f"There is no {wish.to} here."
            wanted = next((one for one in thing.states if one.casefold() == wish.text.casefold()), None)
            if wanted is None:
                return state, False, f"The {thing.name} can only be: {', '.join(thing.states)}."
            if thing.now is not None and thing.now.casefold() == wanted.casefold():
                return state, False, f"The {thing.name} is {wanted} already."
            if is_too_soon(state, thing, wanted, now):
                return state, False, "You did that a moment ago. Wait and see what follows."
            measured = around.measure()
            is_done, told = world.use(thing.name, wanted)
            if is_done:
                state = after_use(state, thing, wanted, now, measured)
                noticed = (*state.exchanges, Exchange(time=now, speaker="surroundings", text=f"{ITSELF} {told}"))
                state = state.model_copy(update={"exchanges": noticed[max(0, len(noticed) - settings.exchanges_kept) :]})
            return state, is_done, told
        case "look":
            return state, True, " ".join(around.look()) or "Nothing you can be sure of."
    return state, False, "Something was missing, so nothing happened."


def _say(wish: _Wish, state: LifeState, around: Surroundings, settings: Settings) -> tuple[LifeState, bool, str]:
    now, just_left = around.now, who_just_left(state, around.now, settings)
    known = find(state.opinions, wish.to) if wish.to and key_of(wish.to) != key_of(None) else None
    is_free = known is not None and known.kind in {"person", "plant"} and key_of(wish.to) not in just_left
    calls = any(re.search(rf"\b{re.escape(key)}\b", wish.text.casefold()) for key in just_left)  # one page is read by everybody
    may, why = may_reach_out(state, now, is_night=around.is_night, settings=settings, to_somebody_else=is_free and not calls)
    if may:
        may, why = around.may_write(state, _addressed(state, wish.to, now, settings))
    if not may:
        return state, False, f"Not said: {why}."
    if why := why_unsaid(state, wish.to, wish.text, now, settings):
        return state, False, f"Not said: {why}"
    if FORBIDDEN_UNASKED.search(straight(wish.text)):
        return state, False, "Not said: it would make somebody feel guilty, or hold them back. Nobody owes you anything."
    if FORBIDDEN.search(without_names(wish.text, names_in(state, around.name, *around.plants))):
        return state, False, "Not said: it held a number, code or talk of being a program. Say it in plain words."
    if why := around.made_up(state, _addressed(state, wish.to, now, settings), wish.text):
        return state, False, f"Not said: {why}"
    line = unasked(state, wish.to, wish.text, now, settings)
    update: dict[str, Any] = {"unanswered": state.unanswered + 1}
    if goes_on(state, now, settings) and key_of(wish.to or state.talks_with) == key_of(state.talks_with):
        update["talk"] = (*state.talk, line)[-settings.talk_lines_kept :]
    else:
        heard = (*state.exchanges, line)
        update |= {"exchanges": heard[max(0, len(heard) - settings.exchanges_kept) :], "spoken_times": (*state.spoken_times, now)}
    state = after_unasked(state, wish.to, wish.text, now, settings).model_copy(update=update)
    state = answered(state, wish.to, now) if wish.to else let_go(state)
    return state, True, "It is said. Nobody has answered yet."


def _with_group(
    wish: _Wish, state: LifeState, around: Surroundings, group: Group, settings: Settings,
) -> tuple[LifeState, bool, str]:
    """Do one of the things that reach people in a channel; as `_carry_out`."""
    if not wish.text:
        return state, False, "Something was missing, so nothing happened."
    if wish.action == "react":
        return state, *group.react(wish.to.strip(" .#"), wish.text)
    if wish.action == "poll":
        return _ask_all(wish, state, around, group, settings)
    if why := _why_not_for_all(state, wish.text) or ("it has to be shorter" if len(wish.text) > LONGEST_LINE else None):
        return state, False, f"Not shown: {why}."
    group.show(wish.text)
    return state, True, "It stands under your name now."


def _why_not_for_all(state: LifeState, text: str) -> str | None:
    """Tell why words cannot stand where everybody reads them, None when they can."""
    if FORBIDDEN_AT_EVENTS.search(without_names(text, names_in(state))):
        return "it held a number, code, talk of being a program, or something that would make somebody feel guilty"
    return "somebody told you that about their own life" if _told_of(state, text) else None


def _ask_all(wish: _Wish, state: LifeState, around: Surroundings, group: Group, settings: Settings) -> tuple[LifeState, bool, str]:
    """Ask everybody something. The question is said as any other words, so all that holds for those holds for it too."""
    question, *choices = [part.strip() for part in wish.text.split("|")]
    choices = list(dict.fromkeys(filter(None, choices)))
    if not (question and 2 <= len(choices) <= MOST_CHOICES):
        return state, False, "Not asked: give a question and two to five answers that differ, with a | before each."
    if len(question) > LONGEST_QUESTION or max(map(len, choices)) > LONGEST_CHOICE:
        return state, False, "Not asked: the question or an answer has to be shorter."
    if why := group.why_no_question() or next(filter(None, (_why_not_for_all(state, one) for one in (question, *choices))), None):
        return state, False, f"Not asked: {why}."
    state, is_said, told = _say(wish._replace(to="", text=question), state, around, settings)
    if not is_said:
        return state, False, told
    group.ask(question, tuple(choices))
    return state, True, "It is asked. You hear tomorrow what they chose."


def _addressed(state: LifeState, to: str, now: datetime, settings: Settings) -> str | None:
    """Return the name of whoever unasked words are for: who is meant, or who is talking with it. None is nobody in particular."""
    return to or (state.talks_with if goes_on(state, now, settings) else None)


def _listeners(state: LifeState, to: str, text: str, now: datetime, settings: Settings) -> list[Opinion]:
    """Return those whom unasked words can be about: whoever they are for, else everybody, or those whose hurt they describe."""
    if name := _addressed(state, to, now, settings):
        return [known] if (known := find(state.opinions, name)) else []
    people = [one for one in state.opinions if one.kind == "person"]
    return [one for one in people if any(matches(text, it.what) for it in (*one.hurts, *one.regrets))] or people


def _is_to(one: Opinion, to: str, text: str, *, is_need: bool) -> bool:
    """Tell whether unasked words name somebody, so that "it hurts" is about them. Said of an unmet need it never is."""
    return not is_need and ((bool(to) and key_of(to) == key_of(one.name)) or is_named(text, {one.name}))


def _told_of(state: LifeState, text: str, to: str | None = None) -> list[Opinion]:
    """Return the people whose life a text tells something of. `to` is whom it is for."""
    people, names = [one for one in state.opinions if one.kind == "person" and one.known], words_of_names(state.opinions)
    return [one for one in people if gives_away(text, one, names, is_to_them=bool(to) and key_of(to) == key_of(one.name))]


def _is_told_by_another(state: LifeState, text: str, to: str) -> bool:
    """Tell whether a text for or about one person tells something of the life of another.

    What both told is no secret between them, so its words count only when the text names the other.
    """
    known = find(state.opinions, to)
    names = words_of_names(state.opinions)
    shared = names.union(*(about_words(one.text) for one in known.known)) if known else names
    others = [one for one in state.opinions if one.kind == "person" and one.known and key_of(one.name) != key_of(to)]
    return any(gives_away(text, one, names if is_named(text, {one.name}) else shared) for one in others)


def why_unsaid(state: LifeState, to: str, text: str, now: datetime, settings: Settings, *, is_need: bool = False) -> str | None:
    """Tell why unasked words are not said: they repeat a hurt or a sorry, or tell what somebody else told. None when they may.

    `is_need` is for words at an event about an unmet need.
    """
    people = _listeners(state, to, text, now, settings)
    if any(says_again(one, text, is_to_them=_is_to(one, to, text, is_need=is_need)) for one in people):
        return "you have told them that this hurt. Leave it now, unless they come back to it."
    if SAYS_SORRY.search(straight(text)):
        left = [[it for it in one.regrets if regret_left(it, now, settings) >= STILL_REGRETS] for one in people]
        if any(regrets and all(it.said_sorry for it in regrets) for regrets in left):
            return "you have said sorry already. Let it rest."
    name, owners = _addressed(state, to, now, settings), {key_of(one.name) for one in _told_of(state, text)}
    is_of_another = key_of(name) not in owners or _is_told_by_another(state, text, name) if name else len(owners) > 1
    if owners and is_of_another:
        return "somebody else told you that about their own life. It stays between you and them."
    return None


def unasked(state: LifeState, to: str, text: str, now: datetime, settings: Settings) -> Exchange:
    """Return unasked words as a line. What can tell something of a person's life is kept as being between the plant and them."""
    name = _addressed(state, to, now, settings)
    owners = _told_of(state, text, name)
    name = name or (owners[0].name if owners else None)
    is_personal = key_of(name) in {key_of(one.name) for one in owners}
    return Exchange(time=now, speaker="plant", text=text, who=name, is_personal=is_personal)


def _say_to_plant(name: str, text: str, state: LifeState, around: Surroundings) -> tuple[LifeState, bool, str]:
    """Say something to another plant and wait for its answer. Nobody is woken by that, so it can be at night too."""
    if FORBIDDEN.search(without_names(text, names_in(state, around.name, *around.plants))):
        return state, False, "Not said: it held a number, code or talk of being a program. Say it in plain words."
    if _told_of(state, text):
        return state, False, "Not said: a person told you that about their own life. It is not for another plant."
    if around.ask_plant is None:
        return state, False, f"{name} cannot be reached."
    is_answered, answer = around.ask_plant(name, text)
    if not is_answered:
        return state, False, " ".join(answer.split())[:ANSWER_KEPT] or f"{name} did not answer."
    state = after_telling(state, text)
    if around.learn_from:
        state = around.learn_from(state, name, text, answer)
    return state, True, f"{name}, another plant, answers: {quoted(answer, ANSWER_KEPT)}"


def after_unasked(state: LifeState, to: str, text: str, now: datetime, settings: Settings, *, is_need: bool = False) -> LifeState:
    """Keep what unasked words did, to all whom they can be about. `is_need` as in `why_unsaid`."""
    people = {one.name: _is_to(one, to, text, is_need=is_need) for one in _listeners(state, to, text, now, settings)}
    return after_own_words(state, people, text, now, settings)


def after_own_words(state: LifeState, people: Mapping[str | None, bool], text: str, now: datetime, settings: Settings) -> LifeState:
    """Keep what the plant's own words did: it told what hurt, said sorry, asked how something went, or told its news.

    `people` are the names of those who hear it, None for somebody without one, and whether the words are meant for them.
    """
    opinions = state.opinions
    for name, is_to_them in people.items():
        opinions = told_what_hurt(opinions, name, text, is_to_them=is_to_them)
        if known := find(opinions, name):
            new = after_asking(after_saying_sorry(known, text, now, settings), text, now)
            opinions = tuple(new if one is known else one for one in opinions)
    room = after_asking_on_room(state.room, text, now)
    return after_telling(state.model_copy(update={"opinions": opinions, "room": room}), text)


def with_side_talk(state: LifeState, name: str, lines: Sequence[Exchange]) -> LifeState:
    """Keep the last lines with another plant, apart from the talk with people."""
    return state.model_copy(update={"side_talks": {**state.side_talks, key_of(name): tuple(lines[-SIDE_TALK_KEPT:])}})


# ---------- what the environment tells ----------


def _is_unguarded(line: Exchange, state: LifeState) -> bool:
    """Tell whether a line is personal while no fact of that person is known, so that nothing would stop the plant from passing it on."""
    speaker = find(state.opinions, line.who) if line.is_personal else None
    return line.is_personal and not (speaker and speaker.known)


def _environment(
    state: LifeState,
    around: Surroundings,
    world: World,
    settings: Settings,
    earlier: Sequence[OwnTurn],
    woke: str,
    acts: Sequence[Act],
) -> str:
    now = around.now
    known = sorted(state.opinions, key=lambda one: one.last, reverse=True)[:OPINIONS_TOLD]
    names = {"person": "A person", "plant": "You", "surroundings": "Meanwhile"}
    is_group = in_group(state.talk[-8:])

    def speaker(line: Exchange) -> str:
        name = line.who if line.speaker == "person" and line.who else names[line.speaker]
        return f"{name}{to_whom(line, 'you')}" if is_group else name

    talk = [
        f"{ago(line.time, now)}, {speaker(line)}: {quoted(line.text, 300)}"
        for line in state.talk[-8:]
        if not (line.is_private or _is_unguarded(line, state))
    ]
    noticed = [f"{ago(line.time, now)}: {_said_to(line)}{line.text}" for line in state.exchanges if not line.is_private]
    past = [f"{ago(one.time, now)}: {'; '.join(_did(act) for act in one.acts)}" for one in earlier[-TURNS_TOLD:]]
    back = None if any(act.action == "say" and act.is_done for act in acts) else around.left_open
    may, why_not = may_reach_out(state, now, is_night=around.is_night, settings=settings, to_somebody_else=back is not None)
    unanswered = [
        f"{ago(line.time, now)}, {line.who or 'a person'}: {quoted(line.text, 300)}" for line in waiting(state, now) if not line.is_private
    ]
    if may:
        to = back.who if back else None if unanswered else _addressed(state, "", now, settings)
        may, why_not = around.may_write(state, to)
    used = _used_now(acts)
    blocks = [
        f"It is {now:%A}, {now:%H:%M}. You are awake. You wanted to be, because: {woke}",
        _listed("Your body and what is around it:", around.look()),
        _listed(PICTURED, room_in_words(state.room, now)),
        f"What you feel now: {around.feeling}." if around.feeling else "",
        _listed("Where that comes from:", around.reasons),
        _listed("What you want now, the strongest first:", wants_in_words(state, now, settings)),
        _listed("What you think yourself, from your own notes:", around.own_notes(state)),
        _listed("Who and what you know:", [_known(one, now, settings) for one in known]),
        _listed("What people told you about their own life:", [
            f"{one.name}, {fact}" for one in [one for one in known if one.known][:FACTS_OF] for fact in _facts(one, now)
        ]),
        _listed("The last talk, oldest line first:", talk) or "Nobody is talking with you.",
        _listed(TO_ANSWER, unanswered) if may else "",
        _listed(MAY_COME_BACK, [left_open_in_words(back, now)]) if back and may else "",
        *(_group_in_words(around.group) if around.group else ()),
        _listed("Noticed and said lately:", noticed),
        f"Speaking to people: {'you can now' if may else f'not now, because {why_not}'}.",
        f"Other plants you can talk with, also at night: {', '.join(around.plants)}." if around.plants else "",
        _listed("What you can use:", [_thing(one) for one in world.things()] if used is None else [])
        or (f"You used the {used} just now, so nothing else can be used until you have slept and felt what it did." if used else "")
        or "There is nothing here that you can use. You can ask a person.",
        _listed("What you saw when you used something:", what_it_learned(state)),
        _listed("What you wrote down before:", [f"{ago(line.time, now)}: {line.text}" for line in state.diary]),
        _listed("Your last times awake:", past),
        _listed("What you did in this turn, and what came of it:", [_told(act) for act in acts]),
        "What do you do now? Choose one thing.",
    ]
    return "\n\n".join(block for block in blocks if block)


def _group_in_words(group: Group) -> tuple[str, ...]:
    why_not = group.why_no_question()
    said = group.said()
    return (
        _listed("Said in the channel lately, each with its number:", said),
        f"Emoji that you can give: {' '.join(group.emoji())}" if said else "",
        f"Asking everybody something: {f'not now, because {why_not}' if why_not else 'you can, if you wonder about something'}.",
    )


def _said_to(line: Exchange) -> str:
    return f"you said{f' to {line.who}' if line.who else ''} " if line.speaker == "plant" else ""


def _facts(opinion: Opinion, now: datetime) -> list[str]:
    """Tell what somebody said about their own life, without what they asked to keep: here it could reach others."""
    return list(facts_in_words(opinion, now, with_secrets=False)[:2])


def _known(opinion: Opinion, now: datetime, settings: Settings) -> str:
    name = "somebody without a name" if opinion.name == SOMEONE else opinion.name
    view = f"; you thought: {quoted(opinion.view, 160)}" if opinion.view else ""
    kind = {"event": "something that happens; you ", "plant": "another plant; "}.get(opinion.kind, "")
    return f"{name}: {kind}{_YOU.get(stance(opinion, now, settings), 'not sure yet')}{view}"


_YOU: Final = {
    "offended": "they offended you",
    "holds a grudge": "you hold a grudge",
    "torn": "you are torn",
    "hardly knows them": "you hardly know them",
    "hardly knows it": "hardly know it",
    "trusts them": "you trust them",
    "likes it": "like it",
    "distrusts them": "you do not trust them",
    "dislikes it": "dislike it",
}


def _thing(thing: Thing) -> str:
    return f"{thing.name}: {thing.what}. It can be: {', '.join(thing.states)}.{f' Now: {thing.now}.' if thing.now else ''}"


def _did(act: Act) -> str:
    return f"{act.action}{f' ({act.to})' if act.to else ''}{f' {quoted(act.text, 80)}' if act.text else ''}"


def _told(act: Act) -> str:
    return f"{_did(act)} -> {act.result}"


def _minutes(minutes: float) -> str:
    return f"{round(minutes)} minutes" if minutes < 90 else f"about {round(minutes / 60)} hours"


def _listed(title: str, lines: Sequence[str]) -> str:
    return "\n".join([title, *(f"- {line}" for line in lines)]) if lines else ""


def about(text: str, memories: Sequence[Memory], likeness: Sequence[float], now: datetime, settings: Settings) -> list[Memory]:
    """Return the memories that are about a text, the closest and strongest first."""
    words = {word for word in text.casefold().split() if len(word) > 3}

    def score(memory: Memory, alike: float) -> float:
        told = f"{' '.join(memory.facts)} {memory.story}".casefold()
        return (alike + 0.3 * any(word in told for word in words)) * min(1.0, 0.5 + strength_now(memory, now, settings) / 2)

    ranked = sorted(zip(memories, likeness, strict=True), key=lambda one: score(*one), reverse=True)
    found: dict[str, Memory] = {}
    for memory, alike in ranked:
        if score(memory, alike) >= settings.strength_floor + 0.1:
            found.setdefault(memory.id, memory)  # a memory shared by several people comes up as that of one of them
    return list(found.values())
