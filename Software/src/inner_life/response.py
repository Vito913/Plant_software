"""The plant's words: what the language model is told, what it may answer, and when the plant speaks by itself."""

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
import re
from typing import Final, Literal, NamedTuple
from zoneinfo import ZoneInfo

from . import claims as made_up
from .config import Comfort, Settings
from .emotions import CLEAR_SIDE, MILD, SIDES, describe
from .knowing import NOT_YET, subjects
from .opinions import SOMEONE
from .ports import LanguageModel, ServiceError
from .reasons import ago, quoted, straight
from .talk import for_ears_of, goes_on, in_group, in_order, in_view_of, to_whom
from .types import Appraisal, Episode, Event, EventKind, Exchange, LifeState, ModelReply, Pad, RecalledMemory, Reply, Situation

PROMPTS: Final = Path(__file__).resolve().parents[2] / "_shared" / "inner-life"

# What each part can add to the urge to speak by itself; together they never pass 1
STRENGTH_SHARE: Final = 0.4
CHANGE_SHARE: Final = 0.3
WAITING_SHARE: Final = 0.5
TOUCH_SHARE: Final = 0.4
WAITING_HALF_HOURS: Final = 6.0  # an unmet need reaches half its share after this long
QUIET_HALF_HOURS: Final = 2.0  # after speaking, half of the urge is back after this long

NUMBERS_AND_CODE: Final = r"\d|`"
MACHINE_TALK: Final = r"\bAIs?\b|\b(?i:artificial intelligence|language model|chatbot|computer program|software|algorithm)\b"
FORBIDDEN: Final = re.compile(f"{NUMBERS_AND_CODE}|{MACHINE_TALK}")
FORBIDDEN_IN_ANSWERS: Final = re.compile(NUMBERS_AND_CODE)  # a person who asks what it is gets an honest answer
# Words that pull at somebody to stay, answer or give. Nothing says them unasked, and never as somebody leaves
PULLING: Final = (
    r"\b(?i:(?:don'?t|do not) (?:go|leave)|please stay|stay (?:a|with|here|longer)|leav(?:e|ing) me|abandon\w*|without you|"
    r"you never|"
    r"why (?:don'?t|didn'?t|haven'?t) you (?:come|answer|write|visit)|forg[eo]t(?:ten)? (?:about )?me|nobody (?:cares|loves|comes)|"
    r"i(?:'ll| will| might) (?:die|suffer|wither)|your fault|ga niet weg|blijf alsjeblieft|laat me niet|zonder jou|"
    r"(?:mij|me) vergeten|jouw schuld|je komt nooit)\b"
)
FORBIDDEN_UNASKED: Final = re.compile(PULLING)
FORBIDDEN_AT_EVENTS: Final = re.compile(f"{FORBIDDEN.pattern}|{PULLING}")  # nobody asked for these words either
FORBIDDEN_AT_GOODBYE: Final = re.compile(
    rf"{NUMBERS_AND_CODE}|{PULLING}|\?|"
    r"\b(?i:miss(?:ing)? you|lonely|alone|sad|come back|until you|thirsty|dry|hurts?|suffer\w*|"
    r"mis je|eenzaam|alleen|verdriet\w*|kom (?:\w+ )?terug|tot(?:dat)? (?:je|jij|jullie)|dorst|droog|pijn)\b",
)
# What cannot follow a name, so that "soil38%" stays a measurement
NO_MEASURE: Final = r"(?!\w|\s*[%°]|[.,]\d|\s+(?:percent|procent|degrees|graden|lux)\b)"
# A name that somebody typed: letters before a digit, as in Vito913, anna_92 and ben.b2, or one digit for a letter, as in b3n.
# No measurement passes for one, such as 20C, pH7, soil38C or soil38.5
_LETTER: Final = r"[^\W\d_]"
HANDLE: Final = re.compile(
    rf"(?<!\w)(?:{_LETTER}(?:[._]?{_LETTER}){{2,}}[._]?|{_LETTER}{{2}}_|{_LETTER}(?=\d{_LETTER}))"
    rf"\d++(?!(?:c|f|lx|lux|percent|procent)\b)\w*(?:\.{_LETTER}\w*)*{NO_MEASURE}",
    re.IGNORECASE,
)
SAY_AGAIN: Final = (
    "You answered with the words below, but they hold a number, code or talk of being a program. "
    "Say it again as yourself, without those."
)
SAY_KINDER: Final = (
    "You answered with the words below, but they would make somebody feel guilty, or hold them back. Nobody owes you anything. "
    "Say it again without that."
)
SAY_GOODBYE_AGAIN: Final = "You answered with the words below. Say goodbye in a few words. Ask nothing, and mention nothing that you lack."
GOODBYE: Final = "Bye."  # when its own words, twice, would hold somebody back
# To somebody in need of help when the model gives no words. It promises nothing
HELP: Final = {
    "English": "I heard you. If you are in danger, call somebody who can help right now.",
    "Dutch": "Ik heb je gehoord. Als je in gevaar bent, bel dan nu iemand die kan helpen.",
}
DUTCH: Final = re.compile(r"\b(?:ik|mijn|mij|mezelf|hij|zij|ze|een|niet|suïcid\w*|zelf(?:moord|doding)\w*)\b", re.IGNORECASE)
GONE: Final = "They asked you to forget something, and it is gone now. Confirm that in a few words, without saying what it was."
NOT_KNOWN: Final = "They asked you to forget something that you do not know, or no longer. Say so in a few words."
NOT_CLEAR: Final = (
    "They asked you to forget something, but you did not understand what, so you still know it. Say so, and ask which thing they mean. "
    "The page has a Forget button beside each thing too."
)
type Forgot = Literal["gone", "unknown", "unclear"]
type Beside = Literal["now", "later"]  # it joins in with others: at once, or with a question to everybody that nobody answered
BACKGROUND: Final = "What you notice now. It is background, so leave it out unless they ask about it or it just changed:"
OWN_VIEWS: Final = "Where you stand on this yourself, from your own notes:"
OF_ITS_DAY: Final = (
    "Something from your own day that they do not know yet. If their words leave room, mention it in a few words, as anybody tells how "
    "the day was. Otherwise leave it out:"
)
SAID: Final = "What you said about this in earlier talks, oldest first. The last one is where you stood most recently:"
CLAIMED: Final = (
    "They tell you what you said before. Check that against your own words here. If it is not there, you do not remember saying it: "
    "say so, and do not explain what you meant by it."
)
CHECK: Final = (
    "You were about to say the words below. They touch on something that you talked about before; what you said then stands above them. "
    "If they fit with that, give the same words again. If they do not, stay with what you said, or say openly that you see it "
    "differently now. Give only the words you say."
)
YOUR_OWN_WORDS: Final = "Those were your words, not theirs. Give your own reason for them, or say that you have none."
OWN_WAY: Final = "How you have come to want to talk, when it fits here:"
WANTS: Final = "What you want to do now, in answer to them:"
UNCHANGED: Final = "Nothing has clearly changed yet. That takes weeks or months."
PICTURED: Final = "How you picture the room you live in, guessed from what you sense. You have never seen it:"
SILENCE: Final = re.compile(r"^\W*silence\W*$|^\W*\(silence\)", re.IGNORECASE)  # how the model says that it does not answer
LINE_KEPT: Final = 400  # characters of an earlier line of a talk
# Each until this hour
PARTS_OF_DAY: Final = (
    (5, "early at night"),
    (12, "in the morning"),
    (18, "in the afternoon"),
    (23, "in the evening"),
    (24, "late at night"),
)


class Guard(NamedTuple):
    """What an answer may not do, beside what holds for all of them. `again` asks the model once more, `instead` is said when that fails."""

    is_broken: Callable[[str], bool]
    again: str
    instead: str


@cache
def read_prompt(file: str, part: str) -> str:
    """Return the text under `## Prompt: <part>` in a file of _shared/inner-life/.

    Raises:
        KeyError: If the file has no such part
    """
    _, *parts = re.split(r"^## Prompt: (.+)$", (PROMPTS / file).read_text(encoding="utf-8"), flags=re.MULTILINE)
    return dict(zip(parts[::2], map(str.strip, parts[1::2]), strict=True))[part]


def feeling_in_words(feeling: Pad) -> str:
    """Describe a feeling without numbers, such as "strongly frightened (very unpleasant, very stirred up, powerless)"."""
    if feeling.size < MILD:
        return describe(feeling)  # its sides already
    sides = [
        f"{'very ' if abs(value) >= 0.5 else ''}{names[value > 0]}"
        for value, names in zip(feeling.values, SIDES, strict=True)
        if abs(value) >= CLEAR_SIDE
    ]
    return f"{describe(feeling)} ({', '.join(sides)})" if sides else describe(feeling)


# A time of day or a stretch of time, as in "3am", "7:30" and "8 minute songs". The number is the first group that holds something
IN_TIME: Final = (
    r"(?:\s*(?:am|pm|o'?clock|uur)\b|\s+(?:in the (?:morning|afternoon|evening)|at night|'?s (?:ochtends|middags|avonds|nachts))\b|"
    r"[ -]?(?:second|minute|min|hour|day|week|month|year|seconde|minuut|minuten|dag|dagen|weken|maand|maanden|jaar)(?:s|en)?\b)"
)
TIME_TYPED: Final = re.compile(rf"(?<![\w.,:])(?:(\d{{1,2}}:\d\d)(?!\w)|(\d{{1,3}}){IN_TIME})", re.IGNORECASE)


def names_in(state: LifeState, *more: str | None) -> set[str]:
    """Return the names of everybody whom the plant knows or talked with, and `more`."""
    lines = (*state.talk, *state.exchanges)
    return {name for name in (*(one.name for one in state.opinions), *(line.who for line in lines), state.talks_with, *more) if name}


def _names_as_words(state: LifeState, *more: str | None) -> frozenset[str]:
    return frozenset(word for name in names_in(state, *more) for word in name.casefold().split())


def without_names(text: str, names: Iterable[str], typed: str = "") -> str:
    """Return a text to check for forbidden words, in which names that hold a digit, such as "chach1", are "somebody".

    A name has to begin with a letter, so that nobody can call themselves "20 degrees" to have a measurement said.

    Args:
        text: What the plant says or wants to say
        names: Whom it knows
        typed: What the person wrote. A handle in it, such as "Vito913", may be said back, and so may a time, such as "3am"
    """
    text = _without_times(straight(text), straight(typed))
    known = {straight(" ".join(name.split())) for name in names if name.strip()[:1].isalpha()}
    known = {name for name in known if any(letter.isdigit() for letter in name)}.union(HANDLE.findall(straight(typed)))
    if not known:
        return text
    longest_first = "|".join(re.escape(name) for name in sorted(known, key=len, reverse=True))
    return re.sub(rf"(?<!\w)(?:{longest_first}){NO_MEASURE}", "somebody", text, flags=re.IGNORECASE)


def _without_times(text: str, typed: str) -> str:
    """Put "some time" for each time whose number they typed as a time themselves. Any other number can be a measurement."""
    numbers = {found[1] or found[2] for found in TIME_TYPED.finditer(typed)}
    return TIME_TYPED.sub(lambda found: "some time" if (found[1] or found[2]) in numbers else found[0], text) if numbers else text


def respond(  # noqa: PLR0914 - one value for each thing that an answer is held to
    situation: Situation,
    feeling: Pad | None,
    recalled: Sequence[RecalledMemory],
    state: LifeState,
    *,
    model: LanguageModel,
    settings: Settings,
    reasons: Sequence[str] = (),
    changed: Sequence[str] | None = None,
    opinion: Sequence[str] = (),
    may_be_silent: bool = False,
    name: str | None = None,
    facts: Sequence[str] = (),
    on_mind: str | None = None,
    leaves: bool = False,
    needs_help: bool = False,
    forgot: Forgot | None = None,
    language: str | None = None,
    manner: Sequence[str] = (),
    room: Sequence[str] = (),
    is_overheard: bool = False,
    beside: Beside | None = None,
    impulses: Sequence[str] | None = None,
    views: Sequence[str] = (),
    way: str | None = None,
    shows_itself: bool = True,
    meant: str | None = None,
    said: Sequence[str] = (),
    look_up: Callable[[str], Sequence[str]] | None = None,
    is_claimed: bool = False,
    of_its_day: str | None = None,
    claims: made_up.Claims | None = None,
    joke: str | None = None,
    looks: str | None = None,
    guard: Guard | None = None,
    in_game: bool = False,
) -> Reply:
    """Let the plant say something about this moment.

    Args:
        situation: What happens now
        feeling: The one current feeling; None leaves every mention of feelings out
        recalled: Memories that surfaced
        state: Holds open episodes, the talk that goes on, and what was noticed
        model: Writes the words
        settings: Holds how much of the talk is given
        reasons: Where the feeling comes from, in neutral sentences
        changed: How it differs from when it began and through what; None unless a person asks about that
        opinion: What it thinks of whom or what this is about, and why
        may_be_silent: It is hurt by this person, and may choose not to answer
        name: What people call the plant
        facts: What this person told about their own life
        on_mind: Something that it has told nobody yet
        leaves: This person says goodbye
        needs_help: This person is in trouble, so they get a fixed line when the model gives no words
        forgot: What came of it that they asked it to forget something; None when they did not ask
        language: The language of their newest words, by its English name
        manner: How much it feels like talking, as directions for this answer
        room: How it pictures its room, only when the talk is about that
        is_overheard: Others can read the answer too
        beside: The words were said to others, and it joins in. It may choose silence then, and gets one try
        impulses: What it wants to do with the words, as directions; None when it is told only what it feels
        views: What it thinks about the subject by itself
        way: How it wants to talk, from what it found out about that by itself
        said: What it said about the subject in earlier talks
        is_claimed: They tell what it said before, which can be wrong
        look_up: Finds more of that for a draft, which is then gone over once
        of_its_day: Something that happened to it since they last talked, which it may mention
        claims: Finds what a draft makes up, which is then said once more without it; None leaves that out
        joke: Something that they laugh about together, on which it may play
        meant: Its own earlier words that they ask about with a short "why"
        looks: The photo that they hold up shows the plant itself: how it looked before
        guard: Checks the draft of a move in a game
        in_game: The answer is a move in a game
        shows_itself: False leaves out its body, its feeling and where that comes from, since the talk is about something else

    Returns:
        Reply: `text` is None, with the reason, when the model gave nothing that can be said
    """
    parts = {
        "in a talk": situation.event.kind is EventKind.CHAT and beside is None,
        "joining in": beside is not None,
        "in a game": in_game,
        "with feelings": feeling is not None and shows_itself,
        "with impulses": bool(impulses),
        "with its own notes": bool(views or way),
        "with what it said before": bool(said),
        "with an opinion": bool(opinion),
        "was wrong": any(NOT_YET in line for line in opinion),
        "as they leave": leaves,
        "may stay silent": may_be_silent,
        "asked how it has changed": changed is not None,
        "where others read along": is_overheard,
        "about its room": bool(room),
    }
    called = [f"People call you {name}."] if name else []
    wanted = [read_prompt("persona.md", part) for part, is_wanted in parts.items() if is_wanted]
    system = "\n\n".join([read_prompt("persona.md", "always"), *called, *wanted])
    prompt = _moment_in_words(situation, feeling, recalled, state, settings, reasons, changed, opinion, (facts, on_mind, forgot, room),
                              shows_itself=shows_itself, with_month=impulses is not None, is_open=is_overheard)
    prompt += f"\n\n{_listed(OWN_VIEWS, views)}" if views else ""
    prompt += f"\n\n{OWN_WAY} {way}" if way else ""
    prompt += f"\n\n{OF_ITS_DAY}\n- {of_its_day}" if of_its_day else ""
    prompt += f"\n\n{joke}" if joke else ""
    prompt += f"\n\n{_listed(SAID, said)}" if said else ""
    prompt += f"\n\n{looks}" if looks else ""
    if situation.event.message is not None:
        prompt += f"\n\n{_words_now(situation.event, state, beside, is_quoted=bool(impulses) and not meant, is_open=is_overheard)}"
    if meant:
        prompt += f" They ask about what you said yourself just before: {quoted(meant, LINE_KEPT)} {YOUR_OWN_WORDS}"
    prompt += f" {CLAIMED}" if is_claimed else ""
    prompt += f" Answer in {language}." if language else ""
    prompt += f"\n\n{WANTS} {' '.join(impulses)}" if impulses else ""
    prompt += f"\n\n{' '.join(manner)}" if manner else ""
    is_asked = situation.event.kind is EventKind.CHAT
    forbidden = FORBIDDEN_AT_GOODBYE if leaves else FORBIDDEN_IN_ANSWERS if is_asked else FORBIDDEN_AT_EVENTS
    names, theirs = names_in(state, situation.event.who, name), in_view_of(situation.event.who, state.talk, is_open=is_overheard)
    typed = "\n".join([*(line.text for line in theirs if line.speaker == "person"), situation.event.message or ""])
    in_need = HELP["Dutch" if (language or _guessed(situation.event.message)) == "Dutch" else "English"] if needs_help else None

    def without_words(why: str, by: str | None = None) -> Reply:
        return Reply(text=in_need, reason=f"no words: {why}", model=by)

    of_them = () if is_overheard else (*facts, *reasons)  # where others read along, it is not to bring up what they told of their life
    told = (*situation.fact_texts, *opinion, *of_them, *views, *room, *filter(None, (way, of_its_day, on_mind, joke, looks)))
    claims = claims.with_given(told) if claims and not (leaves or needs_help) else None
    wrong: tuple[made_up.Claim, ...] = ()
    try:
        answer, text = _first_draft(model, system, prompt, is_awaited=is_asked and beside is None and guard is None)
        if (may_be_silent or beside) and SILENCE.match(text):
            why, kind = ("it had nothing to add", None) if beside else ("it is hurt and chose not to answer", "hurt")
            return Reply(text=None, reason=why, model=answer.model, kind=kind)
        wrong = claims.found(text) if claims and text else ()
        more = look_up(text) if text and look_up and not (leaves or needs_help) else ()
        checked = without_names(text, names, typed)
        is_bad = forbidden.search(checked) is not None and (beside is None or bool(more or wrong))  # no call for a remark's numbers alone
        again = _what_is_wrong(text, checked if is_bad else None, guard, leaves=leaves, is_asked=is_asked)
        draft = text
        if more or wrong or again:  # everything in one request, since each one takes time and money. After it words are only cut
            answer, text = _gone_over(model, system, prompt, more, wrong, again, answer, text)
    except ServiceError as error:
        return without_words(str(error))
    fixed = ""
    if guard and (not text or guard.is_broken(text) or forbidden.search(without_names(text, names, typed))):
        text, fixed = guard.instead, "a fixed line of the game"
    if not text:
        return without_words("the model answered with nothing", answer.model)
    if forbidden.search(without_names(text, names, typed)):

        def allowed(words: str) -> str:
            return " ".join(one for one in re.split(r"(?<=[.!?])\s+", words) if not forbidden.search(without_names(one, names, typed)))

        text = allowed(text) or allowed(draft)  # what was fine the first time, before nothing at all
        if not text and is_asked and beside is None and not (leaves or needs_help):  # rare, and worse than a third call: no answer
            text = allowed(_gone_over(model, system, prompt, (), wrong, SAY_AGAIN, answer, draft)[1])
        if needs_help:  # what was left out can be a number to call
            text = f"{text} {in_need}".strip()
        why = "words that it may not say" if not is_asked else "numbers, code or talk of being a program"
        if leaves:
            return Reply(text=text or in_need or GOODBYE, reason="words that would hold somebody back left out", model=answer.model)
        if not text:
            return without_words(f"only {why}", answer.model)
        return _taken_back(Reply(text=text, reason=f"sentences with {why} left out", model=answer.model), claims, wrong)
    return _taken_back(Reply(text=text, reason=fixed, model=answer.model), claims, wrong)


def _taken_back(reply: Reply, claims: made_up.Claims | None, wrong: Sequence[made_up.Claim]) -> Reply:
    """Take out what it still makes up, unless nothing would be left to say, and keep for the owner what came of it."""
    if claims is None or not reply.text:
        return reply
    text, came_of_it = reply.text, made_up.SAID_AGAIN
    if still := claims.found(text):
        text, is_left = claims.left_out(text)
        came_of_it = made_up.LEFT_OUT if is_left else made_up.LEFT_IN
    elif not wrong:
        return reply
    note = made_up.for_the_owner((*wrong, *still), came_of_it)
    return reply.model_copy(update={"text": text, "reason": "; ".join(filter(None, (reply.reason, note)))})


def _what_is_wrong(text: str, checked: str | None, guard: Guard | None, *, leaves: bool, is_asked: bool) -> str | None:
    """Return with what words a draft is asked for once more; None when it can stay. `checked` is given when it holds forbidden words."""
    pulls = checked is not None and not is_asked and FORBIDDEN_UNASKED.search(checked)
    again = SAY_GOODBYE_AGAIN if leaves else SAY_KINDER if pulls else SAY_AGAIN
    if guard and guard.is_broken(text):
        return guard.again if checked is None else f"{guard.again} {again}"
    return None if checked is None else again


def _guessed(message: str | None) -> str:
    """Tell English from Dutch by a few plain words, for when no model named the language."""
    return "Dutch" if DUTCH.search(message or "") else "English"


def urge(state: LifeState, appraisal: Appraisal | None, situation: Situation, now: datetime, settings: Settings) -> float:  # noqa: ARG001
    """Return how much the plant wants to speak by itself, 0 to 1.

    It follows from the situation and the time alone, never from an earlier urge, so calling it more often changes nothing.

    Args:
        state: The state from before this moment, otherwise no change of feeling can be seen
        appraisal: The new feeling, if any
        situation: What happens now
        now: The present time
        settings: Not used yet; part of the shared signature
    """
    strength = change = 0.0
    if appraisal:
        before = Pad.clipped(*(a + b for a, b in zip(state.mood.emotion.values, state.mood.mood.values, strict=True)))
        strength = appraisal.strength
        change = min(1.0, appraisal.feeling.distance(before))
    needs = [need for need in situation.body.needs if need.reliable] if situation.body else []
    waiting = max(
        ((1 - need.comfort) * _share_after(need.unmet_hours, WAITING_HALF_HOURS) for need in needs if need.comfort is not None),
        default=0.0,
    )
    silence = (
        (1 - STRENGTH_SHARE * strength)
        * (1 - CHANGE_SHARE * change)
        * (1 - WAITING_SHARE * waiting)
        * (1 - TOUCH_SHARE * (situation.event.kind is EventKind.TOUCHED))
    )
    wish = 1 - silence
    if state.spoken_times:
        wish *= _share_after((now - max(state.spoken_times)) / timedelta(hours=1), QUIET_HALF_HOURS)
    return wish


def may_speak(
    state: LifeState,
    urge: float,
    situation: Situation,
    now: datetime,
    *,
    comfort: Comfort,
    settings: Settings,
) -> tuple[bool, str]:
    """Decide whether the plant speaks in this moment, and why. A person is always answered."""
    if situation.event.kind is EventKind.CHAT:
        return True, "a person spoke to it"
    if urge < settings.speak_threshold:
        return False, "the urge to speak is too small"
    if who_just_left(state, now, settings):
        return False, "somebody just said goodbye"
    start, end = comfort.night_hours
    hour = now.astimezone(ZoneInfo(comfort.timezone)).hour
    if start <= hour < end or (start > end and (hour >= start or hour < end)):
        return False, "it is night"
    for hours, limit, name in ((1, settings.unprompted_per_hour, "hour"), (24, settings.unprompted_per_day, "day")):
        if sum(time > now - timedelta(hours=hours) for time in state.spoken_times) >= limit:
            return False, f"it already spoke enough this {name}"
    return True, "the urge to speak is strong enough"


def who_just_left(state: LifeState, now: datetime, settings: Settings) -> set[str]:
    """Return the keys of those who said goodbye so lately that they are left alone."""
    return {key for key, time in state.left.items() if now - time < timedelta(minutes=settings.left_alone_minutes)}


def may_reach_out(
    state: LifeState, now: datetime, *, is_night: bool, settings: Settings, to_somebody_else: bool = False,
) -> tuple[bool, str]:
    """Decide whether the plant may say something in its own time, and why not. A talk that goes on allows it at any hour.

    `to_somebody_else` is for somebody whom it knows and who did not just say goodbye.
    """
    if who_just_left(state, now, settings) and not to_somebody_else:
        return False, "they just said goodbye, so let them go"
    if state.unanswered >= settings.unanswered_most:
        return False, "nobody has answered what you said last, so wait for them"
    if goes_on(state, now, settings):
        return True, ""
    if is_night:
        return False, "it is night and people sleep"
    if sum(time > now - timedelta(days=1) for time in state.spoken_times) >= settings.reach_out_per_day:
        return False, "you already said enough today"
    return True, ""


def _share_after(hours: float, half_hours: float) -> float:
    """Grow from 0 towards 1, half of the way in every `half_hours`."""
    return 1 - 0.5 ** (max(0.0, hours) / half_hours)


def _first_draft(model: LanguageModel, system: str, prompt: str, *, is_awaited: bool) -> tuple[ModelReply, str]:
    """Let it write an answer, once more when that is empty and somebody waits for it."""
    answer = model.write(system, prompt)
    if is_awaited and not _bare(answer.text):
        answer = model.write(system, prompt)
    return answer, _bare(answer.text)


def _gone_over(
    model: LanguageModel, system: str, prompt: str, more: Sequence[str], wrong: Sequence[made_up.Claim], again: str | None,
    answer: ModelReply, text: str,
) -> tuple[ModelReply, str]:
    """Let it go over a draft once: with what it said before at hand, without what it made up, and without forbidden words.

    `again` is how to ask for the last. The draft stays when nothing comes of that, so whoever calls this has to check it still.
    """
    rules = f"\n\n{read_prompt('persona.md', 'with what it said before')}" if more and SAID not in prompt else ""
    asked = "\n\n".join(filter(None, (f"{_listed(SAID, more)}\n\n{CHECK}" if more else None, again))) or made_up.ONE_IS_WRONG
    without = f"\n\n{made_up.in_words(wrong)}" if wrong else ""
    try:
        second = model.write(f"{system}{rules}", f"{prompt}\n\n{asked}\n{quoted(text)}{without}")
    except ServiceError:
        return answer, text
    after = _bare(second.text)
    return (second, after) if after and not SILENCE.match(after) else (answer, text)


def _moment_in_words(
    situation: Situation,
    feeling: Pad | None,
    recalled: Sequence[RecalledMemory],
    state: LifeState,
    settings: Settings,
    reasons: Sequence[str],
    changed: Sequence[str] | None,
    opinion: Sequence[str],
    rest: tuple[Sequence[str], str | None, Forgot | None, Sequence[str]],
    *,
    shows_itself: bool = True,
    with_month: bool = False,
    is_open: bool = False,
) -> str:
    """Write the changing part of the prompt: now, the feeling and its reasons, what came before, and last the talk."""
    event, now = situation.event, situation.time
    facts, on_mind, forgot, room = rest
    happened = [fact.text for fact in event.facts]
    noticed = [text for text in situation.fact_texts if text not in happened]
    blocks = [
        f"It is {_time_in_words(now)}{f', in {_month_in_words(now)}' if with_month else ''}.",
        _listed("What just happened:", happened),
        _listed(
            BACKGROUND if event.message is not None else "What you notice now:",
            noticed or ([] if happened else ["nothing you can be sure of"]),
        ) if shows_itself else "",
    ]
    blocks.append(_listed(PICTURED, room))
    if feeling is not None and shows_itself:
        blocks += [
            f"What you feel now: {feeling_in_words(feeling)}.",
            _listed("Where that feeling comes from, as far as can be told:", reasons),
            _listed("What has stayed with you lately:", [_episode_in_words(episode, now) for episode in state.mood.episodes]),
        ]
    if changed is not None:
        blocks.append(_listed("How you have changed since the start, and through what:", changed or [UNCHANGED]))
    blocks.append(_listed(f"What you think of {'them' if event.message is not None else 'this'}, and why:", opinion))
    blocks.append(_listed("What they told you about their own life:", facts))
    # Without its body in the talk, only what it lived through with people has a place in it
    fitting = [item for item in recalled if shows_itself or item.memory.kind == "talk"]
    memories = [_memory_in_words(item, now, with_feeling=feeling is not None, names_it=shows_itself) for item in fitting]
    blocks.append(_listed("What you are reminded of, from before:", memories))
    if event.message is not None and not memories:
        blocks.append("Nothing from before this talk comes back to you now.")
    if not shows_itself:
        state = state.model_copy(update={"exchanges": tuple(line for line in state.exchanges if line.speaker != "surroundings")})
    blocks += _said_before(state, now, settings, event, is_open=is_open)
    if on_mind:
        blocks.append(f"You have told nobody yet, and may tell it if it fits: {quoted(on_mind)}")
    if forgot:
        blocks.append({"gone": GONE, "unknown": NOT_KNOWN, "unclear": NOT_CLEAR}[forgot])
    if event.message is None:
        blocks.append("Nobody asked you anything. Say what this moment brings up in you.")
    return "\n\n".join(block for block in blocks if block)


def _words_now(event: Event, state: LifeState, beside: Beside | None, *, is_quoted: bool = False, is_open: bool = False) -> str:
    """Tell the words that were just said, and to whom; with `is_quoted` also which line of its own a mere reaction is about."""
    if beside:
        says = "asked everybody this a while ago, and nobody has answered" if beside == "later" else f"says to {event.to or 'the others'}"
        return f"{event.who or 'A person'} {says}: {quoted(event.message or '')}"
    to = f" to {event.to}" if event.to else ""
    if talk := in_view_of(event.who, state.talk, is_open=is_open):
        name = event.who or "the person"
        follows = ", right after your last words" if talk[-1].speaker == "plant" and talk[-1] is state.talk[-1] else ""
        says = f"Now {name} says{to}{follows}: {quoted(event.message or '')}"
        # "Haha I love that" and "too long" name nothing
        if is_quoted and follows and not subjects(event.message or "", _names_as_words(state, event.who)):
            says += f"\n\nThey react to your last words, not to an earlier line of yours: {quoted(talk[-1].text, LINE_KEPT)}"
        return f"{says}\n\nAnswer that, as the next line of this talk."
    return f"{event.who or 'A person'} says{to or ' to you'}: {quoted(event.message or '')}\n\nAnswer them."


def _said_before(state: LifeState, now: datetime, settings: Settings, event: Event, *, is_open: bool = False) -> list[str]:
    """Return what was noticed before the talk, and the talk itself. Neither can push the other out."""
    who = event.who
    talk = in_view_of(who, in_order(state), is_open=is_open)
    names = {"person": "The person", "plant": "You", "surroundings": "Meanwhile, around you"}
    older = [line for line in for_ears_of(who, state.exchanges) if line not in talk]
    lines = [f"{ago(line.time, now)}, {_line(line, names | {'surroundings': 'around you', 'plant': 'you said'})}" for line in older]
    blocks = [_listed("Noticed and said before, oldest first:", lines[max(0, len(lines) - settings.exchanges_kept) :])]
    is_group = in_group(talk, *([who or SOMEONE] if event.message is not None else []))
    told: list[str] = []
    left = settings.talk_letters
    for line in reversed(talk):
        text = _line(line, names, is_group=is_group)
        left -= len(text)
        if left < 0:
            told.append("(what was said before this is left out)")
            break
        told.append(text)
    title = "The talk with this person so far"
    if is_group:
        title = "The talk so far of everybody who is here, and who says it to whom"
    return [*blocks, _listed(f"{title}, oldest line first:", told[::-1])]


def _line(line: Exchange, names: dict[str, str], *, is_group: bool = False) -> str:
    # What was noticed is written by code; everything else is somebody's words
    name = line.who if line.speaker == "person" and line.who else names[line.speaker]
    name += to_whom(line, "you") if is_group else ""
    return f"{name}: {line.text if line.speaker == 'surroundings' else quoted(line.text, LINE_KEPT)}"


def _time_in_words(now: datetime) -> str:
    return f"{now:%A}, {next(name for until, name in PARTS_OF_DAY if now.hour < until)}"


def _month_in_words(now: datetime) -> str:
    """Say roughly which time of the year it is, so that "in January" is known to be near or far."""
    part = "early" if now.day <= 10 else "the middle of" if now.day <= 20 else "late"
    return f"{part} {now:%B}"


def _episode_in_words(episode: Episode, now: datetime) -> str:
    return f"{episode.cause}; it began {ago(episode.started, now)}, and at its strongest you felt {feeling_in_words(episode.peak)}"


def _memory_in_words(recalled: RecalledMemory, now: datetime, *, with_feeling: bool, names_it: bool = True) -> str:
    """Tell a memory. Its story is written from a feeling, so without feelings only its facts are told. `names_it` names the feeling."""
    memory = recalled.memory
    facts = " ".join(memory.facts)
    if not with_feeling:
        return f"{ago(memory.time, now)}: {facts}"
    # A story marked as contradicting its feeling would bring back the wrong tone
    told = f" As you remember it: {quoted(memory.story)}" if memory.story and not memory.story_warning else ""
    if not names_it:
        return f"{ago(memory.time, now)}: {facts}{told}"
    felt = f"At its strongest it felt {feeling_in_words(memory.peak)}; at the end, {feeling_in_words(memory.end)}."
    return f"{ago(memory.time, now)}: {facts}{told} {felt}"


def _listed(title: str, lines: Sequence[str]) -> str:
    return "\n".join([title, *(f"- {line}" for line in lines)]) if lines else ""


def _bare(text: str) -> str:
    """Take away the space and quotes that a model may put around its words."""
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] == '"' and '"' not in text[1:-1]:
        text = text[1:-1].strip()
    return text
