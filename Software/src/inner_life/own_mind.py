"""What the plant thinks by itself: small notes that it writes, links, changes and lets go of. Limits and reasons: MATH.md, 9k.

It begins with none. About once a day, when nobody talks with it, it looks back at its talks and may change a few notes. Nothing that
is said changes a note at once, so nobody can put a view into it. In a talk, the notes that are about the subject come up by
themselves, with one that they are linked to; that costs no extra call.

Code guards only what a note may not hold: people, what they told about their life, numbers and code, and words that pull at somebody.
What it thinks is its own.
"""

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
import re
from typing import Any, Final, NamedTuple, get_args
import unicodedata

from .config import Settings
from .knowing import FORGOTTEN, JUST_SAID, gives_away, is_named, parts_of_name, words_of_names
from .opinions import SOMEONE, key_of
from .ports import FormFiller
from .reasons import quoted, straight
from .response import FORBIDDEN_AT_EVENTS, names_in, read_prompt, without_names
from .types import Act, Heard, LifeState, Link, Moment, Note, NoteKind, Opinion, OwnMind, PastView, Reply

NAME_LONGEST, TEXT_LONGEST, WHY_LONGEST, HOW_LONGEST, WORD_LONGEST = 40, 220, 320, 40, 30  # characters
WORDS_MOST: Final = 8
LINKS_MOST: Final = 4
WHY_FEWEST: Final = 5  # words
PAST_KEPT: Final = 6  # earlier versions of a note
GONE_KEPT: Final = 12
FORM_TOKENS: Final = 1200

TALKS_TOLD: Final = 30  # exchanges to look back at
TALKS_DAYS: Final = 7  # further back it does not look
LINE_TOLD: Final = 200
SAD: Final = -0.2  # their mood from which a talk was about them and is no matter for its own notes
TROUBLE_LASTS: Final = timedelta(minutes=30)  # so long after it, what they and the plant say can still be about that
ANSWERED_WITHIN: Final = timedelta(minutes=10)
TO_THEM: Final = re.compile(r"\b(?:you|your|yours|je|jij|jou|jouw|jullie|u|uw)\b", re.IGNORECASE)
NOT_TOLD: Final = "(something about them)"

SUBJECTS: Final = frozenset({"thing", "belief"})  # come up with their subject
MOST_BROUGHT_UP: Final = 2
SAME_REASON: Final = 5  # words in a row that two reasons may not share
WAY_CHANCE: Final = 0.35  # how often a way of talking comes to mind
SHOWN_BY_ITSELF: Final = 8

# That something came up in a talk tells how a note began, not why it thinks so
NO_REASON: Final = re.compile(
    r"\b(?:(?:was|were|when|been|being|got) asked|asked (?:me|about|for|to|whether|what|if)|"
    r"i (?:just |already )?(?:said|picked|chose|named|answered|told|mentioned|joked|replied)|came up|in (?:a|the|our|my) talks?|"
    r"(?:somebody|someone) (?:asked|told me|said|mentioned|brought))\b|^asked\b",
    re.IGNORECASE,
)
# What a body in a pot cannot have done. "I have never eaten" is true and may stay
_DID: Final = r"eaten|ate|tasted|drunk|drank|watched|played|visited|travell?ed|smelled|smelt|cooked|swum"
CLAIMS_TO_HAVE: Final = re.compile(
    rf"\bi(?:'ve| have| had)?(?: (?:once|just|already|often|always|even|really))? (?:{_DID})\b|"
    r"\b(?:when|whenever|if|after|before) i (?:eat|taste|drink|watch|play|smell|cook|travel|swim)\b|"
    r"\bi (?:just|only|mostly|usually) (?:eat|drink|watch|play)\b|"
    r"\bi find\b[^.;]{0,40}\b(?:hard|easy|easier|harder) to (?:sit through|watch|play|eat|drink)\b|"
    r"\b(?:tastes?|smells?)\b[^.;]{0,30}\b(?:to|for) me\b|\b(?:smaakt|ruikt|proeft) (?:me|mij|voor mij)\b|"
    r"\bik (?:heb|had)\b[^.;]{0,30}\b(?:gegeten|geproefd|gedronken|gespeeld|gekookt)\b",
    re.IGNORECASE,
)
NO_NEW_NOTE: Final = "You wrote a new note lately, so write no new one now: it would not be kept. You can still change or drop one."
# It has a body in a pot and hears people talk. It can judge a game or a dish, but not from having played or tasted it
MADE_UP: Final = re.compile(
    r"\bi(?:'ve| have| had)?(?: (?:once|always|often|already|just|only|really|even|still|usually|sometimes|also))* "
    r"(?:ate|eat|eaten|tast(?:e|ed)|drank|drink|drunk|cook(?:ed)?|watch(?:ed)?(?! the light)|saw|seen|"
    r"read|tried|visit(?:ed)?|travel(?:l?ed)?|"
    r"play(?:ed)?(?! (?:with|along|on|down)\b))\b|"
    r"\b(?:when|whenever|if|after|every time|each time) i (?:lose|lost|win|won)\b|"
    r"\bwhen i was (?:in|at|on) (?:a|an|the)\b|"
    r"\bmy (?:last|first|own|favou?rite) (?:\w+ )?(?:game|match|round|loss|win|meal|bite|sip|trip|visit)\b|"
    r"\bmy (?:tongue|mouth|taste buds|stomach|teeth|eyes|ears|nose)\b|"
    r"\b(?:tastes?|smells?|flavou?r|sharpness|sweetness|bitterness|sourness)\b[^.]{0,40}\b(?:to|for|hits?|bothers?) me\b|"
    r"\b(?:giv|throw|hand)\w* me\b[^.]*\bto (?:face|fight|beat|explore|build|play|eat|taste|watch)\b",
    re.IGNORECASE,
)
# Words that are in talks about anything, so that they would bring up a note all the time
TOO_GENERAL: Final = frozenset(
    """
    people person somebody someone everybody thing things something anything stuff time times day days week year today life world way good
    bad better best great nice real right wrong like love hate think thought know want need feel feeling make talk talking say said ask
    question answer work new old big small long short fast slow always never more less most much many
    mensen mens iemand iedereen ding dingen iets tijd dag dagen week jaar vandaag leven wereld goed slecht beter beste leuk mooi echt
    houden vinden denken weten willen voelen maken praten zeggen vraag antwoord nieuw oud groot klein lang kort snel langzaam altijd
    nooit meer minder
    """.split(),  # noqa: SIM905
)

FORM: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "do": {"type": "string", "enum": ["keep", "drop"]},
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": list(get_args(NoteKind.__value__))},
                    "text": {"type": "string"},
                    "words": {"type": "array", "items": {"type": "string"}},
                    "links": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"how": {"type": "string"}, "to": {"type": "string"}},
                            "required": ["how", "to"],
                            "additionalProperties": False,
                        },
                    },
                    "why": {"type": "string"},
                },
                "required": ["do", "name", "kind", "text", "words", "links", "why"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["changes"],
    "additionalProperties": False,
}


class BroughtUp(NamedTuple):
    """What of its own notes comes to mind with some words.

    Attributes:
        views: Notes about the subject, as sentences
        way: How it wants to talk, None when that does not come to mind
        names: Which notes these are
        told: The names of the views among them, without the linked ones
    """

    views: tuple[str, ...] = ()
    way: str | None = None
    names: frozenset[str] = frozenset()
    told: tuple[str, ...] = ()


# ---------- in a talk ----------


def _plain(text: str) -> str:
    return unicodedata.normalize("NFC", straight(text)).casefold()


def _forms(word: str) -> set[str]:
    """Return a word with its usual plurals, or its singular: story and stories, bus and buses, boek and boeken."""
    singles = {word}
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        singles.add(word[:-1])
    if len(word) > 4 and word.endswith("ies"):
        singles.add(f"{word[:-3]}y")
    if len(word) > 5 and word.endswith("en"):
        singles.add(word[:-2])
    found = set(singles)
    for one in singles:
        found.add(f"{one}s")
        if re.search(r"(?:s|x|z|ch|sh)$", one):
            found.add(f"{one}es")
        if re.search(r"[^aeiou]y$", one):
            found.add(f"{one[:-1]}ies")
        if len(one) > 3:
            found.add(f"{one}en")
    return found


def _match(note: Note, text: str) -> int:
    """Return how many letters of a text are about the subject of a note; 0 when it is about something else."""
    if note.kind not in SUBJECTS:
        return 0
    words = {form for word in (note.name, *note.words) for form in _forms(_plain(word))}
    pattern = "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))
    return max((len(one) for one in re.findall(rf"(?<!\w)(?:{pattern})(?!\w)", _plain(text))), default=0)


def _find(mind: OwnMind, name: str) -> Note | None:
    return next((one for one in mind.notes if key_of(one.name) == key_of(name)), None)


def in_words(note: Note, mind: OwnMind) -> str:
    """Tell a note with the first one that it is linked to, and why it thinks so."""
    others = [(link.how, other.text) for link in note.links if (other := _find(mind, link.to))]
    linked = f" ({others[0][0]}: {others[0][1]})" if others else ""
    return f"{note.text}{linked} Your reason: {note.why}"


def brought_up(
    mind: OwnMind, text: str, chance: Callable[[str], float], *, since: datetime | None = None, is_about_it: bool = False,
    is_open: bool = False, asks_why: bool = False,
) -> BroughtUp:
    """Return what comes to mind with words. Other notes are not told, because it would push them into the talk.

    Args:
        mind: Its notes
        text: The words
        chance: A number from 0 to 1 for a key, the same each time
        since: When this talk began; what came to mind in it already does not do so again
        is_about_it: The words are about itself
        is_open: They leave it to the plant what to talk about
        asks_why: They ask why, so that what it told in its last answer comes to mind again, with its reason
    """
    if asks_why:
        just_told = [one for one in mind.notes if key_of(one.name) in mind.just_told]
        meant = [one for one in mind.notes if _match(one, text)] or just_told
        if meant:
            key = key_of(meant[0].name)
            return BroughtUp((in_words(meant[0], mind),), None, frozenset({key}), (key,))
    fresh = [one for one in mind.notes if since is None or one.used is None or one.used < since]
    # The closest to the subject first, then what it thought of last
    matches = [(size, one.changed, place) for place, one in enumerate(fresh) if (size := _match(one, text))]
    found = [fresh[place] for *_, place in sorted(matches, reverse=True)[:MOST_BROUGHT_UP]]
    if not found and is_open:
        found = _one_of([one for one in fresh if one.kind in SUBJECTS], chance("view"))
    elif not found and is_about_it:
        found = _one_of([one for one in fresh if one.kind == "self"], chance("self"))
    ways = _one_of([one for one in fresh if one.kind == "way"], chance("which way")) if chance("way") < WAY_CHANCE else []
    linked = {key_of(link.to) for note in found for link in note.links[:1]}
    names = {key_of(one.name) for one in (*found, *ways)} | linked
    return BroughtUp(tuple(in_words(one, mind) for one in found), ways[0].text if ways else None, frozenset(names),
                     tuple(key_of(one.name) for one in found))


def _one_of(notes: Sequence[Note], chance: float) -> list[Note]:
    return [notes[min(len(notes) - 1, int(chance * len(notes)))]] if notes else []


def fit_to_tell(mind: OwnMind, people: Iterable[Opinion], names: frozenset[str]) -> OwnMind:
    """Return the notes without those that match what somebody told about their life after the note was written."""
    told = [one for one in people if one.known]
    fit = tuple(note for note in mind.notes if not any(gives_away(f"{note.name}. {note.text} {note.why}", one, names) for one in told))
    return mind if len(fit) == len(mind.notes) else mind.model_copy(update={"notes": fit})


def after_use(mind: OwnMind, notes_told: BroughtUp, now: datetime) -> OwnMind:
    """Keep which notes came to mind with its last answer, so that they do not fade and it can say why."""
    used = notes_told.names
    if not used:
        return mind.model_copy(update={"just_told": ()}) if mind.just_told else mind
    notes = tuple(one.model_copy(update={"used": now}) if key_of(one.name) in used else one for one in mind.notes)
    return mind.model_copy(update={"notes": notes, "just_told": notes_told.told})


def by_itself(mind: OwnMind) -> tuple[str, ...]:
    """Tell the notes that are most alive, for its own time."""
    alive = sorted(mind.notes, key=_last, reverse=True)[:SHOWN_BY_ITSELF]
    return tuple(f"{one.name}: {in_words(one, mind)}" for one in alive)


def _last(note: Note) -> datetime:
    return max(note.changed, note.used or note.changed)


# ---------- looking back ----------


def seen_from(state: LifeState, now: datetime) -> datetime:
    """Return from when on it has not looked back at its talks yet."""
    earliest = now - timedelta(days=TALKS_DAYS)
    return max(earliest, state.own_mind.seen_until) if state.own_mind.seen_until else earliest


def seen_to(now: datetime) -> datetime:
    """Return until when it looks back. What was said just now can still be called a secret."""
    return now - JUST_SAID


def is_time(state: LifeState, now: datetime, settings: Settings) -> bool:
    """Tell whether it is long enough ago that it looked back."""
    last, again_at = state.own_mind.looked_back, state.own_mind.again_at
    if again_at and now < again_at:
        return False
    return last is None or now - last >= timedelta(hours=settings.look_back_hours)


def talks_in_words(
    moments: Sequence[Moment], state: LifeState, after: datetime, until: datetime, *, is_plant: Callable[[str | None], bool],
) -> tuple[str, ...]:
    """Tell what was said in its talks, without who said it and without anything of their own life.

    The liveliest ones are told when there were many, in the order in which they were said. Only those
    `after` one time and `until` another are told; `moments` hold more, because trouble before and "that is a secret" behind it count.
    """
    people = [one for one in state.opinions if one.kind == "person"]
    names = words_of_names(state.opinions)
    fit = [
        one for one in moments
        if after < one.time <= until and not is_plant(one.situation.event.who) and is_for_notes(one, people, names)
        and not is_beside_trouble(one, moments)
    ]
    told = sorted(sorted(fit, key=_liveliness, reverse=True)[:TALKS_TOLD], key=lambda one: one.time)
    return tuple(_exchange(one, moments) for one in told)


def is_for_notes(moment: Moment, people: Sequence[Opinion], names: frozenset[str]) -> bool:
    """Tell whether an exchange holds nothing of anybody's own life or trouble, so that it may be told to others."""
    message, heard, reply = moment.situation.event.message, moment.heard, moment.reply
    if not (message and heard and reply and reply.text) or FORGOTTEN in {message, reply.text}:
        return False
    if moment.is_game or moment.situation.event.seen or heard.asks_to_forget or heard.problem:
        return False
    is_theirs = (
        heard.is_personal or heard.is_secret or heard.is_private or heard.facts or heard.needs_help or heard.may_need_help
        or heard.their_mood <= SAD
    )
    return not is_theirs and not any(gives_away(text, one, names) for one in people for text in (message, reply.text))


def is_beside_trouble(moment: Moment, moments: Sequence[Moment]) -> bool:
    """Tell whether the same person was in trouble or told something private just before, or called it a secret right after."""
    who = key_of(moment.situation.event.who)
    for one in moments:
        if one.heard is None or key_of(one.situation.event.who) != who:
            continue
        heard, later = one.heard, one.time - moment.time
        if timedelta(0) < later <= JUST_SAID and (heard.is_secret or heard.asks_to_forget):
            return True
        is_grave = heard.is_private or heard.is_secret or heard.needs_help or heard.may_need_help or heard.their_mood <= SAD
        if is_grave and timedelta(0) < -later <= TROUBLE_LASTS:
            return True
    return False


def _liveliness(moment: Moment) -> float:
    heard = moment.heard or Heard()
    return heard.interest + heard.fun + heard.surprise + heard.tease + abs(heard.effect)


def _exchange(moment: Moment, moments: Sequence[Moment]) -> str:
    said = quoted(moment.situation.event.message or "", LINE_TOLD)
    reply = moment.reply or Reply(text=None)
    # Said with what they told about their life at hand, also in another language than that is kept in
    is_about_them = reply.is_personal and TO_THEM.search(reply.text or "")
    answer = NOT_TOLD if is_about_them else quoted(reply.text or "", LINE_TOLD)
    return f"Somebody: {said} You: {answer} {_landed(moment, moments)}"


def _landed(moment: Moment, moments: Sequence[Moment]) -> str:
    """Tell how its words were taken, going by the next ones of the same person."""
    who = key_of(moment.situation.event.who)
    after = next((
        one.heard for one in moments
        if one.heard and moment.time < one.time <= moment.time + ANSWERED_WITHIN and key_of(one.situation.event.who) == who
    ), None)
    if after is None:
        return "Nothing came after that."
    if after.offence >= 0.3 or after.own_fault >= 0.3 or after.effect <= -0.3:
        return "That was taken badly."
    if after.fun >= 0.4 or after.tease >= 0.4:
        return "They joked on."
    if after.effect >= 0.3:
        return "They liked that."
    return "They went on with interest." if after.interest >= 0.5 else "They went on."


def look_back(
    state: LifeState, talks: Sequence[str], feeling: str | None, now: datetime, *, model: FormFiller, settings: Settings, name: str | None,
) -> tuple[LifeState, tuple[Act, ...]]:
    """Let it change its notes; return the state after that, and what it did.

    Raises:
        ServiceError: The model could not answer; nothing has changed then
    """
    mind = _without_faded(state.own_mind, now, settings)
    before = {key_of(one.name) for one in mind.notes}
    lines = [f"{one.name} ({one.kind}): {one.text}{_links(one)} You wrote why: {one.why}" for one in mind.notes]
    has_new = any(now - one.first < timedelta(days=settings.new_note_days) for one in mind.notes)
    blocks = [
        "\n- ".join(["Your notes now:", *lines]) if lines else "You have no notes yet.",
        "\n- ".join(["Said in your talks since you last looked back, oldest first:", *talks]),
        f"What you feel now: {feeling}." if feeling else "",
        NO_NEW_NOTE if has_new else "",
        "What do you want to change in your notes, if anything?",
    ]
    called_so = f"\n\nPeople call you {name}." if name else ""
    system = f"{read_prompt('own_mind.md', 'looking back')}{called_so}"
    given = model.fill(system, "\n\n".join(filter(None, blocks)), FORM, max_tokens=FORM_TOKENS).get("changes")
    wishes = [_Wish.read(one) for one in given if isinstance(one, dict)] if isinstance(given, list) else []
    wishes = wishes[: settings.note_changes_most]
    # A note can link to one that is written after it
    to_come = {key_of(one.name) for one in wishes if one.does_keep and why_not(one, state, name) is None}
    acts = []
    for wish in wishes:
        known = _find(mind, wish.name)
        if wish.does_keep and known and known.text == wish.text:
            continue  # it only said so again
        new = [one for one in mind.notes if key_of(one.name) not in before]
        rests = any(now - one.first < timedelta(days=settings.new_note_days) for one in mind.notes if key_of(one.name) in before)
        if wish.does_keep and known is None and (rests or len(new) >= settings.new_notes_most) and not why_not(wish, state, name):
            acts.append(Act(thought="", action="change_mind", result="Not kept: a new note can wait. You wrote one lately.", is_done=False))
            continue
        if wish.does_keep and (same := _same_reason(wish, mind)) and not why_not(wish, state, name):
            result = f"Not kept: you gave that reason for {same} already. Find what is particular here."
            acts.append(Act(thought="", action="change_mind", result=result, is_done=False))
            continue
        mind, act = _changed(mind, wish, state, to_come, now, settings, name)
        acts.append(act)
    if not acts:
        acts.append(Act(thought="", action="look_back", result="You looked back, and left your notes as they are."))
    there = {key_of(one.name) for one in mind.notes}
    notes = tuple(one.model_copy(update={"links": tuple(link for link in one.links if key_of(link.to) in there)}) for one in mind.notes)
    mind = mind.model_copy(update={"notes": notes, "looked_back": now, "seen_until": seen_to(now), "again_at": None})
    return state.model_copy(update={"own_mind": mind}), tuple(acts)


def after_failing(state: LifeState, now: datetime, settings: Settings) -> LifeState:
    """Let it try again in some hours, with the same talks."""
    again_at = now + timedelta(hours=settings.look_back_again_hours)
    return state.model_copy(update={"own_mind": state.own_mind.model_copy(update={"again_at": again_at})})


class _Wish(NamedTuple):
    does_keep: bool
    name: str
    kind: NoteKind
    text: str
    words: tuple[str, ...]
    links: tuple[Link, ...]
    why: str

    @classmethod
    def read(cls, given: dict[str, Any]) -> "_Wish":
        def line(value: object) -> str:
            return " ".join(str(value or "").split())

        words, links, kind = given.get("words"), given.get("links"), given.get("kind")
        found = [line(one) for one in words] if isinstance(words, list) else []
        pairs = [(line(one.get("how")), line(one.get("to"))) for one in links if isinstance(one, dict)] if isinstance(links, list) else []
        return cls(
            given.get("do") != "drop",
            line(given.get("name")),
            kind if kind in get_args(NoteKind.__value__) else "thing",
            line(given.get("text")),
            tuple(dict.fromkeys(one for one in found if 2 <= len(one) <= WORD_LONGEST and one.casefold() not in TOO_GENERAL))[:WORDS_MOST],
            tuple(Link(how=how, to=to) for how, to in pairs if how and to and len(how) <= HOW_LONGEST)[:LINKS_MOST],
            line(given.get("why")),
        )


def _why_unfit(wish: _Wish) -> str | None:
    """Tell what is wrong with a note by itself, whoever it knows."""
    if not (wish.name and wish.text and wish.why):
        return "it needs a name, a view and a reason"
    if len(wish.name) > NAME_LONGEST or len(wish.text) > TEXT_LONGEST or len(wish.why) > WHY_LONGEST:
        return "it has to be shorter"
    if len(wish.why.split()) < WHY_FEWEST or NO_REASON.search(straight(wish.why)):
        return "that tells how it came up, not why you think so"
    told = straight(f"{wish.text} . {wish.why}")
    if CLAIMS_TO_HAVE.search(told) or MADE_UP.search(told):
        return "it tells of something that you never did, tasted or saw. Say what the thing itself is like"
    return None


def why_not(wish: _Wish, state: LifeState, name: str | None = None) -> str | None:
    """Tell why a note may not be kept, None when it may. This is about harm and what is made up, never about taking a side."""
    if why := _why_unfit(wish):
        return why
    whole = " . ".join([wish.name, wish.text, wish.why, *wish.words, *(f"{one.how} {one.to}" for one in wish.links)])
    own = parts_of_name(name) if name else set()
    others = [one for one in state.opinions if one.kind in {"person", "plant"} and not (name and key_of(one.name) == key_of(name))]
    if any(is_named(straight(whole), parts_of_name(one.name) - own) for one in others if one.name != SOMEONE):
        return "it names somebody, and what you think of them is kept elsewhere"
    names = words_of_names(state.opinions)
    if any(gives_away(whole, one, names) for one in others if one.kind == "person"):
        return "somebody told you that about their own life"
    if FORBIDDEN_AT_EVENTS.search(without_names(whole, names_in(state, name))):
        return "it held a number, code, talk of being a program, or something that would make somebody feel guilty"
    return None


def _changed(
    mind: OwnMind, wish: _Wish, state: LifeState, to_come: set[str], now: datetime, settings: Settings, name: str | None,
) -> tuple[OwnMind, Act]:
    before = _find(mind, wish.name) if wish.name else None

    def act(action: str, result: str, *, is_done: bool = True) -> Act:
        # What may not be kept in a note is not kept here either
        shown = {"thought": wish.why, "to": wish.name, "text": wish.text} if is_done else {"thought": ""}
        return Act(action=action, result=result, is_done=is_done, **shown)

    if not wish.does_keep:
        if before is None:
            return mind, act("let_go_of", "There is no such note.", is_done=False)
        rest = tuple(one for one in mind.notes if one is not before)
        wish = wish._replace(name=before.name, text=before.text, why="" if why_not(wish._replace(text="x"), state, name) else wish.why)
        return _let_go(mind, rest, [before]), act("let_go_of", "It is no longer among your notes.")
    if why := why_not(wish, state, name):
        return mind, act("change_mind", f"Not kept: {why}.", is_done=False)
    known = {key_of(one.name) for one in mind.notes} | to_come
    links = tuple(one for one in wish.links if key_of(one.to) in known and key_of(one.to) != key_of(wish.name))
    if before is None:
        new = Note(name=wish.name, kind=wish.kind, text=wish.text, words=wish.words, links=links, why=wish.why, first=now, changed=now)
        kept = (*mind.notes, new)
        crowded = sorted(mind.notes, key=_last)[: max(0, len(kept) - settings.notes_most)]
        return _let_go(mind, tuple(one for one in kept if one not in crowded), crowded), act("change_mind", "It is among your notes now.")
    past = before.past
    if before.text != wish.text:
        past = (*past, PastView(text=before.text, why=before.why, until=now))[-PAST_KEPT:]
    after = before.model_copy(update={
        "kind": wish.kind, "text": wish.text, "words": wish.words or before.words, "links": links, "why": wish.why, "changed": now,
        "past": past,
    })
    notes = tuple(after if one is before else one for one in mind.notes)
    return mind.model_copy(update={"notes": notes}), act("change_mind", "That is how you see it now.")


def _same_reason(wish: _Wish, mind: OwnMind) -> str | None:
    """Return the name of another note that rests on the same reason, almost word for word. One reason for everything explains nothing."""

    def runs(text: str) -> set[tuple[str, ...]]:
        words = re.findall(r"[^\W_]+", straight(text).casefold())
        return {tuple(words[place : place + SAME_REASON]) for place in range(len(words) - SAME_REASON + 1)}

    mine = runs(wish.why)
    return next((one.name for one in mind.notes if key_of(one.name) != key_of(wish.name) and mine & runs(one.why)), None)


def _links(note: Note) -> str:
    return f" [{'; '.join(f'{one.how}: {one.to}' for one in note.links)}]" if note.links else ""


def _let_go(mind: OwnMind, rest: tuple[Note, ...], gone: Sequence[Note]) -> OwnMind:
    """Take notes out, with the links to them. The last ones stay to be read, but it does not use them any more."""
    names = {key_of(one.name) for one in gone}
    rest = tuple(one.model_copy(update={"links": tuple(link for link in one.links if key_of(link.to) not in names)}) for one in rest)
    just_told = tuple(one for one in mind.just_told if one not in names)
    return mind.model_copy(update={"notes": rest, "gone": (*mind.gone, *gone)[-GONE_KEPT:], "just_told": just_told})


def _without_faded(mind: OwnMind, now: datetime, settings: Settings) -> OwnMind:
    faded = [one for one in mind.notes if now - _last(one) > timedelta(days=settings.note_lasts_days)]
    return _let_go(mind, tuple(one for one in mind.notes if one not in faded), faded) if faded else mind


# ---------- forgetting ----------


def without(mind: OwnMind, tells: Callable[[str], bool]) -> OwnMind:
    """Return the notes without those that tell something which somebody wants forgotten."""

    def is_told(note: Note) -> bool:
        return any(map(tells, (note.name, note.text, note.why, " ".join(note.words))))

    def cleaned(note: Note) -> Note:
        return note.model_copy(update={
            "past": tuple(one for one in note.past if not (tells(one.text) or tells(one.why))),
            "links": tuple(one for one in note.links if not (tells(one.how) or tells(one.to))),
        })

    told = [one for one in mind.notes if is_told(one)]
    rest = _let_go(mind, tuple(cleaned(one) for one in mind.notes if one not in told), told)
    return rest.model_copy(update={"gone": tuple(cleaned(one) for one in rest.gone if not is_told(one))})
