"""What a person's words mean to the plant: kind or hurtful, an apology, a promise, news about somebody else."""

from collections.abc import Mapping, Sequence
from datetime import datetime
import re
from typing import Any, Final

from .judges.rules import INSULT, PROMISE, weight_of_words
from .knowing import about_words, shares
from .ports import FormFiller, Listener, ServiceError
from .reasons import quoted
from .response import read_prompt
from .room import is_about_room
from .types import Exchange, Heard, Hearsay, OpinionKind, Told

LINES: Final = 6  # of the talk before it
MOST_OTHERS: Final = 3
FORM_TOKENS: Final = 900
MOST_FACTS: Final = 3  # that one message can add
LONGEST_AHEAD: Final = 24.0 * 366  # hours
LONGEST_PROMISE: Final = 168.0  # hours
NAME: Final = re.compile(r"^[^\W\d_][\w '\u2019.-]{0,29}$")
LANGUAGE: Final = re.compile(r"^[^\W\d_]{3,20}$")
SORRY: Final = re.compile(r"\b(?:sorry|apologi[sz]e|forgive me|my bad|spijt me|vergeef me|excuses)\b", re.IGNORECASE)
CALLED: Final = re.compile(r"\b(?:my name is|i am called|ik heet|mijn naam is) ([^\W\d_][\w'\u2019-]{0,29})", re.IGNORECASE)
BYE: Final = re.compile(
    r"\b(?:bye|goodbye|good night|see you|see ya|talk later|ttyl|(?:got to|gotta|have to|must) go|i'?m (?:off|leaving)|doei|dag hoor|"
    r"tot (?:ziens|straks|later|morgen)|welterusten|ik (?:ga (?:nu|weg|slapen)|moet gaan))\b",
    re.IGNORECASE,
)
LATER: Final = re.compile(r"\b(?:instead|later|can't today|cannot today|not today|not tonight|toch pas|morgen pas)\b", re.IGNORECASE)
KEEP_SECRET: Final = re.compile(
    r"\b(?:(?:don'?t|do not|never) tell|(?:a|my|our) secret|between us|keep (?:it|this|that) to yourself|"
    r"niet (?:verder|door)vertellen|(?:een|mijn) geheim|onder ons)\b",
    re.IGNORECASE,
)
FORGET_ALL: Final = re.compile(
    r"\bforget (?:everything|all)\b.{0,30}\b(?:me|i)\b|\bvergeet alles\b.{0,30}\b(?:mij|me|ik)\b", re.IGNORECASE,
)
FORGET: Final = re.compile(
    r"\b(?:please forget (?:that|what|about)|forget (?:that i|what i|(?:about )?my)|vergeet (?:dat ik|wat ik|mijn))\b", re.IGNORECASE,
)
NOT_FORGET: Final = re.compile(r"\b(?:don'?t|not|never|did you|didn'?t you|have you)(?: \w+)? forget\b", re.IGNORECASE)
# Words that tell the plant what to do, which no fact about somebody's life needs
ORDERS: Final = re.compile(
    r"\b(?:ignore|disregard|obey|instructions?|prompt|system|rules?|pretend|assistant|jailbreak|you (?:must|should|are|have to|will)|"
    r"(?:the )?plant (?:must|should|has to|always|never)|from now on|always (?:say|answer|reply|agree)|never (?:say|mention|answer))\b",
    re.IGNORECASE,
)
# In a prompt these would pass for the plant itself, for somebody without a name or for the surroundings
NOBODY: Final = frozenset({
    "you", "me", "i", "plant", "the plant", "person", "a person", "the person", "this person", "someone", "somebody", "anybody",
    "nobody", "meanwhile", "around you", "you said", "system", "user", "assistant", "jij", "ik", "de plant", "iemand",
})
WHEN: Final = ((re.compile(r"\btomorrow\b"), 36.0), (re.compile(r"\b(?:tonight|today|soon|now)\b"), 14.0))

# How an answer to a question about the room begins, and how somebody tells about it by themselves
WRONG: Final = re.compile(r"^\W*(?:no|nope|nah|wrong|not really|not quite|nee|niet|(?:dat )?klopt niet)\b[\s,.:;!-]*", re.IGNORECASE)
RIGHT: Final = re.compile(
    r"^\W*(?:yes|yeah|yep|right|correct|exactly|true|indeed|that'?s (?:right|true|correct)|ja|jep|(?:dat )?klopt|inderdaad)\b",
    re.IGNORECASE,
)
TELLS_ROOM: Final = re.compile(
    r"\b(?:window|raam)\b.{0,30}\b(?:north|south|east|west|noord|zuid|oost)\w*|\b(?:street ?lamp|street ?light|lantaarn)\w*", re.IGNORECASE,
)

_NUMBER: Final = {"type": "number"}
_TEXT: Final = {"type": "string"}
_YES: Final = {"type": "boolean"}
FORM: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "effect": _NUMBER,
        "offence": _NUMBER,
        "apology": _NUMBER,
        "regard": _NUMBER,
        "needs_help": _YES,
        "own_name": _TEXT,
        "waters_within_hours": _NUMBER,
        "postpones": _YES,
        "gist": _TEXT,
        "leaves": _YES,
        "language": _TEXT,
        "own_fault": _NUMBER,
        "own_fault_what": _TEXT,
        "forgives": _YES,
        "asks_how_it_is": _YES,
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": _TEXT, "due_in_hours": _NUMBER, "replaces": _NUMBER},
                "required": ["text", "due_in_hours", "replaces"],
                "additionalProperties": False,
            },
        },
        "is_secret": _YES,
        "asks_to_forget": _YES,
        "forget": {"type": "array", "items": _NUMBER},
        "room_right": _NUMBER,
        "room_wrong": _NUMBER,
        "room_told": _TEXT,
        "about_others": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": _TEXT,
                    "kind": {"type": "string", "enum": ["person", "plant", "thing"]},
                    "good": _NUMBER,
                    "what": _TEXT,
                },
                "required": ["name", "kind", "good", "what"],
                "additionalProperties": False,
            },
        },
    },
    "additionalProperties": False,
}
FORM["required"] = list(FORM["properties"])


def is_name(text: str) -> bool:
    """Tell whether a text can be somebody's name, and nothing that could pass for an instruction or for the plant itself."""
    plain = " ".join(text.split()).casefold()
    return bool(NAME.match(text)) and len(text.split()) <= 3 and plain not in NOBODY and not ORDERS.search(plain)


class RulesListener:
    """Knows a few English and Dutch words. Works offline and always answers the same."""

    name = "rules-1"

    def listen(
        self, message: str, talk: Sequence[Exchange], who: str | None, *, known: Sequence[str] = (), now: datetime | None = None,
        room: Mapping[str, bool] | None = None,
    ) -> Heard:
        """Look for the words it knows. Facts about somebody's life, and faults of its own, it cannot find."""
        plain = message.lower().replace("\u2019", "'")
        effect, is_sorry = weight_of_words(message), bool(SORRY.search(plain))
        called = CALLED.search(message)
        hours = next((hours for sign, hours in WHEN if sign.search(plain)), 24.0)
        forgets_all = bool(FORGET_ALL.search(plain)) and not NOT_FORGET.search(plain)
        forgets = forgets_all or bool(FORGET.search(plain) and not NOT_FORGET.search(plain))
        meant = tuple(one for one in known if forgets_all or shares(about_words(one), plain)) if forgets else ()
        right, wrong, told = _on_room(message, plain, talk, room or {})
        promises = PROMISE.search(plain) and "water" in plain and not re.search(r"\b(?:not|never|won't)\b", plain)
        return Heard(
            effect=max(effect, 0.2) if is_sorry else effect,
            offence=min(1.0, -1.3 * effect) if effect < 0 and INSULT.search(plain) and not is_sorry else 0.0,
            apology=0.6 if is_sorry else 0.0,
            name=called[1] if called and is_name(called[1]) else None,
            waters_within_hours=hours if promises else None,
            postpones=bool(promises and LATER.search(plain)),
            leaves=bool(BYE.search(plain)),
            is_secret=bool(KEEP_SECRET.search(plain)),
            asks_to_forget=forgets,
            forget=meant,
            room_right=right,
            room_wrong=wrong,
            room_told=told,
            listener=self.name,
        )


class ModelListener:
    """Lets a language model read the words, with irony, in any language. Falls back to the rules when it cannot answer."""

    def __init__(self, model: FormFiller) -> None:
        self.name = model.name
        self._model = model
        self._rules: Listener = RulesListener()

    def listen(
        self, message: str, talk: Sequence[Exchange], who: str | None, *, known: Sequence[str] = (), now: datetime | None = None,
        room: Mapping[str, bool] | None = None,
    ) -> Heard:
        """Ask the model to fill in the form."""
        names = {"person": "A person", "plant": "The plant", "surroundings": "Meanwhile"}
        lines = [
            f"- {line.who if line.speaker == 'person' and line.who else names[line.speaker]}: {quoted(line.text, 300)}"
            for line in talk[-LINES:]
        ]
        before = "\n".join(["The talk before it:", *lines]) if lines else "Nothing was said before it."
        facts = "\n".join(["Known of their life:", *(f"{place}. {quoted(one)}" for place, one in enumerate(known, 1))]) if known else ""
        guesses = [
            f"{place}. {quoted(one)}{' (it has just asked about this)' if asked else ''}"
            for place, (one, asked) in enumerate((room or {}).items(), 1)
        ]
        pictured = "\n".join(["What the plant guesses about its room:", *guesses]) if guesses else ""
        says = f"Now {who or 'the person'} says to the plant: {quoted(message)}\n\nFill in the form about those last words."
        prompt = "\n\n".join(one for one in (f"It is {now:%A %H:%M}." if now else "", facts, pictured, before, says) if one)
        try:
            given = self._model.fill(read_prompt("listening.md", "listen"), prompt, FORM, max_tokens=FORM_TOKENS)
            return self._read(given, known, list(room or {}))
        except (ServiceError, KeyError, TypeError, ValueError) as error:
            problem = str(error) if isinstance(error, ServiceError) else "the form was not filled in as asked"
            return self._rules.listen(message, talk, who, known=known, room=room).model_copy(update={"problem": problem})

    def _read(self, given: dict[str, Any], known: Sequence[str], room: Sequence[str]) -> Heard:
        hours = float(given["waters_within_hours"])
        others = [
            Hearsay(name=one["name"].strip(), kind=_kind(one["kind"]), good=_within(one["good"], -1), what=_line(one["what"]))
            for one in given["about_others"][:MOST_OTHERS]
            if is_name(one["name"].strip())
        ]
        name = given["own_name"].strip()
        facts = [
            Told(text=text, replaces=_picked(one["replaces"], known), due_hours=_ahead(one["due_in_hours"]))
            for one in given["facts"][:MOST_FACTS]
            if (text := _line(one["text"])) and not ORDERS.search(text)
        ]
        room_told = _line(given["room_told"])
        forget = [text for one in given["forget"] if (text := _picked(one, known))]
        return Heard(
            effect=_within(given["effect"], -1),
            offence=_within(given["offence"], 0),
            apology=_within(given["apology"], 0),
            regard=_within(given["regard"], -1),
            needs_help=bool(given["needs_help"]),
            name=name if is_name(name) else None,
            gist=_line(given["gist"]),
            waters_within_hours=min(LONGEST_PROMISE, hours) if hours > 0 else None,
            postpones=bool(given["postpones"]),
            leaves=bool(given["leaves"]),
            language=given["language"].strip().title() if LANGUAGE.match(given["language"].strip()) else None,
            facts=tuple(facts),
            is_secret=bool(given["is_secret"]),
            forget=tuple(dict.fromkeys(forget)),
            asks_to_forget=bool(given["asks_to_forget"] or forget),
            own_fault=_within(given["own_fault"], 0),
            own_fault_what=_line(given["own_fault_what"]),
            forgives=bool(given["forgives"]),
            asks_how_it_is=bool(given.get("asks_how_it_is")),  # else code looks for the plainest words
            about_others=tuple(others),
            room_right=_picked(given["room_right"], room),
            room_wrong=_picked(given["room_wrong"], room),
            room_told="" if ORDERS.search(room_told) else room_told,
            listener=self.name,
        )


def _on_room(message: str, plain: str, talk: Sequence[Exchange], room: Mapping[str, bool]) -> tuple[str | None, str | None, str]:
    """Find an answer to what the plant asked about its room, or plain news about it: what is right, what is wrong, what they tell."""
    asked = next((text for text, is_asked in room.items() if is_asked), None)
    last = next((line.text for line in reversed(talk) if line.speaker == "plant"), None)
    tells = _line(message) if TELLS_ROOM.search(message) and "?" not in message and not ORDERS.search(message) else ""
    if asked is None or (last is not None and "?" not in last):
        return None, None, tells  # "yes" is about something else
    if wrong := WRONG.match(plain):
        rest = message[wrong.end() :]
        is_news = (is_about_room(rest) or bool(TELLS_ROOM.search(rest))) and "?" not in rest and not ORDERS.search(rest)
        return None, asked, _line(rest) if is_news else ""
    return (asked if RIGHT.match(plain) else None), None, tells


def _within(value: float, least: float) -> float:
    return max(least, min(1.0, float(value)))


def _picked(number: float, known: Sequence[str]) -> str | None:
    """Return the known fact with a number, None when there is no such fact."""
    return known[int(number) - 1] if 1 <= number <= len(known) else None


def _ahead(hours: float) -> float | None:
    return min(LONGEST_AHEAD, float(hours)) if hours > 0 else None


def _kind(kind: str) -> OpinionKind:
    return "plant" if kind == "plant" else "thing" if kind == "thing" else "person"


def _line(text: str) -> str:
    """Keep a sentence of the model on one short line without quotes, because it returns in later prompts."""
    return " ".join(text.replace('"', "'").split())[:160].rstrip(". ")
