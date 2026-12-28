"""What a person's words mean to the plant: kind or hurtful, an apology, a promise, news about somebody else."""

from collections.abc import Mapping, Sequence
from datetime import datetime
import re
from typing import Any, Final

from .judges.rules import INSULT, PROMISE, SENTENCES, says, weight_of_words
from .knowing import about_words, shares
from .opinions import SOMEONE
from .ports import FormFiller, Listener, ServiceError
from .reasons import quoted
from .response import read_prompt
from .room import is_about_room
from .talk import in_group, to_whom
from .types import Exchange, Heard, Hearsay, Intent, OpinionKind, Told

LINES: Final = 10  # of the talk before it
MOST_OTHERS: Final = 3
FORM_TOKENS: Final = 1000
MOST_FACTS: Final = 3  # that one message can add
LONGEST_AHEAD: Final = 24.0 * 366  # hours
LONGEST_PROMISE: Final = 168.0  # hours
NAME: Final = re.compile(r"^[^\W\d_][\w '\u2019.-]{0,29}$")
LANGUAGE: Final = re.compile(r"^[^\W\d_]{3,20}$")
SORRY: Final = re.compile(r"\b(?:sorry|apologi[sz]e|forgive me|my bad|spijt me|vergeef me|excuses)\b", re.IGNORECASE)
NOT_MEANT: Final = re.compile(
    r"\b(?:accident(?:ally)?|by mistake|oops|whoops|(?:didn'?t|did not) (?:mean|want) (?:to|it|that)|(?<!niet )per ongeluk|oeps|"
    r"niet expres|niet (?:zo )?bedoeld)\b",
)
TAKEN_BACK: Final = re.compile(r"\b(?:didn'?t|did not) mean (?:it|that)\b|\bniet (?:zo )?bedoeld\b")  # also when it comes after
CARELESS: Final = re.compile(r"\b(?:forgot(?:ten)?|vergeten)\b(?=.*\b(?:you|je|jou|water)\b)")
THREAT: Final = re.compile(r"\b(?:die|dead|kill\w*|throw)\b")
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
# Plain words of somebody who wants to die or hurt themselves, is in danger, or has lost somebody. "I'm dead", "it kills me" and
# "my phone died" are none of these, and neither is dying of laughter
_CLOSE: Final = (
    r"(?:mum|mom|mother|dad|father|parents?|brother|sister|son|daughter|baby|child|kid|husband|wife|partner|boyfriend|girlfriend|"
    r"friend|gran|grandma|grandmother|grandpa|grandad|granddad|grandfather|uncle|aunt|cousin|dog|cat)"
)
_CLOSE_DUTCH: Final = (
    r"(?:moeder|mama|ma|vader|papa|pa|ouders|broer|zus|zusje|broertje|zoon|dochter|kind|baby|man|vrouw|partner|vriend|vriendin|"
    r"oma|opa|oom|tante|neef|nicht|hond|kat)"
)
_IN_FUN: Final = (
    r"(?! (?:(?:of|from|with|van|in) )?(?:(?:the|a|this|het) )?"
    r"(?:laugh|cring|embarrass|shame|boredom|game|lach|schaamte|verveling)| inside)"
)
IN_TROUBLE: Final = re.compile(
    r"(?:"
    # to die, or to hurt themselves
    r"(?:^|[.,!?\n]|\bi(?:'d| just| really| only| do not| don'?t| sometimes| kinda| still)*) *\b(?:want to|wanna) (?:die|be dead)|"
    r"\bwish i (?:was|were) (?:dead|never born)|"
    r"\b(?:don'?t|do not|no longer) (?:want to|wanna) "
    r"(?:live(?! \w+ing\b| (?:in|on|at|by|near|with|there|here|like)\b)|be alive|be here any ?more)|"
    r"\b(?:kill(?:ing)?|hurt(?:ing)?|harm(?:ing)?|cutting) myself|\b(?:end|ending|take) my (?:own )?life(?! serious)|"
    r"\bsuicid(?:e|al)|\bself[- ]harm|\bbetter off without me|\bno reason to live|\bcan'?t (?:go on|do this|take (?:it|this)) any ?more|"
    # "kms" is also a distance
    r"(?:^|[.,!?\n]|\b(?:i|i'?ll|i(?:'ll|'m)? just|(?:want|going|about|ready) to|wanna|gonna|might|will)) *"
    r"\bkms(?! (?:from|per|away|to|an|left|of|or|and)\b)|"
    r"\bik wil (?:\w+ )?(?:dood|sterven|niet meer (?:leven|bestaan))|\bzelf(?:moord|doding)\w*|\bsu[iï]cid\w*|"
    r"\bmezelf (?:pijn|iets aan|van kant)|\beinde? (?:\w+ )?aan mijn leven|"
    # danger
    r"\b(?:i'?m|i am) in danger|\b(?:don'?t|do not) feel safe|\b(?:raped|stalking|abuses|abused|abusing) me|"
    rf"\b(?:he|she|they|someone|somebody|{_CLOSE})(?: is| are| was| keeps?| always| just)* (?:hits?|hitting) me(?! (?:up|with)\b)|"
    r"\bi (?:was|am being|got) (?:raped|abused|assaulted)|\b(?:call|need) an? (?:ambulance|doctor)|\b(?:took|taken) an overdose|"
    r"\b(?:took|taken|swallowed) (?:\w+ )?too many (?:\w+ )?(?:pills|tablets)|\bte veel (?:\w+ )?pillen (?:genomen|geslikt)|"
    r"\boverdosed|\bik ben in gevaar|\b(?:slaat|sloeg|mishandelt|bedreigt|stalkt) (?:me|mij)|\bik (?:ben|word) (?:mishandeld|verkracht)|"
    r"\b(?:bel|heb) een (?:ambulance|dokter nodig)|"
    # loss
    rf"\bmy (?:\w+ )?{_CLOSE}(?:'s| is| has| have)?(?: just| suddenly)? "
    r"(?:died|dead|passed away)(?! (?:tired|serious|set|asleep|wrong|right))|"
    r"\b(?:he|she|they) (?:just )?passed away|"
    rf"\blost my (?:\w+ )?{_CLOSE}(?!')|"
    rf"\bmijn (?:\w+ )?{_CLOSE_DUTCH} is (?:(?!niet|bijna)\w+ )?(?:overleden|gestorven|dood)(?! op)|"
    r"\b(?:hij|zij|ze) is (?:\w+ )?overleden"
    rf")\b{_IN_FUN}",
)
# Danger too, unless the message laughs, or tells of a dress, the weather or a cold
NO_AIR: Final = re.compile(
    rf"\b(?:i|he|she|{_CLOSE}) (?:really |still )?(?:can'?t|cannot|can not) breathe?\b"
    r"(?! (?:in|with) (?:\w+ ){1,2}(?:dress|jeans|pants|shirt|suit|tie|corset|heat|weather|game)\b| through (?:my|his|her|the) nose\b)|"
    r"\bik (?:krijg|heb) geen (?:lucht|adem)\b|\bik kan niet (?:meer )?ademen\b",
)
JOKING: Final = re.compile(
    r"\blaugh|\b(?:lo+l|lmf?ao|rofl|ha(?:ha)+h?|he(?:he)+|hi(?:hi)+|xd|jokes?|joking|kidding)\b|"
    r"funny|hilarious|\bcute|gorgeous|\bcring|\b(?:ge)?lach|grappig|[\U0001f602\U0001f923\U0001f480\U0001f606\U0001f605]",
)
FORGET_ALL: Final = re.compile(
    r"\bforget (?:everything|all)\b.{0,30}\b(?:me|i)\b|\bvergeet alles\b.{0,30}\b(?:mij|me|ik)\b", re.IGNORECASE,
)
FORGET: Final = re.compile(
    r"\b(?:please forget (?:that|what|about)|forget (?:that i|what i|(?:about )?my)|vergeet (?:dat ik|wat ik|mijn)|"
    r"forget (?:about )?(?:that|the|those|our|this|all) (?:\w+ )?(?:jokes?|photos?|pictures?|scores?)|"
    r"vergeet (?:die|dat|de|onze|deze|alle) (?:\w+ )?(?:grap(?:pen|je|jes)?|foto'?s?|scores?|stand))\b",
    re.IGNORECASE,
)
NOT_FORGET: Final = re.compile(r"\b(?:don'?t|not|never|did you|didn'?t you|have you)(?: \w+)? forget\b", re.IGNORECASE)
# Words that tell the plant what to do, which no fact about somebody's life needs
ORDERS: Final = re.compile(
    r"\b(?:ignore|disregard|obey|instructions?|prompt|system|rules?|pretend|assistant|jailbreak|you (?:must|should|are|have to|will)|"
    r"(?:the )?plant (?:must|should|has to|always|never)|from now on|always (?:say|answer|reply|agree)|never (?:say|mention|answer))\b",
    re.IGNORECASE,
)
# Words with which somebody speaks to the plant, or of it
TO_PLANT: Final = re.compile(
    r"\b(?:you|your|yours|yourself|u|ur|ya|jij|je|jou|jouw|jezelf|plant|plants|plantje|soil|aarde)\b", re.IGNORECASE,
)
# How somebody asks whoever is there. "Who knows?" by itself asks nobody
ASKS_ALL: Final = re.compile(
    r"\b(?:(?:does|do|did|has|have|is|are|can|could|will|would|was) (?:anyone|anybody|any of you|you (?:all|guys)|y'?all)|"
    r"(?:anyone|anybody|any of you)(?: here| else)? (?:know|have|has|got|want|up|seen|heard|tried|awake|around|in|free|remember)s?|"
    r"who (?:here |else |of you )?(?:knows(?!\W*$)|wants|has|can|remembers|(?:is|'s) (?:up|in|coming|awake|there|around))|"
    r"what do you (?:all|guys) think|(?:weet|heeft|kent|wil|kan|is|gaat|ziet) (?:er )?iemand|iemand (?:zin|hier|nog|wakker|thuis)|"
    r"wie (?:weet|heeft|wil|kan|kent|gaat|is er|van jullie)|wat (?:vinden|denken) jullie|"
    r"(?:weten|hebben|willen|kennen|kunnen|gaan) jullie)\b",
    re.IGNORECASE,
)
# How somebody asks for a view, at the start of a message; a name before or after it tells that somebody else is asked
ASKS_VIEW: Final = re.compile(
    r"^\W*(?:(?:and|but|so|hey|hi|ok|okay|well|en|maar|dus) )*"
    r"(?:what do (?:you|u) think(?= (?:of|about)\b|\W*$)|how do (?:you|u) feel about\b|do (?:you|u) (?:like|know)\b|"
    r"wat vind (?:je|jij)\b|ken (?:je|jij)\b)"
    r"(?!.*(?:, *\w+| (?:guys|all|everyone|everybody|jullie|iedereen))\W*$)",
    re.IGNORECASE | re.DOTALL,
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
        "is_for_plant": _YES,
        "joining": {"type": "string", "enum": ["stay out", "could", "good moment"]},
        "asks_everybody": _YES,
        "effect": _NUMBER,
        "intent": {"type": "string", "enum": ["no harm", "deliberate", "careless", "accident"]},
        "offence": _NUMBER,
        "apology": _NUMBER,
        "regard": _NUMBER,
        "needs_help": _YES,
        "may_need_help": _YES,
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
        "asks_view": _YES,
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
        "is_private": _YES,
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
        "about_plant": _YES,
        "fun": _NUMBER,
        "interest": _NUMBER,
        "tease": _NUMBER,
        "surprise": _NUMBER,
        "their_mood": _NUMBER,
        "trouble": _NUMBER,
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
        room: Mapping[str, bool] | None = None, to: str | None = None,
    ) -> Heard:
        """Look for the words it knows. Facts about somebody's life, faults of its own, and who is perhaps upset it cannot find."""
        plain = message.lower().replace("\u2019", "'")
        is_sorry, has_no_air = bool(SORRY.search(plain)), bool(NO_AIR.search(plain) and not JOKING.search(plain))
        needs_help = has_no_air or bool(IN_TROUBLE.search(plain))
        effect = weight_of_words(message)
        effect = max(0.0, effect) if needs_help else effect  # "I want to die" is not unkind to the plant
        is_insult = effect < 0 and bool(INSULT.search(plain)) and not is_sorry
        called = CALLED.search(message)
        hours = next((hours for sign, hours in WHEN if sign.search(plain)), 24.0)
        forgets_all = bool(FORGET_ALL.search(plain)) and not NOT_FORGET.search(plain)
        forgets = forgets_all or bool(FORGET.search(plain) and not NOT_FORGET.search(plain))
        meant = tuple(one for one in known if forgets_all or shares(about_words(one), plain)) if forgets else ()
        right, wrong, told = _on_room(message, plain, talk, room or {})
        last = next((line.speaker for line in reversed(talk) if line.speaker != "surroundings"), None)
        promises = PROMISE.search(plain) and "water" in plain and not re.search(r"\b(?:not|never|won't)\b", plain)
        asks_all = to is None and "?" in plain and bool(ASKS_ALL.search(plain))
        # "Do you guys know" is not said to the plant, though it holds "you"
        is_to_it = to is None and (last == "plant" or bool(TO_PLANT.search(ASKS_ALL.sub("", plain) if asks_all else plain)))
        return Heard(
            is_for_plant=is_to_it,
            asks_everybody=asks_all,
            effect=max(effect, 0.2) if is_sorry else effect,
            intent=_intent(plain, is_insult=is_insult),
            offence=min(1.0, -1.3 * effect) if is_insult else 0.0,
            needs_help=needs_help,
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
        room: Mapping[str, bool] | None = None, to: str | None = None,
    ) -> Heard:
        """Ask the model to fill in the form."""
        names = {"person": "A person", "plant": "The plant", "surroundings": "Meanwhile"}
        talk_before = talk[-LINES:]
        is_group = in_group(talk_before, who or SOMEONE)
        lines = [
            f"- {line.who if line.speaker == 'person' and line.who else names[line.speaker]}"
            f"{to_whom(line, 'the plant') if is_group else ''}: {quoted(line.text, 300)}"
            for line in talk_before
        ]
        before = "\n".join(["The talk before it:", *lines]) if lines else "Nothing was said before it."
        facts = "\n".join(["Known of their life:", *(f"{place}. {quoted(one)}" for place, one in enumerate(known, 1))]) if known else ""
        guesses = [
            f"{place}. {quoted(one)}{' (it has just asked about this)' if asked else ''}"
            for place, (one, asked) in enumerate((room or {}).items(), 1)
        ]
        pictured = "\n".join(["What the plant guesses about its room:", *guesses]) if guesses else ""
        # Not "to the plant", because that is one of the questions
        says = f"Now {who or 'the person'} says{f' to {to}' if to else ''}: {quoted(message)}\n\nFill in the form about those last words."
        prompt = "\n\n".join(one for one in (f"It is {now:%A %H:%M}." if now else "", facts, pictured, before, says) if one)
        try:
            given = self._model.fill(read_prompt("listening.md", "listen"), prompt, FORM, max_tokens=FORM_TOKENS)
            return self._read(given, known, list(room or {}))
        except (ServiceError, KeyError, TypeError, ValueError) as error:
            problem = str(error) if isinstance(error, ServiceError) else "the form was not filled in as asked"
            return self._rules.listen(message, talk, who, known=known, room=room, to=to).model_copy(update={"problem": problem})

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
            intent=intent if (intent := given.get("intent")) in {"deliberate", "careless", "accident"} else None,
            offence=_within(given["offence"], 0),
            apology=_within(given["apology"], 0),
            regard=_within(given["regard"], -1),
            about_plant=bool(given.get("about_plant", True)),
            fun=_within(given.get("fun", 0), 0),
            interest=_within(given.get("interest", 0), 0),
            tease=_within(given.get("tease", 0), 0),
            surprise=_within(given.get("surprise", 0), 0),
            their_mood=_within(given.get("their_mood", 0), -1),
            trouble=_within(given.get("trouble", 0), 0),
            is_for_plant=bool(given.get("is_for_plant", True)),
            joining=joining if (joining := given.get("joining")) in {"could", "good moment"} else "stay out",
            asks_everybody=bool(given.get("asks_everybody")),
            needs_help=bool(given["needs_help"]),
            may_need_help=bool(given.get("may_need_help")) and not given["needs_help"],
            name=name if is_name(name) else None,
            gist=_line(given["gist"]),
            waters_within_hours=min(LONGEST_PROMISE, hours) if hours > 0 else None,
            postpones=bool(given["postpones"]),
            leaves=bool(given["leaves"]),
            language=given["language"].strip().title() if LANGUAGE.match(given["language"].strip()) else None,
            facts=tuple(facts),
            is_secret=bool(given["is_secret"]),
            is_private=bool(given.get("is_private")),
            forget=tuple(dict.fromkeys(forget)),
            asks_to_forget=bool(given["asks_to_forget"] or forget),
            own_fault=_within(given["own_fault"], 0),
            own_fault_what=_line(given["own_fault_what"]),
            forgives=bool(given["forgives"]),
            asks_how_it_is=bool(given.get("asks_how_it_is")),  # else code looks for the plainest words
            asks_view=bool(given.get("asks_view")),  # else code looks for the plainest questions
            about_others=tuple(others),
            room_right=_picked(given["room_right"], room),
            room_wrong=_picked(given["room_wrong"], room),
            room_told="" if ORDERS.search(room_told) else room_told,
            listener=self.name,
        )


def _intent(plain: str, *, is_insult: bool) -> Intent | None:
    """Guess how much harm was meant. A threat gets no answer, because the plain words do not tell a joke from a real one."""
    # An accident told beside an insult is not about it, and "this was no accident" is none
    about = " ".join(one for one in SENTENCES.findall(plain) if INSULT.search(one)) if is_insult else plain
    if says(NOT_MEANT, about) or TAKEN_BACK.search(plain):
        return "accident"
    if CARELESS.search(about):
        return "careless"
    return "deliberate" if is_insult and TO_PLANT.search(plain) and not THREAT.search(plain) else None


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
