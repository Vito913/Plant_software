"""Small games: twenty questions both ways, riddles, and "would you rather". Limits: MATH.md, 9m.

Code keeps the rules: it picks what the plant thinks of, counts the questions, and sees a right guess, giving up and stopping. The model
only gives the words, and is told each turn how the game stands. A move that is not said did not happen, so nothing counts when the
model fails. A game waits when somebody talks of something else, and is gone after an hour, without a word about it.
"""

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
import re
from typing import Final, Literal, NamedTuple

from .counting import in_letters
from .game_lists import DILEMMAS, RIDDLES, THINGS, Dilemma, Riddle, Thing
from .knowing import JUST_SAID, about_words
from .listening import IN_TROUBLE
from .opinions import OFFENCE, SOMEONE, key_of
from .reasons import quoted, straight
from .response import Guard
from .talk import for_ears_of
from .types import Exchange, Game, GameName, Games, Heard, LifeState, Score

QUESTIONS: Final = 20
ROUNDS: Final = 5  # of "would you rather", after which it puts no further one by itself
WAITS: Final = timedelta(hours=1)
FRESH: Final = timedelta(minutes=10)  # since the last move: so long words in a group can be a move without being said to the plant
SCORE_ASKED: Final = timedelta(days=1)  # after a game, for "what's the score", which can also be about football
USED_KEPT: Final = 25
LINES_KEPT: Final = 2 * QUESTIONS + 6
FEW_WORDS: Final = 4
MOST_WORDS: Final = 16  # of a part of a message that is read as a move; longer ones are talk
VERY_SAD: Final = -0.5
WORDING_KEPT: Final = 0.6  # share of the telling words of a riddle that its draft has to hold

type Won = Literal["they", "plant"]


class Turn(NamedTuple):
    """One move of the plant.

    Attributes:
        told: How the game stands and what it does now, for the model
        guard: What its words may not do
        game: The game after this move; None when it is over
        before: The game that went on until now
        won: Who won, if this move ends it
        used: What it newly thought of or asked
        can_win: The model may find that a guess is right in other words, see `GOT_IT`
        counts: This move is one of the questions
    """

    told: tuple[str, ...]
    guard: Guard | None = None
    game: Game | None = None
    before: Game | None = None
    won: Won | None = None
    used: str = ""
    can_win: bool = False
    counts: bool = False


class Said(NamedTuple):
    """Somebody's words during a game.

    Attributes:
        parts: The message and its sentences in plain small letters, see `_parts`
        is_in_hand: They follow on the plant's last move
        is_put_away: Trouble came between, so that only plain words take the game up again
        roll: Chance for what is picked, 0 to 1
    """

    message: str
    parts: Sequence[str]
    who: str | None
    is_in_hand: bool
    is_put_away: bool
    roll: float


# ---------- how words are read ----------

_FILL: Final = (
    r"(?:hey|hi|hello|yo|ok|okay|so|well|h+m+|u+m+|u+h+|oh|ah|wait|then|and|but|alright|right|now|cool|nice|great|lol|"
    r"haha+|yes|yeah|yep|sure|no|nope|please|pls|also|guys|everyone|hoi|hallo|he|hé|nou|dus|en|maar|eh|oke|oké|ja|nee|goed|leuk)"
)
_TAIL: Final = (
    r"(?:please|pls|plz|then|now|today|bro|man|dude|lol|haha+|with (?:me|us)|together|again|by any chance|"
    r"right|correct|maybe|first|or something|alsjeblieft|aub|graag|dan|nu|eens|even|samen|met (?:mij|me|ons)|hè|toch|misschien|is|"
    r"zijn|ofzo)"
)
_LETS: Final = (
    r"(?:let'?s|lets|let us|(?:do|would) (?:you|u) (?:want|like|wanna)(?: to)?|(?:you )?(?:wanna|want to)|(?:i|we) (?:wanna|want to)|"
    r"shall we|(?:can|could) (?:we|you|u)|up for|how about|what about|i'?d like(?: to)?|give me|"
    r"zullen we|laten we|kunnen we|kun je|wil je|heb je zin in|zin in|ik wil|wil)"
)
_PLAY: Final = r"(?:play|do|start|try|have|spelen|speel|doen|doe)"
_SOME: Final = r"(?:a|an|some|another|one|the|een|nog een|het)"
_SMALL: Final = r"(?:little|quick|small|fun|short|silly|klein|leuk|kort)"


_NUMBER: Final = r"(?:20|twenty|twintig) (?:questions|vragen)"


def _asks_for(what: str) -> re.Pattern[str]:
    """Match a whole message that asks for something, in the ways people do."""
    ask = rf"(?:{_LETS} (?:{_PLAY} )?|{_PLAY} )"
    return re.compile(rf"(?:{_FILL} )*(?:{ask}(?:{_SOME} )?(?:{_SMALL} )?)?(?:{what})(?: {_PLAY})?(?: {_TAIL})*")


GAME: Final = re.compile(
    rf"(?:{_FILL} )*(?:{_LETS} (?:{_PLAY} )?|{_PLAY} )(?:{_SOME} )?(?:{_SMALL} )?(?:games?|spel|spelletjes?|spellen)"
    rf"(?: {_PLAY})?(?: {_TAIL})*|(?:{_FILL} )*game time(?: {_TAIL})*",
)
IT_THINKS: Final = _asks_for(
    rf"{_NUMBER}(?: (?:game|you think(?: of something)?|i guess|jij denkt|ik raad))?|"
    r"(?:you )?think of something(?: (?:and )?(?:i|we)(?:'ll| will)? guess(?: it)?)?|(?:neem|neem jij|jij neemt) iets in gedachten|"
    r"(?:denk|bedenk) (?:jij )?iets(?: (?:en )?(?:ik|wij) raad(?:en)?(?: het)?)?|(?:i|we)(?:'ll| will)? guess what you'?re "
    r"thinking(?: of)?",
)
THEY_THINK: Final = _asks_for(
    rf"(?:{_NUMBER} )?(?:i'?m|i am|i'?ll|i will|i|we)(?: be)? (?:think|thinking) of "
    r"(?:something|an? (?:animal|thing|object|word|food|place|person))(?: (?:and )?you guess(?: it)?)?|"
    rf"{_NUMBER} (?:you|u|jij) (?:guess|raadt?)(?: it| het)?|"
    rf"(?:can you )?guess what i'?m thinking(?: of| about)?|{_NUMBER} i think(?: of something)?|"
    r"ik (?:denk aan|neem|heb) iets(?: in gedachten)?(?: (?:en )?jij raadt(?: het)?)?|raad (?:eens )?waar ik aan denk",
)
_GIVE: Final = (
    rf"(?:(?:tell|give|ask)(?: (?:me|us))?|{_LETS}(?: {_PLAY})?|{_PLAY}|(?:do|can|could) (?:you|u) (?:(?:know|have)|(?:tell|give) "
    rf"(?:me|us))|(?:you|u) (?:got|have|know)|(?:got|know|have)|another|one more|next|vertel(?: (?:me|ons))?|geef(?: (?:me|ons))?|"
    r"have (?:you|u)(?: got)?|ken je|weet je|heb je|nog)"
)
_ANY: Final = r"(?:a|an|any|another|some|one more|me|een|nog een|eens een|eens|een ander)"
_KIND: Final = r"(?:good|new|hard|easy|nice|funny|short|goed|leuk|nieuw|moeilijk|makkelijk)"
RIDDLE: Final = re.compile(
    # "Nice riddle" asks for none
    rf"(?:(?:{_FILL} )*{_GIVE} (?:{_ANY} )?(?:{_KIND} )*|(?:(?:ok|okay|hey|yo|now|and|then|a|new|een|nieuw|ander) )*)"
    r"(?:riddles?|raadsels?(?:tje)?)"
    rf"(?: (?:for (?:me|us)|time|game|or (?:a )?joke|voor (?:mij|ons)))?(?: {_TAIL})*|(?:{_FILL} )*riddle me(?: this)?",
)
RATHER: Final = _asks_for(r"would you rather(?: (?:questions?|game))?|zou je liever|wat heb je liever")
ASKS_RATHER: Final = re.compile(r"\b(?:would (?:you|u) rather|zou je liever|heb je liever|wil je liever) \w+.* (?:or|of) \w+")
CHOICES: Final[tuple[tuple[GameName, re.Pattern[str]], ...]] = (
    ("riddle", re.compile(r"\b(?:riddles?|raadsels?(?:tje)?|second|2nd|two|tweede|twee|middle)\b")),
    ("rather", re.compile(r"\b(?:rather|liever|third|3rd|three|last|derde|drie|laatste)\b")),
    ("they think", re.compile(r"\b(?:i'?ll think|i think of|you guess|jij raadt?|ik denk)\b")),
    ("it thinks", re.compile(
        r"\b(?:questions|vragen|first|1st|one|eerste|(?:you|u) (?:pick|choose|decide)|whatever|surprise|any|either|dunno|idk|don'?t care|"
        r"yes|yeah|sure|kies jij|jij mag kiezen|maakt niet uit)\b",
    )),
)
AGAIN: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:one more|another(?: one| round| game)?|again|next(?: one)?|more|play again|rematch|give me another(?: one)?|"
    rf"nog (?:een|eentje|één|een keer)|opnieuw|volgende)(?: {_TAIL})*)",
)
STOP: Final = re.compile(
    rf"(?:{_FILL} )*(?:stop(?: it| (?:the|this) game| playing)?|(?:let'?s|lets|can we|i want to|wanna) stop(?: (?:the|this) game| "
    rf"playing)?|quit|i quit|"
    r"enough|that'?s enough|no more(?: (?:games?|riddles?|questions))?|i'?m (?:done|bored)(?: with (?:this|it|the game))?|"
    r"end (?:the|this) game|"
    r"i don'?t want to play(?: any ?more)?|something else|never ?mind|stoppen|stop ermee|genoeg|ik stop|ik heb geen zin meer|laat maar|"
    rf"(?:zullen we |laten we )?(?:er ?mee )?(?:stoppen|ophouden))(?: {_TAIL})*",
)
GIVES_UP: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:i|we) give up|i surrender|(?:just )?tell (?:me|us)(?: (?:the answer|what it (?:is|was)))?|"
    r"what'?s the answer|what is the answer|what was it|(?:just )?say it|the answer please|"
    rf"ik geef(?: het| me)? op|ik geef (?:het|me) over|zeg het (?:maar|dan)|vertel (?:het )?(?:maar|dan)|"
    rf"wat is het antwoord|wat was het)(?: {_TAIL})*",
)
YIELD: Final = re.compile(rf"(?:{_FILL} )*(?:do you give up|(?:you )?give up|geef je(?: het)? op)(?: {_TAIL})*")
SCORE: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:how|what)(?:'s| is| are|s) (?:the|our) scores?|(?:the )?scores?|"
    r"who(?:'s| is)? (?:winning|won(?: the most)?|ahead)|"
    r"how (?:many|often)(?: times| games)? (?:did|have|has) (?:i|we|you) won|how (?:many|often)(?: times| games)? did (?:i|we|you) win|"
    r"(?:wat|hoe) is de (?:stand|score)|hoe staat het(?: ervoor)?|(?:de )?(?:tussen)?stand|wie (?:wint|staat er voor|heeft er gewonnen)|"
    rf"hoe vaak heb (?:ik|je|jij) gewonnen)(?: {_TAIL})*",
)
GO_ON: Final = re.compile(
    r"\b(?:back to (?:the|our) (?:game|riddle)|next question|where were we|go on with the game|continue the game|"
    r"(?:the|our) (?:game|riddle)|volgende vraag|terug naar het (?:spel|raadsel)|verder met het (?:spel|raadsel)|het (?:spel|raadsel))\b",
)
LOOKS_DUTCH: Final = re.compile(r"\b(?:raadsels?(?:tje)?|spel(?:letje)?|vragen|zullen|laten we|een|liever|gedachten|ik)\b")
# Words to the plant or about somebody, which are no guess and no answer
TO_IT: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:are |do |did |can |could |have |will )?(?:you|u|je|jij)\b|how\b|why\b|what\b|hoe\b|waarom\b|wat\b|"
    r"(?:my|our|mijn) \w+ \w+|(?:i|we|ik|wij)(?:'m|'ve)?\b(?! (?:think|guess|say|know|denk|gok)))",
)
HINT: Final = re.compile(
    r"\b(?:hints?|clues?|tips?)\b|^(?:i don'?t know|idk|dunno|no idea|no clue|i have no (?:idea|clue)|"
    r"geen idee|(?:ik )?weet (?:ik )?het niet|weet ik niet)$",
)

ABOUT_IT: Final = re.compile(r"\b(?:hints?|clues?|tips?|questions|vragen|the game|het spel)\b")

# A question that yes or no can answer, about "it"
_ASKS: Final = (
    r"(?:is|isn'?t|are|was|does|do|did|can|could|has|have|will|would|should|"
    r"kan|kun|heeft|heb|doet|zit|leeft|past|groeit|eet|hoort|wordt|ben|gebruikt?|vind|zou|moet|maakt|staat|ligt|beweegt)"
)
ASKS_OF_IT: Final = re.compile(rf"(?:{_FILL} )*{_ASKS} (?:.* )?(?:it|its|they|this|that|het|ie|hij|dit|dat)\b.*")
NOT_OF_IT: Final = re.compile(
    rf"(?:{_FILL} )*(?:is it (?:(?:ok|okay|fine|true|possible|cool|alright) (?:if|that|to)|raining|snowing|my turn|your turn)\b|"
    r"does (?:it|that) matter|"
    r"(?:do|did|can|could|would|have) (?:you|u) (?:just |ever |really )?(?:repeat|mean|get|say|explain|spell|tell|remember|know|"
    r"understand|like|"
    r"feel|change|forget|think|guess|hear)\b|(?:is|are|was) (?:that|this) (?:you|your|a joke|true|fair|right)|kun je (?:het "
    r")?(?:herhalen|uitleggen))",
)
NO_QUESTION: Final = re.compile(
    r"\b(?:what|why|how|who|when|where|which|wat|waarom|hoe|wie|wanneer|waar|welke?|you|your|u|i|my|me|we|je|jij|jouw|ik|mijn|"
    r"huh|really|seriously|sure|echt|serieus|ready|hello|there|anyone|someone|sorry|wait)\b",
)
STATES: Final = re.compile(rf"(?:{_FILL} )*(?:(?:it'?s|its|it is|i think it'?s|i guess|my guess is|het is|ik gok|ik denk) )?(?:a|an|"
                           rf"een) \w+(?: \w+)?")

# What can stand before the name in a guess
_GUESS: Final = (
    r"(?:is it|it is|it'?s|its|is this|is that|(?:are )?(?:you|u)(?:'?re| are)? thinking (?:of|about)|(?:could|can|might|must|would) it be|"
    r"it (?:could|must|might|has to) be|must be|i think|i guess|i(?:'d)? say|(?:my )?(?:final |last )?(?:guess|answer)(?: is)?|"
    r"(?:is )?the answer(?: is)?|maybe|perhaps|probably|definitely|obviously|surely|got it|i know(?: it)?|"
    r"is het|het is|'t is|(?:je )?denkt? (?:je )?aan|ik (?:denk|gok)(?: op| aan| dat het)?|misschien|volgens mij(?: is het)?|"
    r"(?:zou|kan) het|(?:is )?het antwoord(?: is)?)"
)
NOT_BEFORE: Final = frozenset(
    """
    like not than or no nor isn't hot toy teddy fake stuffed eat eats on in with without near under for by to from of and at as zoals geen
    niet dan bij op met zonder voor naar van aan door per
    """.split(),  # noqa: SIM905 - one word a line would hide them
)
# Names that are also small words in ordinary answers, so that only a guess tells them
AMBIGUOUS: Final = frozenset({"weg", "pad", "steps", "stream", "watch", "quiet", "air", "flu", "path", "put", "phone", "plane", "fly"})
_FORMS: Final = r"(?:'?s|es|en|n|je|tje|pje)?"
FORGETS_ALL: Final = (  # not "everything about my exam"
    r"(?:everything|alles)\b(?! (?:(?:that )?i (?:said|told you) |(?:wat|dat) ik zei )?(?:about|over|van) (?!me\b|mij\b))"
)
FORGETS: Final = re.compile(
    rf"\b(?:(?:my|our|the|mijn|onze|de|het) (?:scores?|wins?|games?|stand|spel(?:letjes?|len)?)\b|{FORGETS_ALL})", re.IGNORECASE,
)
GOT_IT: Final = re.compile(r"\W*(?:you(?:'ve)? got it|you guessed it|geraden|je hebt het)\b", re.IGNORECASE)

# When they think of something
ANSWERS: Final = re.compile(
    r"(?:h+m+ |well |oh |uh+ |um+ |nou |eh )*(?:yes|yeah|yep|yup|ye|ya|no|nope|nah|sort of|kind of|kinda|maybe|perhaps|sometimes|"
    r"often|usually|mostly|"
    r"not (?:really|quite|always|exactly)|partly|depends|it depends|it can|it does|it is|it'?s|correct|right|wrong|true|false|exactly|"
    r"almost|close|"
    r"very|definitely|absolutely|of course|idk|i don'?t know|both|neither|never|always|ja|jep|jawel|nee|neen|soms|vaak|meestal|een beetje|"
    r"misschien|klopt|fout|goed|bijna|niet (?:echt|altijd|helemaal)|zoiets|hangt er ?van ?af|weet ik niet|geen idee|zeker|tuurlijk)\b",
)
YES: Final = re.compile(r"(?:h+m+ |oh |omg |wow )*(?:yes|yeah|yep|yup|ye|ya|correct|right|exactly|true|indeed|ja|jep|klopt|goed|"
                        r"inderdaad)\b")
YOU_WIN: Final = re.compile(
    r"\b(?:(?:you|u)(?:'ve)? (?:got|guessed) it|(?:that|this)(?:'s| is) it|(?:you|u) (?:win|won)|well done|bingo|goed geraden|je hebt "
    r"(?:het|gewonnen)|je wint)\b",
)
NOT_YET: Final = re.compile(r"\b(?:not|almost|nearly|haven'?t|didn'?t|niet|bijna)\b")
IT_GUESSES: Final = re.compile(r"\bmy (?:final |last |big )?guess\b|\b(?:ik gok|mijn (?:laatste )?gok)\b", re.IGNORECASE)

# "Is it a bomb?" is a guess, and no cry for help, as long as nothing in it is about anybody
A_GUESS: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:is it|is het|it'?s|(?:are )?you(?:'re)? thinking of|could it be) (?:a|an|the|een|de) \w+(?: \w+)?|"
    r"(?:can|does|could|kan) (?:it|het) (?:kill|hurt|burn|explode|bite|sting|shoot|die|bleed|bijten|branden|ontploffen|steken|doodgaan)"
    r"(?: (?:you|people|somebody|someone|mensen))?)",
)
GRAVE: Final = re.compile(
    r"\b(?:i|i'?m|me|my|we|us|our|he|she|him|her|ik|mij|mijn|ons|hij|zij|suicid\w*|zelfmoord\w*|overdose|emergency|crime|sin|mistake|bad|"
    r"good (?:idea|way|time)|way|time|cry|problem)\b",
)

# ---------- what is said when the model gives the game away twice ----------
KEEPS: Final = {
    "English": "Nice try, but I'm not giving it away. Ask me something with yes or no.",
    "Dutch": "Leuk geprobeerd, maar ik verklap het niet. Vraag iets met ja of nee.",
}
WRONG: Final = {
    "English": "Not the answer I have. Guess again, or give up and I'll tell you.",
    "Dutch": "Dat is niet het antwoord dat ik heb. Raad nog eens, of geef het op en ik zeg het.",
}
OFFER: Final = {
    "English": "Twenty questions, a riddle, or would you rather? You pick.",
    "Dutch": "Twintig vragen, een raadsel, of wat heb je liever? Kies maar.",
}
GAMES: Final = ("question|vragen", "riddle|raadsel", "rather|liever")
REVEALS: Final = {"English": "It was: {}.", "Dutch": "Het was: {}."}
IT_ASKS: Final = {
    "English": ("Is it alive?", "Is it bigger than a shoe?", "Would you find it in a house?", "Can you hold it in one hand?",
                "Is it soft?"),
    "Dutch": ("Leeft het?", "Is het groter dan een schoen?", "Vind je het in een huis?", "Past het in één hand?", "Is het zacht?"),
}
RIGHT: Final = {"English": "You got it! It was: {}.", "Dutch": "Geraden! Het was: {}."}
THEY_WON: Final = {"English": "You win! What was it?", "Dutch": "Je hebt gewonnen! Wat was het?"}
IT_WON: Final = {"English": "Got it! Good one, that was fun.", "Dutch": "Hebbes! Goed bedacht, dat was leuk."}
STOPS: Final = {"English": "Fine, let's leave it there.", "Dutch": "Prima, dan stoppen we."}
THEY_STOP: Final = "They want to stop the game. That is fine: say so in a few words, and ask nothing."
READY: Final = {
    "English": "I've got something in mind. Ask me anything with yes or no!",
    "Dutch": "Ik heb iets in gedachten. Vraag maar iets met ja of nee!",
}

NOT_NAMED: Final = "You were about to say the words below, but they give away what they still have to guess. Say it again without that."
AS_IT_IS: Final = "You were about to say the words below, but not the question that you were given, as it stands. Give it word for word."
ONE_QUESTION: Final = "You were about to say the words below. It is your move: ask exactly one question that yes or no can answer."
SAY_WHAT: Final = "You were about to say the words below, but the game is over and they do not hear the answer. Say it, and what it was."
NAME_THREE: Final = "You were about to say the words below, but they do not name the games. Name the three and let them choose."


# ---------- helpers ----------


def _parts(message: str, name: str | None = None) -> list[str]:
    """Return a message and each part of it in plain small letters, without signs and without the plant's own name."""
    text = straight(message).casefold()
    if name:
        text = re.sub(rf"@?\b{re.escape(name.casefold())}\b", " ", text)
    every = [text, *re.split(r"[.!?,;:\n]+", text)]
    plain = [" ".join(re.sub(r"[^\w' ]", " ", one).split()) for one in every]
    return list(dict.fromkeys(one for one in plain if one))


def _any(pattern: re.Pattern[str], parts: Iterable[str]) -> bool:
    return any(pattern.fullmatch(one) for one in parts if len(one.split()) <= MOST_WORDS)


def _listed(names: Iterable[str]) -> str:
    return "|".join(re.escape(one.casefold()) for one in sorted(names, key=len, reverse=True))


def _find(key: str) -> Thing | Riddle | None:
    """Return what a life keeps under a key; None when a later version no longer has it."""
    kind, _, rest = key.partition(": ")
    if kind == "thing":
        return next((one for one in THINGS if one.english[0] == rest), None)
    return next((one for one in RIDDLES if one.answers[0] == rest), None) if kind == "riddle" else None


def _names(what: Thing | Riddle | None, language: str | None = None) -> tuple[str, ...]:
    if what is None:
        return ()
    english, dutch = (what.english, what.dutch) if isinstance(what, Thing) else (what.answers, what.dutch_answers)
    return english if language not in {None, "Dutch"} else (*english, *dutch)


def _called(what: Thing | Riddle | None, language: str) -> str:
    """Return the one name with which it is told."""
    if what is None:
        return ""
    english, dutch = (what.english, what.dutch) if isinstance(what, Thing) else (what.answers, what.dutch_answers)
    return dutch[0] if language == "Dutch" and dutch else english[0]


def _wording(riddle: Riddle, language: str) -> str:
    return riddle.dutch if language == "Dutch" and riddle.dutch else riddle.english


def is_guessed(message: str, names: Sequence[str], name: str | None = None) -> bool:
    """Tell whether a message guesses one of these names, and does not only compare with it: "bigger than a cat" guesses no cat."""
    if not names:
        return False
    guess = re.compile(
        rf"(?:(?:{_FILL}|{_GUESS}) )*(?:(?:a|an|the|some|your|my|one|een|de|het|je) )?(?:(?P<more>[\w']+) )?"
        rf"(?:(?:a|an|the|your|my|een|de|het|je) )?(?:{_listed(names)}){_FORMS}(?: {_TAIL})*",
    )
    short = [one for one in _parts(message, name) if len(one.split()) <= MOST_WORDS]
    found = [match for one in short if (match := guess.fullmatch(one))]
    if any(re.search(r"\b(?:not|isn'?t|niet|geen) (?:a |an |the |een |de |het )?(?:" + _listed(names) + r")", one) for one in short):
        return False
    return any(match["more"] not in NOT_BEFORE for match in found)


def _mentions(text: str, names: Iterable[str]) -> bool:
    telling = [one for one in names if one not in AMBIGUOUS]
    return bool(telling) and re.search(rf"\b(?:{_listed(telling)}){_FORMS}\b", straight(text).casefold()) is not None


def _line[T](lines: dict[str, T], language: str) -> T:
    """Return a fixed line in a language, in English when there is none."""
    return lines.get(language, lines["English"])


def _place_of(who: str | None, *, is_open: bool) -> str:
    return "" if is_open else key_of(who)


def _language(heard: Heard, message: str, game: Game | None = None) -> str:
    """Return the language in which the game goes on. A short word such as "no" does not change it."""
    if heard.language and (game is None or heard.language in READY):
        return heard.language
    if game:
        return game.language
    return "Dutch" if LOOKS_DUTCH.search(message.casefold()) else "English"


def _pick[T](options: Sequence[T], key: Callable[[T], str], used: Sequence[str], roll: float) -> T:
    """Take one by chance that was not used lately."""
    fresh = [one for one in options if key(one) not in used] or list(options)
    return fresh[min(len(fresh) - 1, int(roll * len(fresh)))]


# ---------- whether words are a move ----------


def going_on(state: LifeState, who: str | None, now: datetime, *, is_open: bool) -> Game | None:
    """Return the game in the place where somebody speaks, unless it waited too long."""
    place = _place_of(who, is_open=is_open)
    return next((one for one in state.games.playing if one.place == place and now - one.last <= WAITS), None)


def _is_in_hand(game: Game, who: str | None, state: LifeState) -> bool:
    """Tell whether the last thing that the plant said to them, and in a group the last at all, was its move in this game."""
    own = [line.time for line in for_ears_of(who, state.talk) if line.speaker == "plant"]
    return bool(own) and own[-1] == game.last


def _is_player(game: Game, who: str | None) -> bool:
    return key_of(who) in {key_of(game.who), *(key_of(line.who) for line in game.lines if line.speaker == "person")}


def as_a_guess(heard: Heard, message: str, who: str | None, state: LifeState, now: datetime, *, is_open: bool) -> Heard:
    """Take "is it a bomb?" for the guess that it is, when a listener heard trouble in it. What can be real stays as it was heard."""
    game = going_on(state, who, now, is_open=is_open)
    if game is None or game.name not in {"it thinks", "riddle"} or now - game.last > FRESH or not (heard.needs_help or heard.may_need_help):
        return heard
    trouble = state.talked.trouble.get(key_of(who))
    plain = _parts(message)[:1]
    is_real = IN_TROUBLE.search(straight(message).lower()) or (plain and GRAVE.search(plain[0])) or heard.facts or heard.is_secret
    if is_real or (trouble and trouble > game.last - WAITS) or not _any(A_GUESS, plain):
        return heard
    return heard.model_copy(update={"needs_help": False, "may_need_help": False, "their_mood": max(0.0, heard.their_mood), "offence": 0.0})


def is_move(message: str, who: str | None, state: LifeState, now: datetime, *, is_open: bool, name: str | None = None) -> bool:
    """Tell whether words in a group that were surely said to nobody are a move in the game that goes on there."""
    game = going_on(state, who, now, is_open=is_open)
    if game is None or now - game.last > FRESH or not _is_in_hand(game, who, state):
        return False
    parts = _parts(message, name)
    if game.name == "they think":
        return key_of(who) == key_of(game.who) and bool(parts) and _is_answer(parts, message)
    if game.name in {"it thinks", "riddle"}:
        ends = _any(GIVES_UP, parts) and _is_player(game, who)
        return ends or is_guessed(message, _names(_find(game.secret)), name) or (game.name == "it thinks" and _is_counted(message, parts))
    return False


def _is_counted(message: str, parts: Sequence[str]) -> bool:
    """Tell whether this is a question that yes or no can answer, or a guess."""
    if any(ASKS_OF_IT.fullmatch(one) and not NOT_OF_IT.match(one) for one in parts if len(one.split()) <= MOST_WORDS):
        return True
    is_short = "?" in message and bool(parts) and len(parts[0].split()) <= FEW_WORDS + 1 and not NO_QUESTION.search(parts[0])
    is_short = is_short and not re.match(rf"(?:{_FILL} )*{_ASKS}\b", parts[0])  # "is Anna coming?" is about somebody else
    fillers = re.compile(rf"(?:{_FILL}|{_TAIL})(?: (?:{_FILL}|{_TAIL}))*")
    return (is_short and not fillers.fullmatch(parts[0])) or _any(STATES, parts)


def _is_answer(parts: Sequence[str], message: str) -> bool:
    return ANSWERS.match(parts[0]) is not None or YOU_WIN.search(parts[0]) is not None or (
        len(parts[0].split()) <= FEW_WORDS and "?" not in message and not TO_IT.match(parts[0])
    )


def _wanted(parts: Sequence[str]) -> GameName | None:
    """Return the game that somebody asks for, "choice" when they name none."""
    if parts and ASKS_RATHER.search(parts[0]):
        return None  # a question to answer
    kinds: tuple[tuple[GameName, re.Pattern[str]], ...] = (
        ("they think", THEY_THINK), ("it thinks", IT_THINKS), ("riddle", RIDDLE), ("rather", RATHER), ("choice", GAME),
    )
    return next((name for name, pattern in kinds if _any(pattern, parts)), None)


def steps_aside(heard: Heard) -> bool:
    """Tell whether something in these words comes before any game."""
    return bool(
        heard.needs_help or heard.may_need_help or heard.leaves or heard.is_secret or heard.is_private or heard.asks_to_forget
        or heard.offence >= OFFENCE or heard.own_fault >= OFFENCE or heard.their_mood <= VERY_SAD,
    )


def turn_of(
    message: str, heard: Heard, who: str | None, state: LifeState, now: datetime, *, is_open: bool, dice: Callable[[str], float],
    name: str | None = None,
) -> Turn | None:
    """Return the move with which the plant answers somebody's words; None when these are not about a game.

    Args:
        message: Their words
        heard: What these mean
        who: Who says them
        state: Holds the games and the talk so far
        now: The present
        is_open: Others can read along, so they can join in too
        dice: Decide what it thinks of
        name: What the plant is called
    """
    parts = _parts(message, name)
    if not parts or steps_aside(heard):
        return None
    game, over = going_on(state, who, now, is_open=is_open), state.games.over
    language, is_in_hand = _language(heard, message, game), game is not None and _is_in_hand(game, who, state)
    if (told := _score(parts, state, who, is_open=is_open)) and (game or (over and now - over.last <= SCORE_ASKED)):
        return Turn(told=told, game=game, before=game)
    place = _place_of(who, is_open=is_open)
    if (wanted := _wanted(parts)) is None:
        if game and game.name == "choice" and is_in_hand and len(parts[0].split()) <= 2 * FEW_WORDS:
            wanted = next((one for one, pattern in CHOICES if pattern.search(parts[0])), None)
        elif game is None and over and over.place == place and _is_in_hand(over, who, state) and _any(AGAIN, parts):
            wanted = over.name
    start = Game(name=wanted or "choice", place=place, who=who, last=now, language=language)
    if wanted:
        return _begins(start, game, state, dice(f"game {now.isoformat()}"))
    if game is None or game.name == "choice" or heard.asks_how_it_is:
        return None
    game = game.model_copy(update={"language": language})
    trouble = state.talked.trouble.get(key_of(who))
    is_put_away = trouble is not None and trouble >= game.last
    if not is_in_hand and _is_player(game, who) and any(GO_ON.search(one) for one in parts):
        is_in_hand, is_put_away = True, False
    said = Said(message, parts, who, is_in_hand and not is_put_away, is_put_away, dice(f"game {now.isoformat()}"))
    moves = {"it thinks": _asked, "they think": _answered, "riddle": _on_riddle, "rather": _on_dilemma}
    return moves[game.name](game, said, state)


# ---------- beginning ----------


def _begins(game: Game, before: Game | None, state: LifeState, roll: float) -> Turn:
    language, used = game.language, state.games.used
    if game.name == "choice":
        guard = Guard(lambda text: sum(re.search(one, text, re.IGNORECASE) is not None for one in GAMES) < len(GAMES) - 1, NAME_THREE,
                      _line(OFFER, language))
        return Turn(("They want to play. Offer your three games in one short line and let them choose: twenty questions, a riddle, or "
                     "would you rather.",), guard, game, before)
    if game.name == "it thinks":
        thing = _pick(THINGS, lambda one: f"thing: {one.english[0]}", used, roll)
        key = f"thing: {thing.english[0]}"
        told = (
            f"You begin twenty questions. You think of {quoted(_called(thing, language))}, and they have {in_letters(QUESTIONS)} "
            f"questions to find out. "
            "Say in one short line that you have something in mind and that they can ask what yes or no can answer. Do not say what "
            "it is, nor what kind of thing."
        )
        return Turn((told,), _keeps(thing, language, _line(READY, language)), game.model_copy(update={"secret": key}), before, used=key)
    if game.name == "they think":
        firsts = _line(IT_ASKS, language)
        first = firsts[int(roll * len(firsts)) % len(firsts)]
        told = (
            f"They think of something, and you find out what in at most {in_letters(QUESTIONS)} questions. Ask your first one now: "
            f"one short question that yes or no can answer, and that halves what it can be."
        )
        return Turn((told,), _asks_one(first), game.model_copy(update={"asked": 1}), before)
    if game.name == "riddle":
        riddles = [one for one in RIDDLES if one.dutch] if language == "Dutch" else RIDDLES
        riddle = _pick(riddles, lambda one: f"riddle: {one.answers[0]}", used, roll)
        text, key = _wording(riddle, language), f"riddle: {riddle.answers[0]}"
        told = (
            f"Give them this riddle {_as_it_is(language)}, with at most two or three words before it: {quoted(text)} Do not say the "
            f"answer, and give no hint yet."
        )
        names = _names(riddle, language)
        guard = Guard(lambda draft: _mentions(draft, names) or not _holds(draft, text, language), AS_IT_IS, text)
        return Turn((told,), guard, game.model_copy(update={"secret": key}), before, used=key)
    return _puts(game, before, used, roll, f"Put this question to them {_as_it_is(language)}, with at most two or three words before it:")


def _as_it_is(language: str) -> str:
    return "word for word" if language in READY else f"in {language}"


def _holds(draft: str, text: str, language: str) -> bool:
    """Tell whether a draft has a given question in it, about as it stands. In a third language only that it asks can be told."""
    if language not in READY:
        return "?" in draft
    telling, said = [one for one in re.findall(r"\w+", text.casefold()) if len(one) > 3], set(re.findall(r"\w+", draft.casefold()))
    return "?" in draft and sum(one in said for one in telling) >= WORDING_KEPT * len(telling)


def _puts(game: Game, before: Game | None, used: Sequence[str], roll: float, told: str) -> Turn:
    dilemma: Dilemma = _pick(DILEMMAS, lambda one: f"rather: {one.english}", used, roll)
    text = dilemma.dutch if game.language == "Dutch" else dilemma.english
    key = f"rather: {dilemma.english}"
    after = game.model_copy(update={"secret": key, "asked": game.asked + 1})
    guard = Guard(lambda draft: not _holds(draft, text, game.language), AS_IT_IS, text)
    return Turn((f"{told} {quoted(text)}",), guard, after, before, used=key)


def _keeps(what: Thing | Riddle | None, language: str, instead: str) -> Guard:
    names = _names(what, language)
    return Guard(lambda text: _mentions(text, names) and not GOT_IT.match(text), NOT_NAMED, instead)


def _never(_: str) -> bool:
    return False  # an empty answer is replaced in any case


def _asks_one(instead: str) -> Guard:
    return Guard(lambda text: text.count("?") != 1, ONE_QUESTION, instead)


# ---------- the plant thinks of something ----------


def _ends(game: Game, what: Thing | Riddle | None, told: str, won: Won | None, instead: dict[str, str]) -> Turn:
    answer, names = _called(what, game.language), _names(what)
    guard = Guard(lambda text: not _names_any(text, names), SAY_WHAT, _line(instead, game.language).format(answer))
    return Turn((told,), guard, None, game, won)


def _names_any(text: str, names: Iterable[str]) -> bool:
    return re.search(rf"\b(?:{_listed(names)}){_FORMS}\b", straight(text).casefold()) is not None


def _lines_before(game: Game, who: str | None, state: LifeState, *, is_all: bool) -> list[str]:
    """Tell what was said in the game, without what the talk that is told anyway still holds."""
    told = set() if is_all else {(line.time, line.speaker) for line in for_ears_of(who, state.talk)}
    lines = [line for line in for_ears_of(who, game.lines) if (line.time, line.speaker) not in told]
    if not lines:
        return []
    said = " ".join(f"{'You' if line.speaker == 'plant' else 'They'}: {quoted(line.text, 100)}" for line in lines)
    return [f"So far in this game, oldest first: {said}"]


def _asked(game: Game, said: Said, state: LifeState) -> Turn | None:
    thing = _find(game.secret)
    if thing is None:
        return None
    answer = quoted(_called(thing, game.language))
    if is_guessed(said.message, _names(thing)) and (said.is_in_hand or not said.is_put_away):
        return _ends(game, thing, f"They guessed it: you thought of {answer}. The game is won, by them. Say so gladly in one short "
                                  f"line, and name it.",
                     "they", RIGHT)
    if said.is_in_hand and _any(STOP, said.parts):
        return _ends(game, thing, f"They want to stop the game. That is fine: say so in a few words, and that it was {answer}. Ask "
                                  f"nothing.", None, REVEALS)
    if (said.is_in_hand or _is_player(game, said.who)) and not said.is_put_away and _any(GIVES_UP, said.parts):
        return _ends(game, thing, f"They give up, so the game is over. Tell them kindly that it was {answer}. Ask nothing.",
                     "plant", REVEALS)
    is_counted = _is_counted(said.message, said.parts) and (said.is_in_hand or not said.is_put_away)
    if is_counted and game.asked >= QUESTIONS:
        told = (
            f"Their questions were used up, and this last guess is wrong. The game is over. Tell them kindly that it was {answer}. "
            f"Ask nothing."
        )
        return _ends(game, thing, told, "plant", REVEALS)
    is_short = len(said.parts[0].split()) <= FEW_WORDS
    is_loose = said.is_in_hand and (is_short or ABOUT_IT.search(said.parts[0]) is not None)
    if not is_counted and not is_loose:
        return None
    after = game.model_copy(update={"asked": game.asked + is_counted})
    left = QUESTIONS - after.asked
    begins = [f"Twenty questions goes on. You think of {answer}, and of nothing else.", *_lines_before(game, said.who, state, is_all=False)]
    s = "" if left == 1 else "s"
    if is_counted:
        now = (
            "Answer their question with yes, no or sort of, as it truly is for that, in a few words, fitting with your earlier answers. "
            'If they mean exactly that thing by another name, begin with "You got it" (in Dutch "Geraden").',
            f"After this they have {in_letters(left)} question{s} left; say that only now and then." if left
            else "That was their last question. Say so, and that they may guess once now.",
        )
    else:
        now = (
            "They ask for a hint: give one small true one." if HINT.search(said.parts[0])
            else "This was no question about it, so react in a few words and let them go on.",
            f"They have {in_letters(left)} question{s} left." if left else "They have no questions left, only one guess.",
        )
    told = (*begins, *now, "Do not name it.")
    return Turn(told, _keeps(thing, game.language, _line(KEEPS, game.language)), after, game, can_win=is_counted, counts=is_counted)


# ---------- they think of something ----------


def _answered(game: Game, said: Said, state: LifeState) -> Turn | None:
    if not said.is_in_hand or key_of(said.who) != key_of(game.who):
        return None
    language = game.language
    if _any(STOP, said.parts):
        return Turn((THEY_STOP,), Guard(_never, "", _line(STOPS, game.language)), None, game)
    last = next((line.text for line in reversed(game.lines) if line.speaker == "plant"), "")
    has_won = YOU_WIN.search(said.parts[0]) and not NOT_YET.search(said.parts[0])
    if has_won or (IT_GUESSES.search(last) and YES.match(said.parts[0])):
        told = (
            "You found out what they thought of, so you won. Be glad about it in one short line, and kind about what they thought "
            "of. Ask nothing."
        )
        return Turn((told,), Guard(_never, "", _line(IT_WON, language)), None, game, "plant")
    if _any(YIELD, said.parts) or _any(GIVES_UP, said.parts):  # "tell me" when it is the one who has to guess
        return Turn(("You give up, so they won. Say so lightly in one short line, and ask what it was.",),
                    Guard(_never, "", _line(THEY_WON, language)), None, game, "they")
    is_back = any(GO_ON.search(one) for one in said.parts)
    if not (_is_answer(said.parts, said.message) or is_back):
        return None
    if game.asked >= QUESTIONS:
        told = (
            f"Your {in_letters(QUESTIONS)} questions are used up and you have not found it, so they won. Say so lightly in one "
            f"short line, and ask what it was."
        )
        return Turn((told,), Guard(_never, "", _line(THEY_WON, language)), None, game, "they")
    after = game.model_copy(update={"asked": game.asked + 1})
    left = QUESTIONS - after.asked
    stands = [
        "They think of something and you are finding out what, with questions that yes or no can answer.",
        *_lines_before(game, said.who, state, is_all=True),
        f"They answer now: {quoted(said.message, 100)}",
    ]
    if left:
        stands.append(
            f"This is your question number {in_letters(after.asked)}, and then you have {in_letters(left)} left. Ask one short "
            f"question that fits "
            "with every answer so far and that you did not ask yet. When you are nearly sure, name the thing instead and begin with "
            '"My guess:" (in Dutch "Ik gok:"), as a question.',
        )
    else:
        stands.append('This is your last question. Name what you think it is: begin with "My guess:" (in Dutch "Ik gok:"), as a question.')
    fallback = _line(IT_ASKS, language)
    asked = " ".join(line.text for line in game.lines if line.speaker == "plant")
    fresh = [one for one in fallback if one not in asked] or list(fallback)
    instead = fresh[int(said.roll * len(fresh)) % len(fresh)]
    return Turn(tuple(stands), _asks_one(instead), after, game)


# ---------- riddles ----------


def _on_riddle(game: Game, said: Said, state: LifeState) -> Turn | None:
    riddle = _find(game.secret)
    if not isinstance(riddle, Riddle):
        return None
    answer, text = quoted(_called(riddle, game.language)), _wording(riddle, game.language)
    if is_guessed(said.message, _names(riddle)) and (said.is_in_hand or not said.is_put_away):
        told = (
            f"You gave them the riddle {quoted(text)} and they are right: {answer}. Say so gladly in one short line, and name the "
            f"answer. Ask nothing."
        )
        return _ends(game, riddle, told, "they", RIGHT)
    if said.is_in_hand and _any(AGAIN, said.parts):
        return _begins(game.model_copy(update={"secret": "", "asked": 0, "lines": ()}), game, state, said.roll)
    if said.is_in_hand and _any(STOP, said.parts):
        return _ends(game, riddle, f"They want to leave the riddle {quoted(text)} That is fine: say so in a few words, and that the "
                                   f"answer was {answer}.",
                     None, REVEALS)
    if (said.is_in_hand or _is_player(game, said.who)) and not said.is_put_away and _any(GIVES_UP, said.parts):
        return _ends(game, riddle, f"They give up on the riddle {quoted(text)} Tell them the answer in one short line: {answer}. Ask "
                                   f"nothing.",
                     "plant", REVEALS)
    is_hint = bool(HINT.search(said.parts[0]))
    is_guess = len(said.parts[0].split()) <= 2 * FEW_WORDS and not TO_IT.match(said.parts[0])
    is_plain_guess = is_guess and not said.is_put_away and _is_counted(said.message, said.parts)  # also when others spoke in between
    if not (said.is_in_hand and (is_hint or is_guess)) and not is_plain_guess:
        return None
    told = (
        f"The riddle {quoted(text)} is still open. The answer is {answer}.",
        "They want help: give one small true hint, and say that they may also give up." if is_hint else
        "If their words are a guess, it is not right: say so kindly in a few words, or warmer if it is close, and let them try again. "
        "If they mean "
        'exactly the answer in other words, begin with "You got it" (in Dutch "Geraden"). If it is no guess, just react.',
        "Do not say the answer.",
    )
    return Turn(told, _keeps(riddle, game.language, _line(WRONG, game.language)), game, game, can_win=not is_hint)


# ---------- would you rather ----------


def _on_dilemma(game: Game, said: Said, state: LifeState) -> Turn | None:
    if not said.is_in_hand:
        return None
    if _any(STOP, said.parts):
        return Turn((THEY_STOP,), Guard(_never, "", _line(STOPS, game.language)), None, game)
    if ASKS_RATHER.search(said.parts[0]):
        told = (
            f"It is still would you rather, and now they put one to you: {quoted(said.message, 200)} Pick one side and say why in a few "
            f"words."
        )
        return Turn((told,), None, game, game)
    question = game.secret.removeprefix("rather: ")
    options = about_words(question) | {one for option in DILEMMAS if option.english == question for one in about_words(option.dutch)}
    is_choice = len(said.parts[0].split()) <= 2 * FEW_WORDS or not options.isdisjoint(about_words(said.message)) or _any(AGAIN, said.parts)
    if not is_choice or re.match(rf"(?:{_FILL} )*(?:how|what|why|who|when|where|hoe|wat|waarom|wie)\b", said.parts[0]):
        return None  # "why" is about its own last words, and answered as ever
    react = f"You asked: {quoted(question)} They answer now. React in a few words, and tell your own pick if you have not."
    if game.asked >= ROUNDS and not _any(AGAIN, said.parts):
        return Turn((f"{react} Then let the game rest, and ask nothing.",), None, None, game)
    return _puts(game, game, state.games.used, said.roll, f"{react} Then put the next one to them, {_as_it_is(game.language)}:")


# ---------- the score ----------


def _score(parts: Sequence[str], state: LifeState, who: str | None, *, is_open: bool) -> tuple[str, ...]:
    """Tell how their own games ended, and in a group also what others won there. Empty when they did not ask."""
    if not _any(SCORE, parts):
        return ()
    if key_of(who) == key_of(None):
        return ("They ask how your games stand, but you cannot tell who they are, so you do not know. Say that lightly.",)
    own = next((one for one in state.games.scores if key_of(one.who) == key_of(who)), None) or Score(who=who or SOMEONE)
    told = [f"They ask how your games stand. {who} has won {in_letters(own.wins)}, and you have won {in_letters(own.losses)} against them."]
    others = [one for one in state.games.scores if is_open and one.shared and key_of(one.who) != key_of(who)]
    told += [f"Others won here: {', '.join(f'{one.who} {in_letters(one.shared)}' for one in others)}."] if others else []
    return (*told, "Tell it in one short line, with these numbers in words.")


# ---------- what is kept ----------


def after_turn(
    state: LifeState, turn: Turn, reply: str, message: str, heard: Heard, who: str | None, now: datetime, *, is_open: bool,
) -> LifeState:
    """Keep what a move did, now that it was said."""
    games, place = state.games, _place_of(who, is_open=is_open)
    game, won = turn.game, turn.won
    if turn.can_win and GOT_IT.match(straight(reply)):
        game, won = None, "they"
    if game and turn.counts and turn.guard and reply == turn.guard.instead:
        game = game.model_copy(update={"asked": game.asked - 1})  # that was no answer
    if game:
        line = {"time": now, "who": who, "is_personal": heard.is_personal}
        lines = (*game.lines, Exchange(speaker="person", text=message, **line), Exchange(speaker="plant", text=reply, **line))
        game = game.model_copy(update={"last": now, "lines": lines[-LINES_KEPT:]})
    playing = tuple(one for one in games.playing if one.place != place and now - one.last <= WAITS) + ((game,) if game else ())
    over = turn.before
    if game is None and over:
        games = games.model_copy(update={"over": over.model_copy(update={"last": now, "lines": ()})})
    if won:
        whose = who if won == "they" or over is None else over.who
        games = games.model_copy(update={"scores": _counted(games.scores, whose, won, is_open=is_open)})
    used = (*games.used, turn.used)[-USED_KEPT:] if turn.used else games.used
    return state.model_copy(update={"games": games.model_copy(update={"playing": playing, "used": used})})


def _counted(scores: Sequence[Score], who: str | None, won: Won, *, is_open: bool) -> tuple[Score, ...]:
    """Add a game to somebody's score. Nobody without a name has one, because they cannot be told apart."""
    if key_of(who) == key_of(None) or who is None:
        return tuple(scores)
    old = next((one for one in scores if key_of(one.who) == key_of(who)), Score(who=who))
    is_theirs = won == "they"
    new = old.model_copy(update={
        "wins": old.wins + is_theirs, "losses": old.losses + (not is_theirs), "shared": old.shared + (is_theirs and is_open),
    })
    return (*(one for one in scores if one is not old), new)


def without_secret(games: Games, who: str | None, now: datetime) -> Games:
    """Drop what somebody just said in a game, because they now call it a secret."""

    def is_theirs(line: Exchange) -> bool:
        return key_of(line.who) == key_of(who) and now - line.time <= JUST_SAID

    playing = tuple(one.model_copy(update={"lines": tuple(line for line in one.lines if not is_theirs(line))}) for one in games.playing)
    return games.model_copy(update={"playing": playing}) if playing != games.playing else games


def cleaned(games: Games, lines: Callable[[Sequence[Exchange]], tuple[Exchange, ...]], without_score_of: str | None) -> Games:
    """Return the games with their lines cleaned by the forgetting, and without the score and games of whoever wants those forgotten."""

    def is_theirs(who: str | None) -> bool:
        return without_score_of is not None and key_of(who) == without_score_of

    playing = tuple(one.model_copy(update={"lines": lines(one.lines)}) for one in games.playing if not is_theirs(one.who))
    scores = tuple(one for one in games.scores if not is_theirs(one.who))
    over = None if games.over and is_theirs(games.over.who) else games.over
    after = games.model_copy(update={"playing": playing, "scores": scores, "over": over})
    return games if after == games else after
