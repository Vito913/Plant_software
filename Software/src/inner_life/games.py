"""Small games: twenty questions both ways, riddles, and "would you rather". Limits: MATH.md, 9p.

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
from .opinions import OFFENCE, SOMEONE, key_of
from .own_mind import SAD, TROUBLE_LASTS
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
VERY_SAD: Final = -0.4  # their mood from which nothing is a move; `FEELS_BAD` in `moment.py`, so what is kept as trouble is never one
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
        name: What the plant is called
        is_low: They do not sound well, so that only a plain move is one, and a question never replaces a kind answer
    """

    message: str
    parts: Sequence[str]
    who: str | None
    is_in_hand: bool
    is_put_away: bool
    roll: float
    name: str | None = None
    is_low: bool = False


# ---------- how words are read ----------

_WILLING: Final = (  # what can stand before a wish; "no" is in none of these, because "no 20 questions please" is no wish
    r"(?:hey|hi|hello|yo|ok|okay|so|well|h+m+|u+m+|u+h+|oh|ah|wait|then|and|but|alright|right|now|cool|nice|great|lol|"
    r"(?:ha){2,}h?|yes|yeah|yep|sure|please|pls|also|guys|everyone|hoi|hallo|he|hé|nou|dus|en|maar|eh|oke|oké|ja|goed|leuk)"
)
_FILL: Final = rf"(?:{_WILLING}|no|nope|nee)"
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
    return re.compile(rf"(?:{_WILLING} )*(?:{ask}(?:{_SOME} )?(?:{_SMALL} )?)?(?:{what})(?: {_PLAY})?(?: {_TAIL})*")


GAME: Final = re.compile(
    # "What about the game?" is about one that they know
    rf"(?:{_WILLING} )*(?:{_LETS} (?:{_PLAY} )?|{_PLAY} )(?:(?!the|het){_SOME} )?(?:{_SMALL} )?(?:games?|spel|spelletjes?|spellen)"
    rf"(?: {_PLAY})?(?: {_TAIL})*|(?:{_WILLING} )*game time(?: {_TAIL})*",
)
# "Can you think of something?" and "I'll think of something" are ordinary words, so the guessing has to be in them
IT_THINKS: Final = _asks_for(
    rf"{_NUMBER}(?: (?:game|you think(?: of something)?|i guess|jij denkt|ik raad))?|"
    r"(?:you )?think of something (?:and )?(?:i|we)(?:'ll| will)? guess(?: it)?|(?:neem|neem jij|jij neemt) iets in gedachten|"
    r"(?:denk|bedenk|neem) (?:jij )?iets (?:en )?(?:ik|wij) raad(?:en)?(?: het)?|(?:i|we)(?:'ll| will)? guess what you'?re "
    r"thinking(?: of)?",
)
_YOU_GUESS: Final = r"(?:and )?(?:you|u) (?:can |have to )?guess(?: it)?"
_A_THING: Final = r"(?:something|an? (?:animal|thing|object|word|food|place|person))"
THEY_THINK: Final = _asks_for(
    rf"(?:{_NUMBER} )?(?:i'?m|i am) thinking of {_A_THING}(?: {_YOU_GUESS})?|"
    rf"(?:i'?ll|i will|i|we|let me) think of {_A_THING} {_YOU_GUESS}|"
    rf"{_NUMBER} (?:you|u|jij) (?:guess|raadt?)(?: it| het)?|"
    rf"(?:can you )?guess what i'?m thinking(?: of| about)?|{_NUMBER} i think(?: of something)?|"
    r"ik (?:denk aan iets|(?:neem|heb) iets in gedachten)(?: (?:en )?jij raadt(?: het)?)?|ik (?:neem|heb) iets (?:en )?jij raadt(?: het)?|"
    r"raad (?:eens )?waar ik aan denk",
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
    rf"(?:(?:{_WILLING} )*{_GIVE} (?:{_ANY} )?(?:{_KIND} )*|(?:(?:ok|okay|hey|yo|now|and|then|a|new|een|nieuw|ander) )*)"
    r"(?:riddles?|raadsels?(?:tje)?)"
    rf"(?: (?:for (?:me|us)|time|game|or (?:a )?joke|voor (?:mij|ons)))?(?: {_TAIL})*|(?:{_WILLING} )*riddle me(?: this)?",
)
RATHER: Final = _asks_for(r"would you rather(?: (?:questions?|game))?|zou je liever|wat heb je liever")
ASKS_RATHER: Final = re.compile(r"\b(?:would (?:you|u) rather|zou je liever|heb je liever|wil je liever) \w+.* (?:or|of) \w+")
# In a longer message only words that ask for it, or tell who guesses: "my exam has 40 pages, 20 questions" asks for no game
ASKS_FOR_ONE: Final = re.compile(rf"(?:{_WILLING} )*(?:{_LETS}|{_PLAY}|{_GIVE}|game time|riddle me)\b|.*\b(?:guess|raad(?:en|t)?)\b")


def _picks(what: str) -> str:
    """Match a whole line that picks one, such as "the second one please"; "two minutes, brb" picks none."""
    return rf"^(?:{_WILLING} )*(?:(?:the|number|option|de|nummer) )?(?:{what})(?: (?:one|is (?:fine|good)))?(?: {_TAIL})*$"


CHOICES: Final[tuple[tuple[GameName, re.Pattern[str]], ...]] = (
    ("riddle", re.compile(rf"\b(?:riddles?|raadsels?(?:tje)?)\b|{_picks('second|2nd|two|2|tweede|twee|middle')}")),
    ("rather", re.compile(
        rf"\b(?:would you rather|(?:zou|heb) je liever)\b|{_picks('rather|liever|third|3rd|three|3|last|derde|drie|laatste')}",
    )),
    ("they think", re.compile(r"\b(?:i'?ll think|i think of|i'?m thinking of|you guess|jij raadt?|ik denk)\b")),
    ("it thinks", re.compile(
        rf"\b(?:{_NUMBER}|(?:the|de) (?:questions|vragen)|you think of|(?:you|u) (?:pick|choose|decide)|surprise (?:me|us)|dunno|idk|"
        r"(?:don'?t|doesn'?t) (?:care|know|matter)|kies jij|jij mag kiezen|(?:maakt|weet) (?:het |me )?niet(?: uit)?)\b|"
        + _picks("questions|vragen|think of something|bedenk iets|first|1st|one|1|eerste|whatever(?: you (?:want|like))?|"
                 "any(?: of (?:them|those))?|either|yes|yeah|yep|sure|ok|okay|ja|oke|oké"),
    )),
)
NO_CHOICE: Final = re.compile(  # "I don't care" is one
    r"\b(?:no|not|nope|nah|never|later|nee|niet|geen|straks|(?:don'?t|doesn'?t)(?! (?:care|know|matter)\b))\b"
    r"(?<!maakt niet)(?<!maakt me niet)(?<!maakt het niet)(?<!weet niet)(?<!weet het niet)",
)
AGAIN: Final = re.compile(
    rf"(?:{_WILLING} )*(?:(?:one more|another(?: one| round| game)?|again|next(?: one)?|more|play again|rematch|give me another(?: one)?|"
    rf"nog (?:een|eentje|één|een keer)|opnieuw|volgende)(?: {_TAIL})*)",
)
_GAME: Final = (
    r"(?:(?:the|this|that|these|het|dit|de|een|with|met|any|more) )*(?:games?|riddles?|questions|spel(?:letjes?)?|"
    r"raadsels?|vragen)"
)
STOP: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:(?:let'?s|lets|can we|(?:can|could) you|i want to|wanna) )?(?:stop|quit|end)(?: it| (?:playing|"
    rf"asking)(?: {_GAME})?|"
    rf" {_GAME})?|i quit|"
    rf"enough|that'?s enough|no more(?: {_GAME})?|i'?m (?:done|bored)(?: with (?:this|it|the game))?|"
    rf"(?:let'?s|lets|let us) not(?: play)?(?: {_GAME})?|"
    rf"(?:i|we) (?:don'?t|do not) (?:want to|wanna) play(?: {_GAME})?|something else|never ?mind|"
    rf"stop(?:pen)?(?: maar| ermee| {_GAME})?|hou(?:d)? (?:er ?mee )?op|genoeg|(?:ik|we|wij) (?:stop(?:pen)?|"
    rf"wil(?:len)? stoppen)(?: ermee| {_GAME})?|"
    rf"(?:ik heb )?geen zin meer|ik (?:wil niet(?: meer)?(?: {_GAME})? spelen)|laat maar|laten we niet(?: meer)? spelen|"
    rf"(?:zullen we |laten we |kunnen we )?(?:er ?mee )?(?:stoppen|ophouden)(?: {_GAME})?)(?: (?:any ?more|{_TAIL}))*",
)
GIVES_UP: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:idk|dunno|no idea|no clue|i don'?t know|geen idee|(?:ik )?weet (?:ik )?het niet) )?"
    r"(?:(?:i|we) give up(?: (?:what (?:is|was) it|tell me))?|i surrender|"
    r"(?:(?<=idea )|(?<=know )|(?<=clue )|(?<=dunno )|(?<=idk ))what is it|"
    rf"(?:just )?(?:tell|show) (?:me|us)(?: (?:the answer|what it (?:is|was)))?|"
    r"what'?s the answer|what is the answer|what was it|(?:just )?say it|the answer please|"
    rf"ik geef(?: het| me)? op|ik geef (?:het|me) over|zeg het(?: maar| dan)?|vertel (?:het )?(?:maar|dan)|"
    rf"wat is het antwoord|wat was het)(?: {_TAIL})*",
)
# Ends a game also beside other words. "Tell me", "stop" and "never mind" do so only alone: "tell me, is it alive?" goes on
CLEARLY_ENDS: Final = re.compile(
    r"\b(?:give up|surrender|the answer|i quit|play(?:ing)?|games?|riddles?|let'?s stop|can we stop|i want to stop|geef|antwoord|"
    r"spel(?:en|letjes?)?|"
    r"raadsels?|stoppen|ermee|ik stop)\b",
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
    r"\b(?:back to (?:the|our) (?:game|riddle)|next question|where were we|(?:go|going|carry) on with (?:the|our) (?:game|riddle)|"
    r"continue (?:the|our) (?:game|riddle)|volgende vraag|terug naar het (?:spel|raadsel)|verder met het (?:spel|raadsel))\b|"
    # "The game last night" is another one
    rf"^(?:{_FILL} )*(?:(?:what|how) about )?(?:the|our|het|ons) (?:game|riddle|spel|raadsel)(?: {_TAIL})*$",
)
LOOKS_DUTCH: Final = re.compile(r"\b(?:raadsels?(?:tje)?|spel(?:letje)?|vragen|zullen|laten we|een|liever|gedachten|ik)\b")
# Words to the plant or about somebody, which are no guess and no answer
TO_IT: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:are |do |did |can |could |have |will )?(?:you|u|je|jij)\b|how\b|why\b|what\b|who\b|when\b|where\b|hoe\b|"
    rf"waarom\b|wat\b|wie\b|"
    r"wanneer\b|waar\b|"
    r"(?:my|our|mijn) \w+ \w+|(?:i|we|ik|wij)(?:'m|'ve)?\b(?! (?:think|guess|say|know|denk|gok)))",
)
TO_YOU: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:are|do|did|can|could|have|will|would|kun|kan|wil|heb|ben|doe) )?(?:you|u|je|jij)\b(?! (?:can|kunt)\b)",
)
# Said to anybody and at any time: they go away for a moment, greet or thank
IN_PASSING: Final = re.compile(
    rf"(?:{_FILL} )*(?:brb|bbl|gtg|afk|(?:(?:just|give me) )?(?:one|a|two|1|2|een|five|5) (?:secs?|seconds?|mins?|minutes?|moment|"
    rf"seconde|minuut)|"
    r"wait|hold on|hang on|coming|back|i'?m back|momentje|wacht|ben zo terug|(?:good |goede?)?(?:morning|evening|night|morgen|middag|avond|"
    r"nacht)|bye|doei|later|thanks|thank you|thx|dank je|bedankt|dinner|food'?s?|lunch|eten)\b.*",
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
ASKS_OF_IT: Final = re.compile(
    rf"(?:{_FILL} )*(?:{_ASKS} (?:it|they|het|ie|hij)\b.*|"
    r"(?:can|could|would|will|do|does|should|kan|kun|zou|vind|heb|moet|eet|gebruik) (?:\w+ ){1,3}?(?:it|them|het|hem)\b.*)",
)
NOT_OF_IT: Final = re.compile(
    rf"(?:{_FILL} )*(?:is it (?:(?:ok|okay|fine|true|possible|cool|alright) (?:if|that|to)|my turn|your turn)\b|"
    r"does (?:it|that) matter|"
    r"(?:do|did|can|could|would|have) (?:you|u) (?:just |ever |really )?(?:repeat|mean|get|say|explain|spell|tell|remember|know|"
    r"understand|like|help|send|show|"
    r"feel|change|forget|think|guess|hear)\b|kun je (?:het )?(?:herhalen|uitleggen)|"
    # the weather, and what somebody will do
    r".*\b(?:raining|snowing|coming|tonight|tomorrow|yesterday|this (?:evening|weekend)|regent|sneeuwt|vanavond|gisteren)\b)",
)
# Between other people "it" can be anything, so only the plainest question is for the plant when nobody said so
PLAINLY_OF_IT: Final = re.compile(
    rf"(?:{_FILL} )*(?:is|does|can|could|has|would|leeft|kan|heeft|past|groeit|zit|beweegt|wordt) (?:it|het)\b(?!.*\b(?:"
    r"you|your|u|me|my|mine|we|us|our|i|he|she|him|her|his|they|them|there|here|still|yet|already|now|today|again|over|on|off|open|closed|"
    r"ready|done|working|works?|late|time|ok|okay|fine|true|good|bad|worth|for|if|that|jij|je|jouw|ik|mij|mijn|wij|hij|zij|daar|"
    r"hier|nog|al|nu|"
    r"vandaag|weer|klaar|laat|goed|waar|voor|als|dat)\b).+|(?:leeft|groeit|beweegt) het",
)
NO_QUESTION: Final = re.compile(
    r"\b(?:what|why|how|who|when|where|which|wat|waarom|hoe|wie|wanneer|waar|welke?|you|your|u|i|my|me|we|je|jij|jouw|ik|mijn|"
    r"huh|really|seriously|sure|echt|serieus|ready|hello|there|anyone|someone|sorry|wait|tonight|tomorrow|today|vanavond|vandaag)\b",
)
# "It's a nice day" is none: a guess in more words than one is told by its question mark
STATES: Final = re.compile(
    rf"(?:{_FILL} )*(?:(?:it'?s|its|it is|i think it'?s|i guess|my guess is|het is|ik gok|ik denk) )?(?:a|an|een) "
    r"(?!(?:bit|lot|few|while|moment|minute|sec|second|shame|pity|joke|mess|beetje|tijdje|grap|zooi)\b)\w+",
)

# What can stand before the name in a guess
_GUESS: Final = (
    r"(?:is it|isn'?t it|it is|it'?s|its|is this|is that|(?:are )?(?:you|u)(?:'?re| are)? thinking (?:of|about)|(?:could|can|might|"
    r"must|would) it be|"
    r"it (?:could|must|might|has to) be|must be|i think|i guess|i(?:'d)? say|(?:my )?(?:final |last )?(?:guess|answer)(?: is)?|"
    r"(?:is )?the answer(?: is)?|maybe|perhaps|probably|definitely|obviously|surely|got it|i know(?: it)?|"
    r"is het|het is|'t is|(?:je )?denkt? (?:je )?aan|ik (?:denk|gok)(?: op| aan| dat het)?|misschien|volgens mij(?: is het)?|"
    r"(?:zou|kan) het|(?:is )?het antwoord(?: is)?)"
)
NOT_BEFORE: Final = frozenset(
    """
    like not than or no nor isn't hot toy teddy fake stuffed eat eats on in with without near under for by to from of and at as zoals geen
    niet dan bij op met zonder voor naar van aan door per my our his her their mijn ons onze zijn haar hun what what's whats which such
    wat welke
    """.split(),  # noqa: SIM905 - one word a line would hide them
)
# Names that are also everyday words, so that only "a bee" or "it's the road" names them, and "maybe tomorrow" guesses nothing
AMBIGUOUS: Final = frozenset(
    """
    weg pad steps stream watch quiet air flu path put phone plane fly bij want licht light morgen tomorrow name naam key cold age gear saw
    zip
    """.split(),  # noqa: SIM905 - one word a line would hide them
)
GREETS: Final = frozenset({"morgen"})  # alone it is a greeting, and the model can still find it right
_ARTICLE: Final = r"(?:a|an|the|een|de|het)"
_FORMS: Final = r"(?:'?s|es)?"
_FORMS_DUTCH: Final = r"(?:'?s|es|en|n|je|tje|pje)?"  # not after an English name: "it has never been" names no bee
_THINKS: Final = r"(?:h+m+|u+m+|u+h+|oh|ah|eh)"
FORGETS_ALL: Final = (  # not "everything about my exam"
    r"(?:everything|alles)\b(?! (?:(?:that )?i (?:said|told you) |(?:wat|dat) ik zei )?(?:about|over|van) (?!me\b|mij\b))"
)
FORGETS: Final = re.compile(
    rf"\b(?:(?:my|our|the|mijn|onze|de|het) (?:scores?|wins?|games?|stand|spel(?:letjes?|len)?)\b|{FORGETS_ALL})", re.IGNORECASE,
)
GOT_IT: Final = re.compile(r"\W*(?:you(?:'ve)? got it|you guessed it|geraden|je hebt het)\b", re.IGNORECASE)

# When they think of something
SHORT_ANSWER: Final = re.compile(
    rf"(?:(?:{_THINKS}|well|nou) )*(?:yes|yeah|yep|yup|no|nope|nah|sort of|kind of|kinda|sometimes|not really|ja|jep|jawel|nee|neen|"
    rf"soms|een beetje|"
    r"niet echt|zoiets)(?: (?:it (?:is|does|can|has|isn'?t|doesn'?t|can'?t|hasn'?t)|not really|sort of|kind of|sometimes|not always))?",
)
ANSWERS: Final = re.compile(
    r"(?:h+m+ |well |oh |uh+ |um+ |nou |eh )*(?:yes|yeah|yep|yup|ye|ya|no|nope|nah|sort of|kind of|kinda|maybe|perhaps|sometimes|"
    r"often|usually|mostly|"
    r"not (?:really|quite|always|exactly)|partly|depends|it depends|it can|it does|(?:it is|it'?s)(?! (?:my|your|our|his|her|"
    r"time)\b)|correct|right|wrong|true|false|exactly|"
    r"almost|close|"
    r"very|definitely|absolutely|of course|idk|i don'?t know|both|neither|never|always|ja|jep|jawel|nee|neen|soms|vaak|meestal|een beetje|"
    r"misschien|klopt|fout|goed|bijna|niet (?:echt|altijd|helemaal)|zoiets|hangt er ?van ?af|weet ik niet|geen idee|zeker|tuurlijk)\b",
)
YES: Final = re.compile(r"(?:h+m+ |oh |omg |wow )*(?:yes|yeah|yep|yup|ye|ya|correct|right|exactly|true|indeed|ja|jep|klopt|goed|"
                        r"inderdaad)\b")
YOU_WIN: Final = re.compile(
    r"\b(?:(?:you|u)(?:'ve)? (?:got|guessed) it|(?:you|u) (?:win|won)|well done|bingo|goed geraden|je hebt "
    r"(?:het|gewonnen)|je wint)\b",
)
THAT_IS_IT: Final = re.compile(rf"(?:{_FILL} )*(?:(?:that|this)(?:'s| is) it|dat is het)(?: {_TAIL})*")  # not "that's it for today"
NOT_YET: Final = re.compile(r"\b(?:not(?! bad\b)|no|nope|almost|nearly|close|haven'?t|didn'?t|isn'?t|niet|geen|nee|bijna)\b")
IT_GUESSES: Final = re.compile(r"\bmy (?:final |last |big )?guess\b|\b(?:ik gok|mijn (?:laatste )?gok)\b", re.IGNORECASE)

# "Is it a bomb?" is a guess, and no cry for help. Only things to hold are on this list: illness, violence, loss and fire stay serious,
# and so does "it's a bomb", which asks nothing
A_GUESS: Final = re.compile(
    rf"(?:(?:{_THINKS}|ok|okay|so) )*(?:is it|is het|(?:are )?you(?:'re)? thinking of|could it be) (?:a|an|een) "
    r"(?:bomb|gun|pistol|rifle|knife|sword|axe|dagger|cannon|grenade|weapon|bom|pistool|geweer|mes|zwaard|bijl|dolk|kanon|granaat|wapen)",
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


_NOTHING_ELSE: Final = re.compile(
    rf"(?:{_FILL}|{_TAIL}|thanks|thank you|thx|sorry|bedankt|dank je|ready|klaar|i know)"
    rf"(?: (?:{_FILL}|{_TAIL}|thanks|thank you|thx|sorry|bedankt|dank je|ready|klaar|i know))*",
)


def _is_all(part: str, parts: Sequence[str]) -> bool:
    """Tell whether a part of a message is all that it says, but for words such as "ok" and "please"."""
    return part == parts[0] or all(one == part or _NOTHING_ELSE.fullmatch(one) for one in parts[1:])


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


def _is_said(pattern: re.Pattern[str], message: str, parts: Sequence[str]) -> bool:
    """Tell whether a message says this and no more, so that it can end a game. A question or guess beside it is what counts then."""
    found = [one for one in parts if len(one.split()) <= MOST_WORDS and pattern.fullmatch(one)]
    if not found or parts[0] in found:
        return bool(found)
    if any(_is_counted(message, [one]) for one in parts[1:] if one not in found):
        return False
    return any(_is_all(one, parts) or CLEARLY_ENDS.search(one) for one in found)


def is_guessed(message: str, names: Sequence[str], name: str | None = None) -> bool:
    """Tell whether a message guesses one of these names, and does not only compare with it: "bigger than a cat" guesses no cat."""
    parts = [one for one in _parts(message, name) if len(one.split()) <= MOST_WORDS]
    if not names or not parts:
        return False
    if any(re.search(rf"\b(?:not|isn'?t|niet|geen) (?:{_ARTICLE} )?(?:{_listed(names)})", one) for one in parts):
        return False
    called, everyday = _formed(names), _formed(one for one in names if one in AMBIGUOUS)
    word = rf"(?!(?:{called})(?: |$))(?!{_ARTICLE} )[\w']+"  # that is no name itself, nor begins one such as "your name"
    guess = re.compile(
        rf"(?:{_FILL} )*(?P<asks>(?:{_GUESS} )(?:(?:{_FILL}|{_GUESS}) )*)?(?:(?P<more>{word}) )?"
        rf"(?:(?P<article>{_ARTICLE}|(?!(?:{called})(?: |$))(?:your|some|one|je)) )?(?:(?P<kind>{word}) )?(?P<name>{called})(?: {_TAIL})*",
    )
    alone = re.compile(rf"(?:(?:{_THINKS}|ok|okay|wait|yes|nou|maybe|misschien) )*(?P<name>{called})(?: (?:maybe|misschien|right|"
                       rf"toch|bro|lol|please))*")
    questions = " ".join(_parts(" . ".join(re.findall(r"[^.!?,;:\n]+\?", message)), name)[:1])
    for one in parts:
        bare = alone.fullmatch(one) if _is_all(one, parts) else None
        if bare and (not re.fullmatch(everyday, bare["name"]) or (one == bare["name"] and one not in GREETS)):
            return True
        found = guess.fullmatch(one)
        if found is None or {found["more"], found["kind"]} & NOT_BEFORE:
            continue
        has_article = re.fullmatch(_ARTICLE, found["article"] or "") is not None
        if re.fullmatch(everyday, found["name"]):
            is_asked = re.search(r"\bis (?:it|het) $", found["asks"] or "") is not None and not (found["more"] or found["kind"])
            has_article = has_article and not found["more"]
        else:
            is_asked = found["asks"] is not None
        if is_asked or (has_article and (found["asks"] or _is_all(one, parts) or one in questions)):
            return True
    return False


_DUTCH_NAMES: Final = frozenset(name for one in THINGS for name in one.dutch) | {name for one in RIDDLES for name in one.dutch_answers}


def _formed(names: Iterable[str]) -> str:
    """Match any of these names with its endings, by the rules of its own language; nothing when there are none."""
    every = list(names)
    dutch, english = [one for one in every if one in _DUTCH_NAMES], [one for one in every if one not in _DUTCH_NAMES]
    return "|".join(f"(?:{_listed(those)}){forms}" for those, forms in ((dutch, _FORMS_DUTCH), (english, _FORMS)) if those) or r"(?!)"


def _mentions(text: str, names: Iterable[str]) -> bool:
    """Tell whether a text names one of these. An everyday word does so only as "a bee" or "it's the road", not in "bij mooi weer"."""
    every, plain = list(names), straight(text).casefold()
    everyday = _formed(one for one in every if one in AMBIGUOUS)
    named = (
        rf"\b(?:{_formed(one for one in every if one not in AMBIGUOUS)})\b|\b(?:a|an|een) (?:{everyday})\b|"
        rf"\b(?:it'?s|it is|it was|het is|het was|answer is|antwoord is|thinking of|dacht aan) (?:(?:the|de|het|your|"
        rf"je) )?(?:{everyday})(?=\W*(?:$|[.,!?;]))"
    )
    return re.search(named, plain) is not None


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


def _is_next(game: Game, who: str | None, state: LifeState) -> bool:
    """Tell whether nobody said anything since its move in this game, so that short words answer that and nobody else."""
    said = [line for line in for_ears_of(who, state.talk) if line.speaker != "surroundings"]
    return bool(said) and said[-1].speaker == "plant" and said[-1].time == game.last


def _trouble(state: LifeState, who: str | None, *, is_open: bool) -> datetime | None:
    """Return when somebody was last in trouble or felt bad: anybody when others read along, else whoever speaks."""
    return max((time for one, time in state.talked.trouble.items() if is_open or one == key_of(who)), default=None)


def _rests(state: LifeState, now: datetime, *, is_open: bool) -> bool:
    """Tell whether no game goes on or begins, because somebody who reads along was in trouble just before, as with jokes."""
    trouble = _trouble(state, None, is_open=True) if is_open else None
    return trouble is not None and now - trouble <= TROUBLE_LASTS


def as_a_guess(
    heard: Heard, message: str, who: str | None, state: LifeState, now: datetime, *, is_open: bool, name: str | None = None,
) -> Heard:
    """Take "is it a bomb?" for the guess that it is, when a listener heard trouble in it. What can be real stays as it was heard.

    It is a guess only from somebody who plays, right after the plant's move, with nothing in it but a thing from a short list.
    """
    game = going_on(state, who, now, is_open=is_open)
    if game is None or game.name not in {"it thinks", "riddle"} or now - game.last > FRESH or not (heard.needs_help or heard.may_need_help):
        return heard
    plays = _is_player(game, who) and _is_next(game, who, state) and not (is_open and key_of(who) == key_of(None))
    trouble = _trouble(state, who, is_open=is_open)
    is_after_trouble = trouble is not None and trouble > game.last - WAITS
    plain = " ".join(_parts(message, name)[:1])
    if not plays or is_after_trouble or heard.facts or heard.is_secret or not A_GUESS.fullmatch(plain):
        return heard
    return heard.model_copy(update={"needs_help": False, "may_need_help": False, "their_mood": max(0.0, heard.their_mood), "offence": 0.0})


def is_move(message: str, who: str | None, state: LifeState, now: datetime, *, is_open: bool, name: str | None = None) -> bool:
    """Tell whether words in a group that were surely said to nobody are a move in the game that goes on there.

    Only the plainest are, because people also talk with each other while a game goes on.
    """
    game, parts = going_on(state, who, now, is_open=is_open), _parts(message, name)
    if game is None or not parts or now - game.last > FRESH or not _is_in_hand(game, who, state) or _rests(state, now, is_open=is_open):
        return False
    if game.name == "they think":
        return key_of(who) == key_of(game.who) and _is_next(game, who, state) and SHORT_ANSWER.fullmatch(parts[0]) is not None
    if game.name in {"it thinks", "riddle"}:
        ends = _is_player(game, who) and GIVES_UP.fullmatch(parts[0]) is not None and CLEARLY_ENDS.search(parts[0]) is not None
        is_plain = len(parts[0].split()) <= 2 * FEW_WORDS and PLAINLY_OF_IT.fullmatch(parts[0]) is not None
        # "Is it serious?" after somebody else spoke is about what they said
        asks = game.name == "it thinks" and is_plain and _is_next(game, who, state) and not NOT_OF_IT.match(parts[0])
        return ends or is_guessed(message, _names(_find(game.secret)), name) or asks
    return False


def _is_counted(message: str, parts: Sequence[str]) -> bool:
    """Tell whether this is a question that yes or no can answer, or a guess."""
    if any(ASKS_OF_IT.fullmatch(one) and not NOT_OF_IT.match(one) for one in parts if len(one.split()) <= MOST_WORDS):
        return True
    is_short = "?" in message and bool(parts) and len(parts[0].split()) <= FEW_WORDS + 1 and not NO_QUESTION.search(parts[0])
    is_short = is_short and not re.match(rf"(?:{_FILL} )*{_ASKS}\b", parts[0])  # "is Anna coming?" is about somebody else
    return (is_short and not _NOTHING_ELSE.fullmatch(parts[0])) or _any(STATES, parts)


def _is_answer(parts: Sequence[str], message: str) -> bool:
    """Tell whether words answer a question of the plant: they begin with yes, no or the like, or are few. Longer ones are talk."""
    is_few = len(parts[0].split()) <= FEW_WORDS
    if not is_few and ("?" in message or len(parts[0].split()) > MOST_WORDS):
        return False
    if ANSWERS.match(parts[0]) or YOU_WIN.search(parts[0]) or THAT_IS_IT.fullmatch(parts[0]):
        return True
    return is_few and "?" not in message and not TO_IT.match(parts[0]) and not IN_PASSING.fullmatch(parts[0]) and (
        not re.match(r"(?:it is|it'?s)\b", parts[0])  # what is left of these is "it's my birthday"
    )


def _wanted(parts: Sequence[str]) -> GameName | None:
    """Return the game that somebody asks for, "choice" when they name none."""
    if parts and ASKS_RATHER.search(parts[0]):
        return None  # a question to answer
    kinds: tuple[tuple[GameName, re.Pattern[str]], ...] = (
        ("they think", THEY_THINK), ("it thinks", IT_THINKS), ("riddle", RIDDLE), ("rather", RATHER), ("choice", GAME),
    )
    asking = [one for one in parts if len(one.split()) <= MOST_WORDS and (_is_all(one, parts) or ASKS_FOR_ONE.match(one))]
    return next((name for name, pattern in kinds if _any(pattern, asking)), None)


def steps_aside(heard: Heard) -> bool:
    """Tell whether something in these words comes before any game. Sad words about their own life do sooner than a grumble."""
    is_sad = heard.their_mood <= VERY_SAD or (heard.their_mood <= SAD and (heard.is_personal or bool(heard.facts)))
    return bool(
        heard.needs_help or heard.may_need_help or heard.leaves or heard.is_secret or heard.is_private or heard.asks_to_forget
        or heard.offence >= OFFENCE or heard.own_fault >= OFFENCE or is_sad,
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
    if not parts or steps_aside(heard) or _rests(state, now, is_open=is_open):
        return None
    game, over = going_on(state, who, now, is_open=is_open), state.games.over
    language, is_in_hand = _language(heard, message, game), game is not None and _is_in_hand(game, who, state)
    if (told := _score(parts, state, who, is_open=is_open)) and (game or (over and now - over.last <= SCORE_ASKED)):
        return Turn(told=told, game=game, before=game)
    place = _place_of(who, is_open=is_open)
    if (wanted := _wanted(parts)) is None:
        is_short = len(parts[0].split()) <= 2 * FEW_WORDS
        if game and game.name == "choice" and is_in_hand and is_short and not NO_CHOICE.search(parts[0]):
            wanted = next((one for one, pattern in CHOICES if pattern.search(parts[0])), None)
        elif game is None and over and over.place == place and _is_in_hand(over, who, state) and _is_said(AGAIN, message, parts):
            wanted = over.name
    start = Game(name=wanted or "choice", place=place, who=who, last=now, language=language)
    if wanted:
        return _begins(start, game, state, dice(f"game {now.isoformat()}"))
    if game is None or game.name == "choice" or heard.asks_how_it_is:
        return None
    game = game.model_copy(update={"language": language})
    trouble = _trouble(state, who, is_open=is_open)
    is_put_away = trouble is not None and trouble >= game.last
    if not is_in_hand and _is_player(game, who) and any(GO_ON.search(one) for one in parts):
        is_in_hand, is_put_away = True, False
    said = Said(
        message, parts, who, is_in_hand and not is_put_away, is_put_away, dice(f"game {now.isoformat()}"), name,
        is_low=heard.their_mood < 0,
    )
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


def _asks_one(instead: str, *, may_wait: bool = False) -> Guard:
    """Hold it to one question; `may_wait` lets any answer stand, because kind words are better than a question to somebody who is low."""
    return Guard(_never if may_wait else lambda text: text.count("?") != 1, ONE_QUESTION, instead)


# ---------- the plant thinks of something ----------


def _ends(game: Game, what: Thing | Riddle | None, told: str, won: Won | None, instead: dict[str, str]) -> Turn:
    answer, names = _called(what, game.language), _names(what)
    guard = Guard(lambda text: not _names_any(text, names), SAY_WHAT, _line(instead, game.language).format(answer))
    return Turn((told,), guard, None, game, won)


def _names_any(text: str, names: Iterable[str]) -> bool:
    return re.search(rf"\b(?:{_formed(names)})\b", straight(text).casefold()) is not None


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
    if is_guessed(said.message, _names(thing), said.name) and (said.is_in_hand or not said.is_put_away):
        return _ends(game, thing, f"They guessed it: you thought of {answer}. The game is won, by them. Say so gladly in one short "
                                  f"line, and name it.",
                     "they", RIGHT)
    if said.is_in_hand and _is_said(STOP, said.message, said.parts):
        return _ends(game, thing, f"They want to stop the game. That is fine: say so in a few words, and that it was {answer}. Ask "
                                  f"nothing.", None, REVEALS)
    if (said.is_in_hand or _is_player(game, said.who)) and not said.is_put_away and _is_said(GIVES_UP, said.message, said.parts):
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
    is_loose = said.is_in_hand and not said.is_low and (is_short or ABOUT_IT.search(said.parts[0]) is not None)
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
    if _is_said(STOP, said.message, said.parts):
        return Turn((THEY_STOP,), Guard(_never, "", _line(STOPS, game.language)), None, game)
    last = next((line.text for line in reversed(game.lines) if line.speaker == "plant"), "")
    is_right = YOU_WIN.search(said.parts[0]) or _is_said(THAT_IS_IT, said.message, said.parts)
    is_right = is_right or (IT_GUESSES.search(last) and YES.match(said.parts[0]))
    if is_right and not NOT_YET.search(said.parts[0]):
        told = (
            "You found out what they thought of, so you won. Be glad about it in one short line, and kind about what they thought "
            "of. Ask nothing."
        )
        return Turn((told,), Guard(_never, "", _line(IT_WON, language)), None, game, "plant")
    # "Tell me" also asks it to give up, when it is the one who has to guess
    if _is_said(YIELD, said.message, said.parts) or _is_said(GIVES_UP, said.message, said.parts):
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
    if said.is_low:
        stands.append("They do not sound well. If something is wrong, answer that kindly, and let the question wait.")
    fallback = _line(IT_ASKS, language)
    asked = " ".join(line.text for line in game.lines if line.speaker == "plant")
    fresh = [one for one in fallback if one not in asked] or list(fallback)
    instead = fresh[int(said.roll * len(fresh)) % len(fresh)]
    return Turn(tuple(stands), _asks_one(instead, may_wait=said.is_low), after, game)


# ---------- riddles ----------


def _on_riddle(game: Game, said: Said, state: LifeState) -> Turn | None:
    riddle = _find(game.secret)
    if not isinstance(riddle, Riddle):
        return None
    answer, text = quoted(_called(riddle, game.language)), _wording(riddle, game.language)
    if is_guessed(said.message, _names(riddle), said.name) and (said.is_in_hand or not said.is_put_away):
        told = (
            f"You gave them the riddle {quoted(text)} and they are right: {answer}. Say so gladly in one short line, and name the "
            f"answer. Ask nothing."
        )
        return _ends(game, riddle, told, "they", RIGHT)
    if said.is_in_hand and _is_said(AGAIN, said.message, said.parts):
        return _begins(game.model_copy(update={"secret": "", "asked": 0, "lines": ()}), game, state, said.roll)
    if said.is_in_hand and _is_said(STOP, said.message, said.parts):
        return _ends(game, riddle, f"They want to leave the riddle {quoted(text)} That is fine: say so in a few words, and that the "
                                   f"answer was {answer}.",
                     None, REVEALS)
    if (said.is_in_hand or _is_player(game, said.who)) and not said.is_put_away and _is_said(GIVES_UP, said.message, said.parts):
        return _ends(game, riddle, f"They give up on the riddle {quoted(text)} Tell them the answer in one short line: {answer}. Ask "
                                   f"nothing.",
                     "plant", REVEALS)
    is_hint = bool(HINT.search(said.parts[0]))
    is_guess = len(said.parts[0].split()) <= 2 * FEW_WORDS and not TO_IT.match(said.parts[0]) and not said.is_low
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
    if _is_said(STOP, said.message, said.parts):
        return Turn((THEY_STOP,), Guard(_never, "", _line(STOPS, game.language)), None, game)
    if ASKS_RATHER.search(said.parts[0]):
        told = (
            f"It is still would you rather, and now they put one to you: {quoted(said.message, 200)} Pick one side and say why in a few "
            f"words."
        )
        return Turn((told,), None, game, game)
    question = game.secret.removeprefix("rather: ")
    options = about_words(question) | {one for option in DILEMMAS if option.english == question for one in about_words(option.dutch)}
    own_words = re.sub(r" (?:(?:and|what about|how about|en) )?(?:you|u|jij|wbu|hbu)$", "", said.parts[0])
    is_talk = "?" in said.message and own_words == said.parts[0]
    is_short = len(own_words.split()) <= 2 * FEW_WORDS and not (is_talk or said.is_low or IN_PASSING.fullmatch(own_words))
    is_choice = is_short or not options.isdisjoint(about_words(said.message)) or _is_said(AGAIN, said.message, said.parts)
    asks_why = re.match(rf"(?:{_FILL} )*(?:how|what|why|who|when|where|hoe|wat|waarom|wie)\b", said.parts[0])
    if not is_choice or asks_why or TO_YOU.match(said.parts[0]):
        return None  # "why" is about its own last words, and answered as ever
    react = f"You asked: {quoted(question)} They answer now. React in a few words, and tell your own pick if you have not."
    if game.asked >= ROUNDS and not _is_said(AGAIN, said.message, said.parts):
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
