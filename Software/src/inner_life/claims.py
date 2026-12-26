"""Checks what the plant is about to say for things that it made up. Rules, limits and what they were tried on: MATH.md, 9m.

Two kinds: something that was said or done before of which nothing is known, and a life that a plant in a pot cannot have. The rules
look for how such things are put, in English and Dutch. They miss some, and rather that than take away what is true or a joke.

Nothing is kept here. What was forgotten, or is not for whoever hears the words, supports no claim, and nothing here tells that it exists.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
import re
from typing import Final, Literal, NamedTuple

from .knowing import about_words, called, is_alike, is_named, subjects
from .opinions import key_of
from .reasons import quoted, straight
from .talk import ANSWERED, SAID
from .types import Exchange, Memory

LAST_LINES: Final = 2  # of theirs, the present one among them, that "your last question" can mean
MANY_WORDS: Final = 4  # a claim of so many subject words needs two of them to be known, any other one
WHAT_WORDS: Final = 4  # after "the one about"
QUOTE_NEAR: Final = 12  # characters after "you said" within which a quote is what they said
SENTENCES: Final = re.compile(r"(?<=[.!?…])\s+|\n+")

type Kind = Literal["past", "life"]
ONE_IS_WRONG: Final = "You were about to say the words below, but they hold something that is not true."
WHY: Final[dict[Kind, str]] = {
    "past": "It tells of something that was said or done before, and you know of no such thing.",
    "life": "You are a plant in a pot: you cannot do, plan or have that.",
}
WITHOUT: Final = (
    "Give the same answer without that, and put nothing else that is made up in its place. Do not say that you were wrong or left "
    "something out. Give only the words you say."
)
# How the owner finds it on the page. It never repeats the claim, because that is not taken out when something is forgotten
NOTED: Final[dict[Kind, str]] = {
    "past": "it was about to claim something about before that nothing shows",
    "life": "it was about to claim a life that a plant cannot have",
}
SAID_AGAIN, LEFT_OUT, LEFT_IN = "said it again without that", "that sentence was left out", "nothing else was left to say, so it stayed"


class Claim(NamedTuple):
    """Something that it made up, and the sentence that holds it."""

    kind: Kind
    sentence: str


class Line(NamedTuple):
    """Something that was said. `by` is the key of the person, None for the plant; `is_now` is for the talk that goes on."""

    by: str | None
    text: str
    is_now: bool = False


# ---------- a past that nobody shares ----------

_NOT_REAL: Final = re.compile(
    r"\b(?:if|unless|had|have|did|would|could|should|wish|hope|never|nobody|not|whenever|what|whatever|wat|als|nooit|niet|tenzij)\s+$",
    re.IGNORECASE,
)
LIKE: Final = re.compile(r"\b(?:like|as|zoals)\s+$", re.IGNORECASE)  # "like you said, tacos win": what was said is the rest
_SPOKE: Final = (
    r"(?:said|asked|told|mentioned|promised|claimed|called|wrote|admitted|confessed|swore|warned|explained|complained|joked|answered)"
)
_ZEI: Final = r"(?:zei|zeiden|vroeg|vertelde|noemde|beloofde|schreef|beweerde|antwoordde|klaagde)"
_BEFORE_VERB: Final = r"(?:'ve| have| had| has| just| once| already| always| also| even| both| two| guys| all| really| literally)*"
YOU_SAID: Final = re.compile(
    rf"\byou{_BEFORE_VERB} {_SPOKE}\b|\b(?:je|jij|jullie) (?:net |ooit |al |ook |zelf )*{_ZEI}\b|\b{_ZEI} (?:je|jij|jullie)\b|"
    r"\b(?:je|jij) (?:hebt|had) (?:me |mij |ooit |al |net )*(?:gezegd|verteld|gevraagd|beloofd)\b",
    re.IGNORECASE,
)
I_SAID: Final = re.compile(rf"\bi{_BEFORE_VERB} {_SPOKE}\b|\bik (?:net |ooit |al |ook )*{_ZEI}\b|\b{_ZEI} ik\b", re.IGNORECASE)
ANSWERED_THEM: Final = re.compile(r"\b(?:i(?:'ve)? (?:answered|asked)|ik (?:vroeg|antwoordde))\b", re.IGNORECASE)
_KIND_OF_TALE: Final = r"(?:joke|pun|riddle|groaner|story|question|grap|mop|woordspeling|raadsel|verhaal|vraag)"
ABOUT: Final = re.compile(
    rf"\b(?:the one|(?:your|that|the) (?:\w+ )?{_KIND_OF_TALE}) about\b|(?:^|[,;] ?|\b(?:maar|en|vooral) )die (?:ene )?over\b|"
    rf"\b(?:je|jouw|die|de) (?:\w+ )?{_KIND_OF_TALE} over\b",
    re.IGNORECASE,
)
_GOT_ME: Final = r"(?:still |really )?(?:had|got|gets|killed|kills|made|cracked) me"
TALE_FIRST: Final = re.compile(rf"\b(?:your|that|the) (?P<what>\w+) (?:joke|pun|riddle|groaner) {_GOT_ME}\b", re.IGNORECASE)
IS_OF_TALES: Final = re.compile(rf"\b{_KIND_OF_TALE}(?:s|pen|en|je|jes)?\b|\b{_GOT_ME}\b", re.IGNORECASE)
YOUR_WORDS: Final = re.compile(
    r"\b(?:your|je|jouw) (?P<which>last|latest|previous|first|earlier|laatste|vorige|eerste) "
    r"(?:question|message|words?|line|joke|pun|answer|story|vraag|bericht|woorden|zin|grap|antwoord) (?:was|were|said|waren)\b",
    re.IGNORECASE,
)
REMEMBER: Final = re.compile(r"\bremember (?:when|how|(?:that|the) (?:time|day|night))\b|\bweet je nog\b", re.IGNORECASE)
BEFORE: Final = re.compile(
    r"\b(?:last time|the other day|yesterday|last (?:week|month|night|year)|(?:days?|weeks?|months?|years?) ago|back when|"
    r"(?:vorige|laatste) keer|gisteren|vorige (?:week|maand)|laatst|(?:dagen|dag|weken|week|maanden|maand|jaar) geleden)\b",
    re.IGNORECASE,
)
_PAST_VERB: Final = (
    r"(?:\w+ed|were|was|had|did|came|went|got|gave|made|brought|left|said|told|lost|won|thought|forgot|had|zei|was|had|deed|kwam|ging|"
    r"kreeg|gaf|maakte|bracht|vertelde|vroeg|verloor|vergat|hebt|hebben|\w+de|\w+te)"
)
ONLY_WAS: Final = re.compile(
    r"\bago,? i was (?:still )?(?:just|only|merely|nothing but)\b|\bi used to be (?:just|only|merely|nothing but)\b|"
    r"\bgeleden was ik (?:nog )?(?:maar|slechts|alleen|gewoon|niets dan)\b|\bi was (?:just|only|nothing but)\b[^.]*\bago\b",
    re.IGNORECASE,
)
# "You asked which I'd pick" tells what kind of question it was, not what it was about
CHOOSING: Final = frozenset("pick picked choose chose prefer preferred whether asked answered kies koos zoiets yourself jezelf".split())  # noqa: SIM905
# "We played last night" names no game that could be wrong; "we played chess" does
PLAYING: Final = frozenset("play played playing game games speel speelde speelden gespeeld spel spelletje spelletjes".split())  # noqa: SIM905
# How somebody feels. "You said you're worn out" is a fair way to tell of "I'm exhausted", and no rule about words can see that
STATES: Final = frozenset(
    """
    tired exhausted sleepy sleep slept drained wiped worn beat stressed overwhelmed tense nervous anxious worried scared afraid sad down low
    upset hurt lonely bored angry mad furious annoyed frustrated happy glad excited proud relieved busy rough hard tough struggling
    moe uitgeput kapot gestrest gespannen zenuwachtig bezorgd bang verdrietig somber eenzaam boos woedend blij trots opgelucht druk zwaar
    moeilijk
    """.split(),  # noqa: SIM905
)
HOW: Final = re.compile(r"(?!family|butterfly|assembly)\w{4,}ly")  # "too quickly" is no subject either
IN_QUOTES: Final = re.compile(r"(?<!\w)([\"'“])(?P<said>[^\"“”]{1,80}?)[\"'”](?!\w)")
_CLAUSE_ENDS: Final = re.compile(r"[,;:!?.]|\s[-\u2013\u2014]\s|\b(?:but|maar)\b")
# Names that nobody has given: only "told me" makes them somebody whom it would have met, since "Einstein said" is no such claim
_A_STRANGER: Final = re.compile(
    r"\b(?!(?:You|They|She|He|It|We|Who|Nobody|Somebody|Someone|Everyone|Everybody|People|What|That|This|Life|Time|Experience|"
    r"Je|Jij|Hij|Zij|Ze|Iemand|Niemand|Iedereen|Wie|Dat)\b)(?P<name>[A-Z][a-z]{2,}) "
    r"(?:once |just )?(?:told|asked|vertelde|vroeg) (?:me|mij)\b",
)


def _base(word: str) -> str:
    """Return a word without its ending, so that "rating" is "rate" and "lying" is "lie". Only for comparing."""
    return re.sub(r"(?:ing|ed|es|e|s)$", "", re.sub(r"ying$", "ie", word) if len(word) == len("lying") else word)


def _is_known(words: Iterable[str], texts: Sequence[str], *, least: int | None = None) -> bool:
    """Tell whether enough of these words stand in the texts. A claim without a subject says nothing that could be wrong."""
    words = tuple(words)
    others = frozenset(one for text in texts for one in about_words(straight(text).replace("'", "")))
    bases = {_base(one) for one in others}
    found = sum(_base(word) in bases or any(is_alike(word, one) for one in others) for word in words)
    return found >= min(len(words), least or (2 if len(words) >= MANY_WORDS else 1))


def _first_clause(text: str) -> str:
    return _CLAUSE_ENDS.split(text, maxsplit=1)[0]


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", straight(text).replace("'", "").casefold()))


def _is_quoted_from(quote: str, texts: Iterable[str]) -> bool:
    wanted = _plain(quote)
    return not wanted or any(f" {wanted} " in f" {_plain(text)} " for text in texts)


# ---------- a life in a pot ----------

_MIGHT: Final = (
    r"(?:'ve|'m|'d|'ll| have| had| am| was| will| would| might| just| only| once| always| often| already| really| even| still| usually|"
    r" sometimes| also| then| probably| maybe| actually| finally| mostly| going to| gonna| about to| used to| been)*"
)
_SOME: Final = r"(?:(?:a|an|the|some|this|that|my|many|lots of|a lot of|too many) )?(?:\w+ ){0,3}?"
_WALKS: Final = r"walk(?:ed|ing)?(?! (?:right |straight )?(?:into|you|over|all over|on|the line|away)\b| (?:right|straight) in\b)"
_PLACE: Final = (
    r"(?:beach|cinema|movies|gym|park|pub|bar|stores?|shops?|supermarket|mall|library|work|school|office|bakery|restaurant|concert|party|"
    r"wedding|dentist|doctor|hospital)"
)
_MOVES: Final = (
    rf"(?:{_WALKS}|hik(?:e|ed|ing)|jog(?:ged|ging)?|travel(?:l?ed|l?ing)?|fl(?:y|ew|own|ying) (?:to|home|over)|"
    r"dr(?:ive|ove|iven|iving)(?! (?:you|me|people|every\w+|\w+ (?:crazy|mad|nuts|insane)))|"
    r"sw(?:im|am|um|imming)(?! in (?:it|(?:the |this )?\w*(?:light|sun\w*|heat))\b)|"
    r"cycl(?:e|ed|ing)|visit(?:ed|ing)?|"
    r"(?:go|going|went|gone) (?:out (?:for|to|with|tonight|yesterday|last)|shopping|swimming|hiking|running|dancing|home|"
    r"for (?:a |an )?(?:\w+ )?(?:walk|run|swim|drive|hike|ride|coffee|drink)|on (?:a |an )?(?:\w+ )?(?:trip|holiday|vacation|date|hike)|"
    rf"to (?:the |a |my )?{_PLACE}))"
)
# Only as something that happened: "I'd take the train" can be a taste. It did come from a shop, and may have stood in one
_BEEN: Final = (
    rf"(?:(?:(?:got|get|getting|came|come|coming) )?(?:back|home) (?:\w+ )?from (?:the |a |my )?{_PLACE}|"
    rf"work(?:ed|ing)? (?:in|at|for) (?:the|a|an|my) {_PLACE}|worked as an?|"
    r"(?:used to|been|was) work(?:ing)? as an?|"
    rf"(?:at|to) an? (?!shop|store){_PLACE}|"
    r"(?:at|to) the (?:gym|beach|cinema|movies|dentist|doctor)|"
    r"(?:bought|sold|ordered) (?:myself )?(?:a|an|my|new|some)(?! (?:bit of |little |more )?time)|"
    r"(?:took|taken|caught|missed) (?:the|a|my) (?:\w+ )?(?:train|bus|tram|taxi|cab|metro|subway|plane|flight|ferry))"
)
_PLEK: Final = (
    r"(?:\w*feest(?:je)?|verjaardag|bruiloft|sportschool|bakkerij|supermarkt|kantoor|strand|café|kroeg|bioscoop|tandarts|dokter|restaurant|"
    r"concert|bibliotheek)"
)
_GEWEEST: Final = (
    r"(?:\bik (?:was|ben|kom|kwam|ging) (?:\w+ ){0,4}?|\b(?:was|kwam|ging) ik (?:\w+ ){0,4}?)"
    rf"(?:(?:op|in|bij|van|uit|naar) (?:de|het|een|mijn) (?:\w+ )?{_PLEK}|op vakantie|van (?:de winkel|mijn werk|het werk))\b|"
    rf"\bik (?:werk|werkte) (?:\w+ ){{0,3}}?(?:in|bij|op) (?:de|het|een) {_PLEK}\b|\bik werkte (?:\w+ )?als\b|"
    r"\bik (?:heb|had) (?:(?!niets\b)\w+ ){1,5}?(?:gekocht|besteld|verkocht)\b|"
    r"\b(?:ik (?:nam|pakte|miste)|(?:nam|pakte|miste) ik) (?:\w+ ){0,2}?(?:de|een) (?:trein|bus|tram|taxi|metro|vlucht|boot)\b"
)
_LOOKS_AT: Final = (
    rf"(?:(?:watch(?:ed|ing)?|seen|saw) {_SOME}(?:films?|movies?|series|tv|television|netflix|episodes?|youtube|football)|"
    rf"read(?:ing)? {_SOME}(?:books?|novels?|newspapers?|magazines?|comics?)|"
    rf"play(?:ed|ing)? {_SOME}(?:(?:video|computer|board|card) ?games?|minecraft|terraria|chess|football|guitar|piano|cards|tetris|ranked))"
)
_MEAL: Final = r"(?:breakfast|lunch|dinner|brunch|pizza|coffee|tea|beer|wine|sandwich|burger|tacos?|sushi|snacks?)"
_EATS: Final = (
    r"(?:(?:eat|ate|eaten|eating|tasted)(?! (?:\w+ ){0,2}(?:up|hat|words|leaves|pot|you|people)\b)|cook(?:ed|ing)?(?! up)|bak(?:e|ed|ing)|"
    rf"(?:drink|drank|drunk|drinking|sipp?(?:ed|ing)?) {_SOME}(?:coffee|tea|beer|wine|milk|juice|cola|whisky|cocktails?|espresso)|"
    rf"(?:had|having|grab|grabbed|ordered) {_SOME}{_MEAL})"
)
_WITH_MY: Final = r"my (?:own |old |new |left |right |bare )*"
HAS: Final = re.compile(
    rf"(?<!in )(?<!to )(?<!on )(?<!off )\b{_WITH_MY}(?:hands?|fingers?|mouth|eyes?|ears?|nose|feet|legs?|arms?|teeth|tongue|stomach|belly|"
    r"hair|knees?)\b|\bmijn (?:eigen )?(?:handen|vingers?|mond|ogen|oren|neus|voeten|benen|armen|tanden|tong|maag|buik|haar|knieën|huis|"
    r"keuken|badkamer|auto|telefoon|fiets|koelkast|schoenen|kat|hond|baan|baas|kantoor|collega'?s?|moeder(?!plant)|vader|ouders|broer|zus|"
    r"vrouw|man|vriendin|kinderen|koffer)\b|"
    rf"\b{_WITH_MY}(?:house|apartment|kitchen|bathroom|car|phone|bike|couch|sofa|fridge|shoes|wallet|laptop|computer|tv|coffee machine|cat|"
    r"dog|job(?! is (?:just |mostly )?(?:to|growing|being|sitting|standing|leaning|looking|listening)\b)|boss|office|colleagues?|mum|mom|"
    r"dad|mother(?! plant)|father|brother|sister|wife|husband|girlfriend|boyfriend|kids?|suitcase)\b|"
    r"\bwhen i was (?:a (?:kid|child|boy|girl|student|teenager)|at (?:school|work)|in (?:school|college|university))\b",
    re.IGNORECASE,
)
# Fixed phrases, which are about no body: "fingers crossed", "I'll keep my eyes open", "hands full". The earth on its hands is `DIRTY_HANDS`
FIGURES: Final = re.compile(
    r"\b(?:cross\w*|keep\w*|kept|hold\w*|held|bit|bite|biting|believe|trust|pull\w*|lend\w*|shut|put\w*|warm) (?:\w+ )?my "
    r"(?:fingers?|eyes?|ears?|mouth|tongue|legs?|nose)\b|\bmy fingers (?:are |stay )?(?:\w+ )?crossed\b|"
    r"\bmy (?:mouth|lips)(?:'s| is| are| stays?)? (?:shut|closed|sealed)\b|\bmy hands (?:are )?(?:\w+ )?(?:full(?! of)|tied)\b|"
    r"\b(?:in|voor|naar) mijn (?:eigen )?ogen\b|\bmijn vingers? (?:\w+ )?gekruist\b|\bmijn handen (?:\w+ )?vol aan\b|"
    r"\b(?:hou|houd|kruis|geloof|geloofde|spits|vertrouw) (?:\w+ )?mijn (?:vingers?|ogen|oren|mond|tong)\b",
    re.IGNORECASE,
)
# "I'm baking in here" is about the heat. When they speak of that, "I'm baking." is enough
_BAKES: Final = r"\b(?:bak(?:e|ed|ing)|cook(?:ed|ing)?|bak(?:te?)?|kookt?e?)"
BY_HEAT: Final = re.compile(
    rf"{_BAKES} (?:\w+ )?(?:alive|levend|(?:(?:in|out|over|up) )?here|hier|(?:in|behind|under|on|by|at|against|achter|op|onder|voor|aan) "
    r"(?:(?:the|this|that|my|de|het|dit|deze|mijn) )?(?:\w+ )?(?:heat\w*|sun\w*|glass|window\w*|sill|light|pot|hitte|zon\w*|glas|raam|"
    r"vensterbank|licht))\b",
    re.IGNORECASE,
)
IS_HOT: Final = re.compile(
    r"\b(?:hot|heat\w*|warm\w*|boiling|summer|degrees|sun\w*|heet|hitte\w*|graden|zomer\w*|zon\w*)\b|\d\s*(?:°|c\b)", re.IGNORECASE,
)
JUST_BAKES: Final = re.compile(rf"{_BAKES}(?=\W*$|[,;.!?])", re.IGNORECASE)
DOES: Final = re.compile(
    rf"\bi{_MIGHT} (?:{_MOVES}|{_LOOKS_AT}|{_BEEN})\b|{_GEWEEST}|"
    r"\bik (?:ga|ging|zou|wil|kan) (?:\w+ ){0,4}?(?:wandelen|lopen|fietsen|zwemmen|koken|winkelen|reizen|hardlopen|op vakantie|op reis)\b|"
    r"\b(?:ga|ging|zou) ik (?:\w+ ){0,4}?(?:wandelen|fietsen|zwemmen|koken|winkelen|reizen|hardlopen|op vakantie|op reis)\b|"
    r"\b(?:ik (?:wandel|wandelde|fiets|fietste|zwem|zwom|reis|reisde)|(?:wandelde|fietste|zwom|reisde) ik)\b|"
    r"\b(?:ik (?:kijk|keek|las|lees|speel|speelde)|(?:keek|las|speelde) ik) "
    r"(?:\w+ ){0,3}?(?:films?|series?|tv|boek(?:en)?|spel(?:len)?|schaak)\b|"
    r"\bik (?:heb|had|ben) (?:\w+ ){0,5}?(?:gewandeld|gefietst|gezwommen|gereisd|gekookt|gelezen in een boek)\b",
    re.IGNORECASE,
)
EATS: Final = re.compile(
    rf"\bi{_MIGHT} {_EATS}\b|\b(?:when|whenever|after|before) i (?:eat|cook|bake)\b|\bmy (?:{_MEAL}|playlist)\b|"
    r"\b(?:ik (?:eet|at|kook|kookte|bak|bakte)|(?:at|kookte|bakte) ik)\b|\bik (?:heb|had) (?:\w+ ){0,4}?(?:gegeten|geproefd)\b|"
    r"\b(?:ik (?:drink|dronk)|dronk ik) (?:\w+ ){0,2}?(?:koffie|thee|bier|wijn|melk)\b|\bmijn (?:ontbijt|lunch|avondeten|koffie)\b",
    re.IGNORECASE,
)
ITS_OWN_FOOD: Final = re.compile(
    r"\b(?:\w*light|sun\w*|water|rain\w*|soil|minerals|roots?|licht|\w*zon\w*|regen|aarde|wortels?)\b", re.IGNORECASE,
)
DIRTY_HANDS: Final = re.compile(
    r"\b(?:my|your|mijn|je|jouw) (?:hands|handen) (?:\w+ )?(?:full of|vol(?: met)?|covered in) (?:\w+ )?"
    r"(?:soil|dirt|earth|mud|leaves|aarde|modder)\b",
    re.IGNORECASE,
)
GARDENS: Final = re.compile(r"\b(?:hands?|soil|dirt|garden\w*|repot\w*|dig\w*|handen|aarde|tuin\w*|verpot\w*)\b", re.IGNORECASE)
# What it only pictures is no claim
PICTURED: Final = re.compile(
    r"\bif (?:i|only)\b|\bi wish\b|\bimagin\w*|\bpretend\w*|\bdream\w*|\bin another life\b|\bas if\b|\b(?:have|had|grow|no|without) legs\b|"
    r"\b(?:i'd|i would|would) (?:\w+ )?(?:love|like|want|hate|prefer|have) to\b|\bi'd rather\b|\bi want to\b|"
    r"\bals ik\b|\bik zou (?:\w+ )?(?:graag|willen|liever)\b|\bik wou dat\b|\bstel je voor\b|\b(?:ge)?droom\w*|\balsof\b",
    re.IGNORECASE,
)
PICTURES_TOO: Final = re.compile(
    r"\bif (?:you|u) (?:could|had|were|was)\b|\bimagine\b|\bpretend\b|\bals (?:je|jij) (?:\w+ )?(?:kon|had|was)\b|\bstel je voor\b",
    re.IGNORECASE,
)
_NO: Final = re.compile(r"\b(?:never|not|no|without|cannot|nor|hardly|\w+n't|nooit|niet|geen|zonder)\b[^,;]*$", re.IGNORECASE)
_ASKS: Final = re.compile(r"\b(?:do|does|did|would|could|should|can|will|am|have|zou|kan|moet)\s+$", re.IGNORECASE)
# They ask what to do themselves. "I'd go for a walk" and "a film, then bed" are advice then, and no plans
ASKS_ADVICE: Final = re.compile(
    r"\bshould (?:i|we|you|one)\b|\b(?:i|we) (?:should|could|can|must)\b|\b(?:can|could) (?:i|we)\b|\bif you were me\b|"
    r"\bin (?:my|our) (?:place|shoes)\b|\b(?:recommend|suggest|advi[cs]e|tips?|ideas?)\b|"
    r"\b(?:ik|we|wij) (?:\w+ )?(?:moet|moeten|kan|kunnen|zal|zullen)\b|\b(?:moet|moeten|kan|kunnen|zal|zullen) (?:ik|we|wij)\b|"
    r"\baan(?:raden|bevelen)\b|\braad\b|\badvies\b|\bals (?:je|jij) mij was\b|\bin mijn plaats\b",
    re.IGNORECASE,
)
I_WOULD: Final = re.compile(r"\b(?:i'd|i would|ik zou|zou ik)\b", re.IGNORECASE)
# They ask what it does, so that its answer can leave "I" out
ASKS_DOINGS: Final = re.compile(
    r"\b(?:what|where|how)\b.{0,25}\b(?:you|u|ya)\b.{0,25}\b(?:do|doing|go|going|been|up to|spend)\b|\bday off\b|"
    r"\byour (?:day|weekend|plans?|holidays?|evening)\b|\bwat (?:zou|ga|doe|deed|heb)\b.{0,15}\b(?:je|jij)\b|\bvrije dag\b|"
    r"\bje (?:weekend|dag|plannen|vakantie|avond)\b",
    re.IGNORECASE,
)
WITHOUT_I: Final = re.compile(
    r"(?:^|[,;] |\b(?:then|and|or|probably|maybe|just|mostly|dan|en|of|misschien|gewoon|waarschijnlijk) )"
    rf"(?:{_MOVES}|{_LOOKS_AT}|cook(?:ing)?|bak(?:e|ing)|eat(?:ing)?|a (?:\w+ )?(?:walk|hike|swim|film|movie|book|coffee)|"
    r"(?:een (?:\w+ )?(?:film|boek|koffie|wandeling) ?\w*|wandelen|fietsen|zwemmen|koken|winkelen|reizen|uit eten))\b",
    re.IGNORECASE,
)
_TO_THEM: Final = re.compile(r"\b(?:you|your|je|jij|jouw|jullie)\b", re.IGNORECASE)


def tells_a_life(sentence: str, message: str = "") -> bool:
    """Tell whether a sentence has it do, plan or own what a plant in a pot cannot. `message` is what it answers."""
    said = IN_QUOTES.sub(" ", straight(sentence))  # somebody else's words
    message = straight(message)
    if PICTURED.search(said) or PICTURES_TOO.search(message):
        return False
    if DIRTY_HANDS.search(said) and not GARDENS.search(message):
        return True
    said = BY_HEAT.sub(" ", FIGURES.sub(" ", said))
    said = JUST_BAKES.sub(" ", said) if IS_HOT.search(message) else said
    if is_advice := ASKS_ADVICE.search(message) is not None:
        said = I_WOULD.sub("you would", said)
    rules = [HAS, DOES, *([] if ITS_OWN_FOOD.search(said) else [EATS])]
    if not is_advice and ASKS_DOINGS.search(message) and not _TO_THEM.search(said) and not ITS_OWN_FOOD.search(said):
        rules.append(WITHOUT_I)
    return any(
        not _NO.search(said[: found.end()]) and not _ASKS.search(said[: found.start()]) for rule in rules for found in rule.finditer(said)
    )


# ---------- both ----------


class Claims:
    """Finds what is made up in a draft, going by what was said to and by it.

    Args:
        message: What it answers
        who: Who said that and hears the answer
        lines: What was said, of which whoever hears the answer may know, oldest first
        names: Everybody whom it knows
        older: Finds such lines from before by their words; asked only when a claim needs it
        given: What else it was told
    """

    def __init__(
        self, message: str, who: str | None, lines: Iterable[Line] = (), *, names: Iterable[str] = (),
        older: Callable[[frozenset[str]], Iterable[Line]] = lambda _: (), given: Iterable[str] = (),
    ) -> None:
        self._message, self._who, self._older = message, key_of(who), older
        self._lines = [*lines, *([Line(self._who, message, is_now=True)] if message else [])]
        self._given = tuple(given)
        self._names = {form: key_of(name) for name in names for form in called(name)}
        self._words_of_names = frozenset(word for name in self._names for word in re.findall(r"[^\W_]+", name))

    def with_given(self, given: Iterable[str]) -> "Claims":
        """Return the same with more that it was told."""
        other = Claims.__new__(Claims)
        other.__dict__ |= self.__dict__ | {"_given": (*self._given, *given)}
        return other

    def found(self, draft: str) -> tuple[Claim, ...]:
        """Return what is made up in a draft, at most one claim for each sentence."""
        claims = []
        for sentence in SENTENCES.split(draft.strip()):
            if tells_a_life(sentence, self._message):
                claims.append(Claim("life", sentence))
            elif self._is_unknown(sentence, draft):
                claims.append(Claim("past", sentence))
        return tuple(claims)

    def left_out(self, text: str) -> tuple[str, bool]:
        """Return a text without the sentences that hold a claim, and whether something is left. The text stays when nothing would be."""
        wrong = {one.sentence for one in self.found(text)}
        rest = " ".join(one for one in SENTENCES.split(text.strip()) if one not in wrong)
        return (rest, True) if re.search(r"\w", rest) else (text, False)

    # ---------- the past ----------

    def _is_unknown(self, sentence: str, draft: str) -> bool:
        """Tell whether a sentence tells of something from before of which nothing is known."""
        said = straight(sentence)
        return any((
            self._misquotes(said),
            any(not _is_known(words, self._texts(words, by=self._who)) for words in self._objects(YOU_SAID, said)),
            # "I answered Sam about horror films" holds what was asked as well
            any(not _is_known(words, self._everything(words) if ANSWERED_THEM.search(said) else self._texts(words, by=None))
                for words in self._objects(I_SAID, said)),
            self._is_unknown_tale(said, draft),
            self._is_unknown_of_others(said),
            self._is_unknown_day(said),
        ))

    def _subjects(self, text: str) -> frozenset[str]:
        return frozenset(one for one in subjects(text, self._words_of_names) - CHOOSING - PLAYING if not HOW.fullmatch(one))

    def _objects(self, rule: re.Pattern[str], said: str) -> Iterator[frozenset[str]]:
        """Return the subjects of what somebody is told to have said, for each time that a sentence does so."""
        for found in rule.finditer(said):
            before, after = said[: found.start()], said[found.end() :]
            what = after if LIKE.search(before) else _first_clause(after)
            words = self._subjects(what)
            is_state = rule is YOU_SAID and self._is_state(words, self._who)
            if words and not is_state and not _NOT_REAL.search(before):
                yield words

    def _is_state(self, words: frozenset[str], key: str | None) -> bool:
        """Tell whether a claim is only that they told how they feel, and they did say something. Theirs can have been other words."""
        return words <= STATES and any(self._subjects(one.text) for one in self._lines if one.by == key)

    def _texts(self, words: frozenset[str], *, by: str | None) -> list[str]:
        """Return what was said by somebody, with what the plant was told, and with what is older if these do not hold the words.

        For a person that includes the plant's own words of this talk: "you asked which I would pick" can follow them.
        """
        lines = [one for one in self._lines if one.by == by or (one.by is None and one.is_now)]
        texts = [one.text for one in lines] + list(self._given)
        return texts if _is_known(words, texts) else [*texts, *(one.text for one in self._older(words) if one.by == by)]

    def _everything(self, words: frozenset[str]) -> list[str]:
        return [*(one.text for one in self._lines), *self._given, *(one.text for one in self._older(words))]

    def _misquotes(self, said: str) -> bool:
        """Tell whether it gives words in quotes as theirs or its own that nobody said."""
        for rule, by in ((YOUR_WORDS, self._who), (YOU_SAID, self._who), (I_SAID, None)):
            for found in rule.finditer(said):
                quote = IN_QUOTES.search(said, found.end())
                is_near = quote is not None and quote.start() - found.end() <= QUOTE_NEAR
                if quote is None or not is_near or _NOT_REAL.search(said[: found.start()]):
                    continue
                own = [one.text for one in self._lines if one.by == by]
                if rule is YOUR_WORDS and found["which"].casefold() in {"last", "latest", "previous", "laatste", "vorige"}:
                    own = own[-LAST_LINES:]
                elif not _is_quoted_from(quote["said"], own):
                    own += [one.text for one in self._older(about_words(quote["said"])) if one.by == by]
                if not _is_quoted_from(quote["said"], own):
                    return True
        return False

    def _is_unknown_tale(self, said: str, draft: str) -> bool:
        """Tell whether it brings up a joke, story or question that nobody told. That it spoke of the subject itself does not count."""
        found = TALE_FIRST.search(said)
        words = self._subjects(found["what"]) if found else frozenset()
        if not words and (found := ABOUT.search(said)) and IS_OF_TALES.search(f"{self._message} {draft}"):
            words = self._subjects(" ".join(_first_clause(said[found.end() :]).split()[:WHAT_WORDS]))
        if not words:
            return False
        texts = [one.text for one in self._lines if one.by is not None or one.is_now]
        texts += [one.text for one in self._older(words) if one.by is not None]
        return not _is_known(words, texts)

    def _is_unknown_of_others(self, said: str) -> bool:
        """Tell whether it has somebody else say what they never said, as far as whoever hears it may know."""
        names = "|".join(re.escape(name) for name in sorted(self._names, key=len, reverse=True))
        rule = re.compile(rf"\b(?P<name>{names})(?:{_BEFORE_VERB}) (?:{_SPOKE}|{_ZEI})\b", re.IGNORECASE) if names else None
        for found in (*(rule.finditer(said) if rule else ()), *_A_STRANGER.finditer(said)):
            name = found["name"].casefold()
            key = self._names.get(name)
            words = self._subjects(_first_clause(said[found.end() :]))
            if _NOT_REAL.search(said[: found.start()]) or (key and (not words or self._is_state(words, key))):
                continue
            lines = [*self._lines, *self._older(words or frozenset({name}))]
            texts = [one.text for one in lines if (key and one.by == key) or is_named(one.text, {name})]
            texts += [one for one in self._given if is_named(one, {name}) or key == self._who]
            if not (_is_known(words, texts) if words else texts):
                return True
        return False

    def _is_unknown_day(self, said: str) -> bool:
        """Tell whether it tells of something that they went through together, or of how it was itself, that nothing shows."""
        if found := ONLY_WAS.search(said):
            words = {word for word in _plain(said[found.end() :].split(",", maxsplit=1)[0]).split() if len(word) > 3}
            return not any(words and all(any(is_alike(word, one) for one in _plain(line.text).split()) for word in words)
                           for line in self._lines if line.by is None)
        names = "|".join(["you", "we", "je", "jij", "jullie", *map(re.escape, self._names)])
        remembers = REMEMBER.search(said)
        if remembers:
            is_told = not _NOT_REAL.search(said[: remembers.start()]) and not _NO.search(said[: remembers.start()])
            is_told = is_told and re.search(rf"\b(?:{names}|i|ik|wij)\b", said[remembers.end() :], re.IGNORECASE) is not None
        else:
            did = rf"\b(?:{names})(?:{_BEFORE_VERB}| hebben)? {_PAST_VERB}\b|\b{_PAST_VERB} (?:je|jij|we|wij|jullie)\b"
            is_told = bool(BEFORE.search(said) and not said.rstrip().endswith("?") and re.search(did, said, re.IGNORECASE))
        words = self._subjects(BEFORE.sub(" ", REMEMBER.sub(" ", said))) if is_told else frozenset()
        return bool(words) and not _is_known(words, self._everything(words), least=1)


# ---------- in words ----------


def in_words(found: Sequence[Claim]) -> str:
    """Tell the model what in its draft is made up, and to say it without that. The draft itself follows."""
    return f"{' '.join(f'{quoted(one.sentence)}: {WHY[one.kind]}' for one in found)} {WITHOUT}"


def for_the_owner(found: Sequence[Claim], came_of_it: str) -> str:
    """Tell that a claim was taken back, without repeating it."""
    return f"{' and '.join(dict.fromkeys(NOTED[one.kind] for one in found))}; {came_of_it}"


def is_noted(reason: str) -> bool:
    """Tell whether the reason of a reply tells that a claim was taken back."""
    return any(one in reason for one in NOTED.values())


# ---------- what was said ----------


def of_talk(lines: Iterable[Exchange], *, is_now: bool = True) -> list[Line]:
    """Return the lines of a talk, which goes on unless `is_now` is False."""
    spoken = (one for one in lines if one.speaker != "surroundings")
    return [Line(None if one.speaker == "plant" else key_of(one.who), one.text, is_now) for one in spoken]


def of_memories(memories: Iterable[Memory]) -> tuple[list[Line], list[str]]:
    """Return what was said in memories, and what else they tell."""
    lines, rest = [], []
    for memory in memories:
        for fact in memory.facts:
            who, is_said, words = fact.partition(SAID)
            if fact.startswith(ANSWERED):
                lines.append(Line(None, fact.removeprefix(ANSWERED)))
            elif is_said:
                lines.append(Line(key_of(who), words))
            else:
                rest.append(fact)
        rest += [memory.story] if memory.story else []
    return lines, rest
