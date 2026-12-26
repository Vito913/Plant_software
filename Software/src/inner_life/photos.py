"""How the plant looked on the photos of itself that people held up: a short diary in words. Limits: MATH.md, 9p.

Whether a photo shows the plant itself is told by code, from what whoever shows it says and what could be seen. When that is not clear
it does not count, because a wrong picture of itself would last for months. The photo is never kept, and nothing here asks for one.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
import itertools
import re
from typing import Final

from .counting import without_digits
from .games import FORGETS_ALL
from .knowing import JUST_SAID
from .opinions import key_of
from .reasons import ago, quoted, straight
from .types import Heard, LifeState, Look, Moment

LOOKS_KEPT: Final = 12
LAST_ONES: Final = 3  # always kept
WORDS_KEPT: Final = 400  # characters of one look
SAME_OCCASION: Final = timedelta(hours=1)  # another photo so soon after takes the place of the one before it
LONG_AGO: Final = timedelta(days=30)
LONG_AGO_LEAST: Final = timedelta(days=14)
VERY_SAD: Final = -0.5

PLANT: Final = re.compile(
    r"\b(?:(?:house|pot)?plants?|succulents?|senecio|leaf|leaves|shoots?|stems?|foliage|cactus|growth|sprouts?|rosettes?)\b", re.IGNORECASE,
)
_KIND: Final = (
    r"(?:fern|cactus|cacti|rose|orchid|monstera|tulip|sunflower|basil|ivy|palm|bonsai|tree|bush|flowers?|daisy|lily|ficus|aloe|herbs?|"
    r"tomato|strawberry|grass|moss|pothos|philodendron|begonia|geranium|lavender|mint|varen|roos|orchidee|tulp|zonnebloem|basilicum|"
    r"klimop|palmboom|boom|struik|bloem(?:en|etje)?|tomaat|gras|mos|lavendel|munt|plant(?:en|je|jes)?|plants)"
)
OTHER_KIND: Final = re.compile(rf"\b(?!plant){_KIND}\b", re.IGNORECASE)
SELF: Final = re.compile(
    r"\b(?:(?:this|that|here|it)(?:'s| is)(?: \w+)? you(?!r|'|\w)|look at (?:you|yourself)\b(?!r)|(?:how|what) you look(?: like)?|"
    r"you(?:'re| are| look| have| 've|'ve| got)?(?: \w+)? (?:grown|growing|growth|look(?:ing|ed)?|taller|bigger)|"
    r"(?:photo|picture|pic|selfie|portrait|shot) of (?:you|yourself)\b|"
    r"your (?:own )?(?:\w+ )?(?:lea(?:f|ves)|shoots?|stems?|pot|soil|sprouts?|growth|roots?|tips?|portrait|selfie)|"
    r"(?:dit|dat|hier)(?: \w+)? (?:ben|sta) (?:jij|je)|(?:ben|sta) (?:jij|je) dit|kijk(?: eens)?(?: naar)? (?:jou|jezelf|jij)|"
    r"(?:hoe|wat) (?:je|jij) eruit ?ziet|(?:je|jij) (?:bent|ziet|groeit|lijkt|hebt)\b.{0,30}(?:gegroeid|eruit|groter|blad|blaadje)|"
    r"(?:foto|plaatje|kiekje) van (?:jou|je|jezelf)\b(?! \w)|"
    r"(?:je|jouw) (?:\w+ )?(?:blad(?:eren|jes?)?|blaadjes?|scheut(?:en|je|jes)?|stengels?|pot|aarde|wortels?|groei))\b",
    re.IGNORECASE,
)
ANOTHER: Final = re.compile(
    rf"\b(?:(?:my|our|her|his|their|mijn|onze|ons|haar|zijn|hun)(?: \w+){{0,2}} {_KIND}|"
    rf"(?:friend|neighbou?r|mum|mom|dad|mother|father|sister|brother|gran|grandma|boss|colleague|roommate)s?'?s? (?:\w+ )?{_KIND}|"
    r"(?:plant|varen|cactus|foto) van (?:een|mijn|de|m'n) (?:vriend|vriendin|buur|moeder|vader|zus|broer|oma|collega)\w*|"
    r"your (?:\w+ )?(?:cousin|brother|sister|twin|friend|family|neighbou?r|relative|rival)s?|"
    r"(?:je|jouw) (?:\w+ )?(?:neef|nicht|broer|zus|tweeling|vriend|vriendin|familie|buur)\w*|"
    r"(?:an)?other (?:plant|one)|(?:een )?andere plant|not you\b|(?:ben|is) (?:jij|je|dit) niet|"
    r"(?:in|at|from|near) (?:the|a|my|our|some) (?:\w+ )?(?:park|garden|forest|woods|shop|store|street|"
    r"nursery|market|office|zoo|museum|yard|greenhouse|window display)|at work|outside|"
    r"in (?:het|de|een) (?:park|tuin|bos|winkel|straat|kas|kwekerij)|bij de kwekerij|op (?:mijn )?werk|"
    r"i (?:found|saw|bought)|(?:ik )?(?:zag|vond|kocht)|(?:what|which) (?:kind of )?(?:plant|flower|tree)|"
    r"(?:wat|welke) (?:voor )?(?:plant|bloem|boom))",
    re.IGNORECASE,
)
ASKS_WHETHER: Final = re.compile(
    r"\b(?:is|was) (?:this|that|it) (?:really |also )?(?:you|your)\b|\b(?:ben|was) (?:jij|je) (?:dit|dat)\b|"
    r"\bis (?:dit|dat) (?:jouw?|je)\b",
    re.IGNORECASE,
)
ONE_POTTED: Final = re.compile(
    r"\b(?:potted (?:\w+ ){0,3}(?:plant|succulent|senecio)|"
    r"(?:plant|succulent|senecio)\b[^.]{0,60}\b(?:in|inside) (?:a|an|its|the) (?:[\w-]+ ){0,4}pot|"
    r"(?:a|one) (?:[\w-]+ ){0,4}(?:house ?plant))\b",
    re.IGNORECASE,
)
SEVERAL: Final = re.compile(
    r"\b(?:plants|succulents|pots|houseplants|(?:two|three|four|five|several|many|some|various|row of|group of) (?:\w+ )?(?:plants?|pots?)|"
    r"garden|forest|park|field|shop|nursery|drawing|drawn|painting|painted|cartoon|illustration|screenshot|screen|toy|plastic|artificial|statue)\b",
    re.IGNORECASE,
)
UNCLEAR: Final = re.compile(
    r"\b(?:unclear|not (?:alone |standing )?in (?:a|its) pot|cannot be (?:seen|told)|too (?:dark|blurry)|blurred)\b", re.IGNORECASE,
)
# What is kept of a photo is only made of these words, so an object of the home, a person or a written text is never in it.
# A word that is missing here costs a detail of how it looked; one too many could keep something of somebody's life
_BODY: Final = (
    "plant plants plant's houseplant succulent succulents senecio kleinia leaf leaves leaflets shoot shoots stem stems trunk branch "
    "branches foliage growth growths sprout sprouts rosette rosettes bud buds root roots tip tips edge edges base top crown pot pots "
    "soil earth moss "
)
_LOOKS: Final = (
    # Small words
    "a an the its it is are was has have had looks look seems appears shows stands stand sits grows growing grow hangs and or but with "
    "without no not of in on at from to near there which that than all some any few several many most other each both only also still "
    "very quite rather slightly mostly partly fairly a bit little lot more less nearly almost completely otherwise overall alone by "
    "itself visible seen "
    # Numbers and places on it
    "one two three four five six seven eight nine ten eleven twelve dozen single main first second lower upper inner outer left right "
    "side sides middle centre center bottom "
    # Shape and size
    "small tiny large big tall taller short shorter long longer thin thick slender narrow wide broad round pointed bushy full sparse "
    "dense compact leggy upright straight bent leaning leans tilted curved curled curling drooping droopy droops hanging trailing "
    "spreading standing horizontal vertical new young old older mature fresh potted "
    # Colour
    "green greenish light dark pale bright deep dull blue bluish grey gray greyish grayish silver silvery white whitish yellow "
    "yellowish yellowing red reddish purple purplish pink orange brown brownish browning black cream golden variegated striped stripes "
    "spotted coloured colored "
    # Health and care
    "healthy lush vigorous firm plump fleshy dry dried drying withered wilted wilting limp soft wrinkled shrivelled shriveled crisp "
    "crispy dead dying rotten rotting mushy broken damaged torn missing dropped fallen bare dusty burnt burned scorched spot spots "
    "patch patches mark marks hole holes flower flowers flowering bloom blooms blooming wet moist damp cracked loose clay terracotta "
    "ceramic plastic "
)
OF_ITS_BODY: Final = frozenset(re.findall(r"\S+", _BODY))
ITS_LOOKS: Final = frozenset(re.findall(r"\S+", _LOOKS))
# A piece that begins with one of these goes on about the plant, also when what stood before it was left out
GOES_ON: Final = frozenset({"has", "is", "looks", "shows", "seems", "appears", "stands"})
PLACES: Final = frozenset({"in", "on", "at", "from", "to", "near"})  # of its own body, or it tells of what is around it
_BEGINS: Final = re.compile(r"^(?:(?:the|this) (?:photo|picture|image) shows|there is|here is) ", re.IGNORECASE)
_CUT: Final = re.compile(r"[,;]\s+(?:and |but )?|\s+(?=(?:and|but|with|without|in|on|at|from|to|by|next|near|beside)\b)")

FORGETS: Final = re.compile(  # not "the photo of my brother", which can be any
    r"\b(?:(?:photos?|pictures?|pics?|foto'?s?|plaatjes?)\b"
    rf"(?! (?:of|with|from|van|met) (?!you\b|yourself\b|jou\b|je\b(?! \w)))|{FORGETS_ALL})",
    re.IGNORECASE,
)

SHOWS_YOU: Final = "This photo shows you yourself."
FIRST: Final = "It is the first one of you, so you cannot compare it with anything."
COMPARE: Final = (
    "Say in your own words what changed since then, but only what these descriptions really show. When they show no clear "
    "difference, say so or leave it, and make nothing up. Tell a sign of bad health calmly, without alarm or blame. "
    "Do not ask for more photos."
)


def _is_of_plant(text: str) -> bool:
    return bool(PLANT.search(text) or OTHER_KIND.search(text))


def shows_itself(message: str, seen: str | None, name: str | None = None) -> bool:
    """Tell whether a photo shows the plant itself: they say so, or it shows one potted plant and nothing says that it is another."""
    if not seen or not _is_of_plant(seen):
        return False
    words = straight(message)
    if ANOTHER.search(words) or ASKS_WHETHER.search(words):
        return False
    by_name = rf"\b(?:this is|here is|dit is|hier is|photo of|foto van) {re.escape(name or '')}\b"
    if SELF.search(words) or (name and re.search(by_name, words, re.IGNORECASE)):
        return True
    is_one = ONE_POTTED.search(seen) and not SEVERAL.search(seen) and not UNCLEAR.search(seen)
    return bool(is_one) and not OTHER_KIND.search(f"{seen} {words}")


def _is_known(piece: str) -> bool:
    """Tell whether a piece of a sentence says nothing but how the plant looks."""
    words = re.findall(r"[^\s\-]+", piece.casefold())
    is_known = bool(words) and all(word in ITS_LOOKS or word in OF_ITS_BODY for word in words)
    return is_known and (words[0] not in PLACES or not OF_ITS_BODY.isdisjoint(words))


def _of_itself(sentence: str) -> str:
    """Return the part of a sentence that tells how the plant looks, empty when it begins with something else."""
    sentence = _BEGINS.sub("", sentence)
    sentence = sentence[:1].upper() + sentence[1:]
    places = [0, *(one.end() for one in _CUT.finditer(sentence)), len(sentence)]
    pieces = [sentence[start:end] for start, end in itertools.pairwise(places)]
    kept, is_about_it = "", True
    for place, piece in enumerate(pieces):
        said = re.sub(r"[\s,;.!?]*(?:[,;] (?:and|but))?[\s,;.!?]*$", "", straight(piece)).strip()
        if place == 0:
            # Another kind can only be what the photo is of: who shows it says that this is the plant
            first = OTHER_KIND.sub("plant", said)
            if not _is_of_plant(first) or not _is_known(first):
                return ""
        elif not (is_about_it or said.partition(" ")[0].casefold() in GOES_ON) or not _is_known(said):
            is_about_it = False  # "beside a fern, with dry leaves" tells of the fern
            continue
        elif not is_about_it:
            is_about_it, kept = True, f"{kept.rstrip(' ,;')}, "
        kept += piece
    kept = re.sub(r"(?:\s*[,;])?(?:\s+(?:and|but))?[\s,;.!?]*$", "", kept)
    return f"{kept}." if kept else ""


def of_the_plant(seen: str) -> str:
    """Return only what a photo showed of the plant itself, and nothing of anybody or anything beside it, nor a written text."""
    kept = [_of_itself(one) for one in re.split(r"(?<=[.!?])\s+", " ".join(seen.split()))]
    return " ".join(filter(None, kept))[:WORDS_KEPT].rstrip()


def _before(state: LifeState, who: str | None, now: datetime, *, is_open: bool) -> list[Look]:
    """Return the earlier looks that somebody may hear of, oldest first. One from a private talk stays between those two."""

    def may_hear(one: Look) -> bool:
        is_theirs = key_of(who) != key_of(None) and key_of(one.by) == key_of(who)
        return (one.is_open or not is_open) if is_theirs else one.is_open and not one.is_personal

    return [one for one in state.looks if now - one.time > SAME_OCCASION and may_hear(one)]


def compared(
    state: LifeState, message: str, seen: str | None, who: str | None, now: datetime, name: str | None = None, *, is_open: bool = False,
) -> str | None:
    """Tell how it looked at the last photo of itself and at one of about a month ago; None when this photo does not show it.

    `is_open` tells that others can read the answer.
    """
    if not shows_itself(message, seen, name) or not of_the_plant(seen or ""):
        return None
    # Cleaned again, because an earlier version kept more
    earlier = [one.model_copy(update={"text": of_the_plant(one.text)}) for one in _before(state, who, now, is_open=is_open)]
    earlier = [one for one in earlier if one.text]
    if not earlier:
        return f"{SHOWS_YOU} {FIRST}"
    last = earlier[-1]
    older = [one for one in earlier[:-1] if now - one.time >= LONG_AGO_LEAST and last.time - one.time > SAME_OCCASION]
    chosen = [min(older, key=lambda one: abs((now - one.time) - LONG_AGO))] if older else []
    lines = [f"- {without_digits(ago(one.time, now))}: {quoted(one.text)}" for one in (*chosen, last)]
    return "\n".join([f"{SHOWS_YOU} How you looked on earlier photos:", *lines, COMPARE])


def is_calm(heard: Heard) -> bool:
    """Tell whether nothing comes before talk about its looks."""
    return not (
        heard.needs_help or heard.may_need_help or heard.leaves or heard.offence or heard.own_fault or heard.is_secret
        or heard.asks_to_forget or heard.their_mood <= VERY_SAD
    )


def after_showing(
    state: LifeState, message: str, seen: str | None, heard: Heard, who: str | None, now: datetime, name: str | None, *,
    is_open: bool = False,
) -> LifeState:
    """Keep how it looked on a photo of itself, unless that was shown in confidence. `is_open` tells that others could see it."""
    if heard.is_secret or heard.is_private or heard.asks_to_forget or not shows_itself(message, seen, name):
        return state
    if not (text := of_the_plant(seen or "")):
        return state
    look = Look(time=now, text=text, by=who, is_personal=heard.is_personal, is_open=is_open)
    # A private one takes no place of one that others may hear of
    earlier = [
        one for one in state.looks
        if now - one.time > SAME_OCCASION or (one.is_personal, one.is_open) != (look.is_personal, look.is_open)
    ]
    return state.model_copy(update={"looks": _thinned([*earlier, look])})


def _thinned(looks: Sequence[Look]) -> tuple[Look, ...]:
    """Drop those that lie closest to their neighbours in time, so that daily photos do not push out how it looked a month ago."""
    kept = list(looks)
    while len(kept) > LOOKS_KEPT:
        place = min(range(1, len(kept) - LAST_ONES), key=lambda one: kept[one + 1].time - kept[one - 1].time)
        kept.pop(place)
    return tuple(kept)


def shown_by(looks: Sequence[Look], lately: Sequence[Moment], who: str | None, message: str) -> frozenset[datetime]:
    """Return the times of the photos that somebody wants forgotten when they ask that of a photo, or of everything.

    `lately` holds the last day, because "that photo" can be one of something else.
    """
    if not FORGETS.search(straight(message)):
        return frozenset()
    others = {one.time for one in lately if one.situation.event.seen and key_of(one.situation.event.who) == key_of(who)}
    return frozenset(one.time for one in looks if key_of(one.by) == key_of(who)) | others


def without_secret(looks: Sequence[Look], who: str | None, now: datetime) -> tuple[Look, ...]:
    """Drop what somebody just showed, because they now call it a secret."""
    return tuple(one for one in looks if key_of(one.by) != key_of(who) or now - one.time > JUST_SAID)
