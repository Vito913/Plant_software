"""What the plant can think of in a game, its riddles and its "would you rather" questions. Fixed, so that it never changes its mind.

The first English name of a thing, or of the answer to a riddle, is the key under which a life keeps it: do not change those.
"""

from typing import Final, NamedTuple


class Thing(NamedTuple):
    """Something to guess, by every name that counts as right. The first of each is the one that is said."""

    english: tuple[str, ...]
    dutch: tuple[str, ...]


class Riddle(NamedTuple):
    """A riddle with its answers. `dutch` is empty when it only works in English."""

    english: str
    answers: tuple[str, ...]
    dutch: str = ""
    dutch_answers: tuple[str, ...] = ()


class Dilemma(NamedTuple):
    """A "would you rather" question."""

    english: str
    dutch: str


def _thing(english: str, dutch: str) -> Thing:
    return Thing(tuple(english.split(", ")), tuple(dutch.split(", ")))


THINGS: Final[tuple[Thing, ...]] = (
    _thing("cat, kitten, kitty", "kat, poes, kitten"),
    _thing("dog, puppy", "hond, puppy"),
    _thing("elephant", "olifant"),
    _thing("penguin", "pinguïn, pinguin"),
    _thing("giraffe", "giraf, giraffe"),
    _thing("horse, pony", "paard, pony"),
    _thing("bee, honeybee, bumblebee", "bij, honingbij, hommel"),
    _thing("spider", "spin"),
    _thing("snail, slug", "slak"),
    _thing("owl", "uil"),
    _thing("shark", "haai"),
    _thing("whale", "walvis"),
    _thing("frog, toad", "kikker, pad"),
    _thing("butterfly", "vlinder"),
    _thing("crocodile, alligator", "krokodil, alligator"),
    _thing("hedgehog", "egel"),
    _thing("banana", "banaan"),
    _thing("apple", "appel"),
    _thing("pizza", "pizza"),
    _thing("egg", "ei, eitje, eieren"),
    _thing("carrot", "wortel"),
    _thing("ice cream, icecream", "ijsje, ijs, roomijs"),
    _thing("umbrella", "paraplu"),
    _thing("bicycle, bike", "fiets"),
    _thing("piano", "piano"),
    _thing("guitar", "gitaar"),
    _thing("mirror", "spiegel"),
    _thing("candle", "kaars"),
    _thing("pillow, cushion", "kussen"),
    _thing("toothbrush", "tandenborstel"),
    _thing("scissors, pair of scissors", "schaar"),
    _thing("refrigerator, fridge", "koelkast, ijskast"),
    _thing("washing machine, washer", "wasmachine"),
    _thing("telephone, phone, smartphone, cellphone, mobile phone", "telefoon, mobiel, mobieltje, smartphone"),
    _thing("backpack, rucksack", "rugzak, rugtas"),
    _thing("ladder", "ladder"),
    _thing("key", "sleutel"),
    _thing("balloon", "ballon"),
    _thing("snowman", "sneeuwpop, sneeuwman"),
    _thing("lighthouse", "vuurtoren"),
    _thing("bridge", "brug"),
    _thing("airplane, aeroplane, plane, aircraft", "vliegtuig"),
    _thing("train", "trein"),
    _thing("submarine", "duikboot, onderzeeër, onderzeeboot"),
    _thing("moon", "maan"),
    _thing("rainbow", "regenboog"),
    _thing("volcano", "vulkaan"),
    _thing("sock", "sok"),
)


def _riddle(english: str, answers: str, dutch: str = "", dutch_answers: str = "") -> Riddle:
    return Riddle(english, tuple(answers.split(", ")), dutch, tuple(dutch_answers.split(", ")) if dutch_answers else ())


RIDDLES: Final[tuple[Riddle, ...]] = (
    _riddle("What gets wetter the more it dries?", "towel", "Wat wordt natter hoe meer het droogt?", "handdoek, theedoek"),
    _riddle("What has keys but cannot open a single lock?", "piano, keyboard"),
    _riddle("What has hands but cannot clap?", "clock, watch", "Wat heeft wijzers maar kan niets aanwijzen?", "klok, horloge"),
    _riddle("What has one eye but cannot see?", "needle", "Wat heeft één oog maar kan niet zien?", "naald"),
    _riddle("What has a neck but no head?", "bottle, guitar, shirt, sweater",
            "Wat heeft een hals maar geen hoofd?", "fles, gitaar, shirt, trui"),
    _riddle("What has many teeth but cannot bite?", "comb, saw, zipper, zip, gear, rake",
            "Wat heeft veel tanden maar kan niet bijten?", "kam, zaag, rits, tandwiel, hark"),
    _riddle(
        "What can travel around the world while staying in a corner?", "stamp, postage stamp",
        "Wat reist de hele wereld rond en blijft toch in een hoekje?", "postzegel",
    ),
    _riddle("What goes up but never comes down?", "age, your age, my age",
            "Wat gaat altijd omhoog en nooit omlaag?", "leeftijd, je leeftijd, mijn leeftijd"),
    _riddle(
        "The more you take, the more you leave behind. What are they?", "footsteps, footstep, steps, footprints, footprint",
        "Hoe meer je er zet, hoe meer je er achterlaat. Wat zijn het?", "voetstappen, voetstap, stappen, voetafdrukken",
    ),
    _riddle(
        "What can you catch but never throw?", "cold, flu", "Wat kun je wel vatten maar niet gooien?", "kou, verkoudheid, koutje",
    ),
    _riddle("What belongs to you, but other people use it more than you do?", "name, your name, my name",
            "Wat is van jou, maar gebruiken anderen vaker?", "naam, je naam, mijn naam"),
    _riddle(
        "What has cities but no houses, forests but no trees, and rivers but no water?", "map, atlas",
        "Wat heeft steden zonder huizen, bossen zonder bomen en rivieren zonder water?", "kaart, landkaart, atlas, wereldkaart",
    ),
    _riddle(
        "What is full of holes but still holds water?", "sponge", "Wat zit vol gaten maar houdt toch water vast?", "spons",
    ),
    _riddle(
        "What must be broken before you can use it?", "egg", "Wat moet je eerst breken voordat je het kunt gebruiken?", "ei, eitje, eieren",
    ),
    _riddle(
        "I speak without a mouth and hear without ears. What am I?", "echo",
        "Ik praat zonder mond en hoor zonder oren. Wat ben ik?", "echo",
    ),
    _riddle(
        "What gets bigger the more you take away from it?", "hole, pit", "Wat wordt groter hoe meer je ervan weghaalt?", "gat, kuil, put",
    ),
    _riddle(
        "I am tall when I am young and short when I am old. What am I?", "candle",
        "Ik ben lang als ik jong ben en kort als ik oud ben. Wat ben ik?", "kaars",
    ),
    _riddle("What has a thumb and four fingers but is not alive?", "glove, mitten", "Wat heeft vijf vingers maar leeft niet?",
            "handschoen, want"),
    _riddle(
        "What follows you all day in the sun and is gone when it gets dark?", "shadow",
        "Wat volgt je de hele dag in de zon en is weg als het donker wordt?", "schaduw",
    ),
    _riddle(
        "What breaks as soon as you say its name?", "silence, quiet", "Wat verbreek je zodra je de naam ervan zegt?", "stilte",
    ),
    _riddle("What can run but never walks, and has a mouth but never talks?", "river, stream"),
    _riddle(
        "What goes through towns and over hills but never moves?", "road, street, path",
        "Wat gaat door dorpen en over heuvels maar beweegt nooit?", "weg, straat, pad",
    ),
    _riddle("What has legs but cannot walk?", "table, chair, desk", "Wat heeft poten maar kan niet lopen?", "tafel, stoel, bureau"),
    _riddle("What has a head and a tail but no body?", "coin, penny"),
    _riddle("What kind of band never plays music?", "rubber band, elastic band"),
    _riddle("What has ears but cannot hear?", "corn, cornfield, field of corn, corn field"),
    _riddle("What has words but never speaks?", "book", "Wat zit vol woorden maar zegt nooit iets?", "boek"),
    _riddle("What room has no doors and no windows?", "mushroom"),
    _riddle(
        "What can fill a whole room but takes up no space?", "light", "Wat kan een hele kamer vullen maar neemt geen plaats in?", "licht",
    ),
    _riddle(
        "What is always in front of you but can never be seen?", "future, tomorrow", "Wat ligt altijd voor je maar kun je nooit zien?",
        "toekomst, morgen",
    ),
    _riddle(
        "Feed me and I live. Give me a drink and I die. What am I?", "fire, flame",
        "Geef me te eten en ik leef. Geef me te drinken en ik sterf. Wat ben ik?", "vuur, vlam",
    ),
    _riddle(
        "I am light as a feather, yet nobody can hold me for long. What am I?", "breath, air",
        "Ik ben licht als een veertje, maar niemand houdt me lang vast. Wat ben ik?", "adem, lucht",
    ),
    _riddle(
        "What do you throw out when you want to use it, and take in when you are done?", "anchor",
        "Wat gooi je uit als je het nodig hebt en haal je op als je klaar bent?", "anker",
    ),
)

DILEMMAS: Final[tuple[Dilemma, ...]] = (
    Dilemma("Would you rather be able to fly or be invisible?", "Zou je liever kunnen vliegen of onzichtbaar zijn?"),
    Dilemma("Would you rather live on a boat or in a treehouse?", "Zou je liever op een boot wonen of in een boomhut?"),
    Dilemma("Would you rather always whisper or always shout?", "Zou je liever altijd fluisteren of altijd schreeuwen?"),
    Dilemma("Would you rather talk with animals or speak every language?", "Zou je liever met dieren praten of alle talen spreken?"),
    Dilemma("Would you rather have endless summer or endless winter?", "Zou je liever altijd zomer hebben of altijd winter?"),
    Dilemma("Would you rather visit the past or the future?", "Zou je liever het verleden bezoeken of de toekomst?"),
    Dilemma("Would you rather have a tail or wings that do not work?", "Zou je liever een staart hebben of vleugels die niet werken?"),
    Dilemma("Would you rather explore the deep sea or outer space?", "Zou je liever de diepzee verkennen of de ruimte?"),
    Dilemma("Would you rather sneeze glitter or cry lemonade?", "Zou je liever glitter niezen of limonade huilen?"),
    Dilemma("Would you rather never use music again or never use films again?",
            "Zou je liever nooit meer muziek hebben of nooit meer films?"),
    Dilemma("Would you rather be the funniest or the smartest one in a room?", "Zou je liever de grappigste zijn of de slimste?"),
    Dilemma("Would you rather wear wet socks or shoes full of sand?", "Zou je liever natte sokken dragen of schoenen vol zand?"),
    Dilemma("Would you rather have a dragon as small as a cat or a cat as big as a dragon?",
            "Zou je liever een draak zo klein als een kat hebben of een kat zo groot als een draak?"),
    Dilemma("Would you rather know how every story ends or never finish one?",
            "Zou je liever elk einde al kennen of nooit een einde horen?"),
    Dilemma("Would you rather be a famous painter or a famous singer?", "Zou je liever een beroemde schilder zijn of een beroemde zanger?"),
    Dilemma("Would you rather eat only soup or only sandwiches?", "Zou je liever alleen soep eten of alleen boterhammen?"),
    Dilemma("Would you rather have a rewind button or a pause button?", "Zou je liever een terugspoelknop hebben of een pauzeknop?"),
    Dilemma("Would you rather live without mirrors or without clocks?", "Zou je liever zonder spiegels leven of zonder klokken?"),
)
