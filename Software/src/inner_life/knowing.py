"""What the plant knows of somebody's life, and what it regrets having said to them.

A fact is what the person told, in a few neutral words. When its time has come, the plant may ask once how it went. A
regret comes from its own words that hurt or were mistaken. It says sorry once; after that only forgiveness and time ease it.
"""

from collections.abc import Iterable
from datetime import datetime, timedelta
from functools import lru_cache
import re
from typing import Final

from .config import Settings
from .reasons import ago, quoted, span, straight
from .types import Heard, Known, Opinion, Regret

FACTS_KEPT: Final = 25
FACTS_TOLD: Final = 4  # in one prompt
STILL_ASKS: Final = timedelta(days=7)  # after something was due
SOON: Final = timedelta(days=3)
JUST_SAID: Final = timedelta(minutes=10)  # "that is a secret" is also about what was said just before

TIMES_KEPT: Final = 50  # at which one fact was told
FORGOTTEN: Final = "(forgotten, because they asked for it)"
HOW_IT_WENT: Final = re.compile(
    r"\b(?:how did [^.!?]{1,40} go|how (?:was|were) (?:it|that|things)|did (?:it|that) go|"
    r"hoe (?:ging|was|is) (?:het|dat)|(?:is|ging) het (?:gelukt|goed))\b",
    re.IGNORECASE,
)
# Words that do not say what a fact is about: small ones, and those that the plant uses for its own body
COMMON: Final = frozenset(
    """
    the and for but not they them their theirs you your yours she her hers him his its our ours who whom what when where why how
    which this that these those there here then than with without from into onto about after before over under again also too very
    really just only some any all both each every more most much many few less own same other another one two have has had having
    are was were been being will would can could should shall may might must did does doing done don didn doesn isn aren wasn won
    ain get gets got getting make makes made want wants wanted like likes liked love loves loved think thinks know knows known
    feel feels felt say says said tell tells told ask asks asked let lets please forget forgot sorry thank thanks hello yes now
    soon still never always often sometimes today tomorrow yesterday tonight day days week weeks month months year years time
    times thing things something anything everything nothing someone somebody people person good bad well nice new old great
    little big lot lots back going goes went come comes came look looks looking see sees saw take takes took give gives gave
    because while until since live lives lived mine myself plant plants water soil light sun lamp warm cold dry wet air weather
    room pot leaf leaves het een van voor met naar bij aan uit dat dit die deze wie wat waar hoe niet wel ook maar dan nog als
    mijn jouw zijn hun haar hij zij wij jij ben bent was waren heb hebt heeft had hebben kan kunt zal zou moet wil gaan gaat ging
    veel meer heel erg goed vandaag morgen gisteren dag week maand jaar tijd iets niets alles iemand graag vergeet omdat
    call calls called calling name names named naming nobody naam namen heet heten heette noem noemt noemen noemde genoemd niemand
    """.split(),  # noqa: SIM905 - one word a line would hide them
)

# Words with which the plant also tells of its body, its feeling and the room. They tell of a person only where a person is meant
OWN: Final = frozenset(
    """
    tired tiring sleep sleeps sleepy asleep sleeping awake rest resting night morning evening afternoon dark bright quiet silent
    silence loud noise noisy calm alone lonely kind friendly happy sad glad angry afraid scared worried ill sick weak strong healthy
    hurt hurts hurting pain painful ache thirsty thirst hungry drink drinking heat hot cool humid house home garden outside inside
    window curtain table shelf corner door kitchen wall floor summer winter spring autumn rain wind root stem flower bloom grow
    growing growth green brown yellow touch touched move moved moving shaken long short soft hard heavy open closed busy
    moe slapen slaap wakker rust nacht ochtend middag avond donker helder stil stilte rustig alleen eenzaam lief blij verdrietig boos
    bang ziek zwak sterk gezond pijn dorst honger drinken hitte koel huis thuis tuin buiten binnen raam ramen gordijn tafel hoek
    deur keuken muur vloer zomer lente herfst regen wortel wortels stengel bloem bloemen groei groeien groen bruin geel aangeraakt
    verplaatst lang kort zacht zwaar druk
    """.split(),  # noqa: SIM905
)
SOMEBODY: Final = re.compile(
    r"\b(?:some(?:body|one)|(?:a|one|another|the other) (?:person|human)|iemand|(?:een|een andere|de andere) (?:persoon|mens))\b",
    re.IGNORECASE,
)
_CLAUSE: Final = re.compile(r"[,;:]|\b(?:and|but|because|so|that|while|when|if|en|maar|omdat|want|dat|terwijl|toen|als)\b")
_GREETS: Final = re.compile(r"\b(?:hello|hi|hey|dear|good|morning|afternoon|evening|night|hallo|hoi|dag|lieve|beste|goede\w*)\b")
_REPORTS: Final = re.compile(r"\b(?:told|tells|asked|said to|vertelde|zei tegen) (?:me|mij)\b")
_OF_ITSELF: Final = re.compile(
    r"\b(?:me|my|mine|myself|mij|mijn|mezelf|lamp|light|soil|pot|air|window|curtains?|licht|aarde|lucht|raam|gordijn)\b"
    r"|^\s*(?:it\b|het (?:is|was)\b)",
)
_I_AM: Final = re.compile(r"^\s*(?:i|ik)(?:'m| am| was| feel| felt| have been| ben| voel| heb)\b")
_AND_I: Final = re.compile(r" (?:and i|en ik)\b")
_FIRST_PERSON: Final = re.compile(r"\b(?:i|we|ik|wij)\b")
_STARTS_WITH: Final = re.compile(r"^\s*(?:the|this|de|het|deze|dit) (\w+)")
_THEY: Final = re.compile(r"\b(?:he|she|they|him|her|them|his|their|who|whose|hij|zij|ze|hem|haar|hun|hen|die|wie)\b")
_SHE: Final = re.compile(r"\b(?:he|she|him|her|his|they|their|hij|zij|ze|hem|haar)\b")  # as clear as a name in a small household
_YOU: Final = re.compile(r"\b(?:you|your|yours|je|jij|jou|jouw|u|uw)\b")

FAULT: Final = 0.25  # from which own words are regretted
REGRETS_KEPT: Final = 5
ONE_REGRET: Final = timedelta(hours=12)  # so that nobody can collect apologies
AGAIN_WITHIN: Final = timedelta(days=7)
SORRY_LEAVES: Final = 0.6  # of a regret, once it has said sorry
FORGIVEN_LEAVES: Final = 0.2
STILL_REGRETS: Final = 0.1
NOT_YET: Final = "You have not said sorry yet."
SAYS_SORRY: Final = re.compile(
    r"\b(?:(?:i'?m|i am|so|very|really|truly) sorry|^sorry|i apologi[sz]e|my apologies|forgive me|i was wrong|(?:het )?spijt me|"
    r"mijn excuses|vergeef me|sorry (?:for|that|about|voor|dat|i (?!can|do|don|have|haven|need|must)\w+|ik (?!kan|moet|heb geen)\w+)|"
    r"owe (?:you|them) (?:a sorry|an apology))\b",
    re.IGNORECASE,
)


# ---------- what words are about ----------


@lru_cache(maxsize=8192)
def about_words(text: str) -> frozenset[str]:
    """Return the words of a text that say what it is about, without the common ones."""
    return frozenset(word for word in re.findall(r"[^\W_]+", text.casefold()) if (len(word) > 2 or word.isdigit()) and word not in COMMON)


# Words of any talk that `about_words` lets through
FILLER: Final = frozenset(
    """
    though honestly mostly maybe actually obviously basically literally exactly probably definitely whats thats dont didnt isnt cant
    doesnt wont youre theyre ive hes shes lets gonna wanna kinda haha hahaha lol lmao bro dude okay sure yeah yep nah nope depends
    depend means mean kind kinds sort part parts bit stuff point whole ever even else rather instead around through down away off out
    yet already almost enough far first last next best better worst worse great fair fine true false wrong right real different answer
    question mind interesting funny agree
    find finds found lost one ones try keep keeps kept sound sounds sounded believe guess suppose reason
    reasons favorite favourite hold holds put puts use used whether eigenlijk misschien gewoon echt beste beter soort beetje eerst
    laatste volgende vraag antwoord hangt vanaf wel toch
    """.split(),  # noqa: SIM905 - one word a line would hide them
)


def subjects(text: str, names: frozenset[str] = frozenset()) -> frozenset[str]:
    """Return the words of a text that name a subject. A reaction such as "haha ok", "good point" or "why that one" has none."""
    return about_words(straight(text).replace("'", "")) - FILLER - names


def is_alike(one: str, other: str) -> bool:
    """Tell whether two words are forms of the same: "exam" and "exams", "pregnant" and "pregnancy"."""
    if one == other:
        return True
    short, long = sorted((one, other), key=len)
    if long in {f"{short}s", f"{short}es", f"{short[:-1]}ies" if short.endswith("y") else ""}:
        return True
    alike = next((place for place, (a, b) in enumerate(zip(short, long, strict=False)) if a != b), len(short))
    return alike >= 4 and (alike == len(short) or (alike > 4 and alike >= 0.6 * len(long)))


def shares(words: Iterable[str], text: str) -> bool:
    """Tell whether a text has one of these words, in any form."""
    return any(is_alike(word, other) for other in about_words(text) for word in words)


def is_named(text: str, names: Iterable[str]) -> bool:
    """Tell whether a text holds one of these names."""
    return any(re.search(rf"\b{re.escape(name.casefold())}\b", text.casefold()) for name in names)


def words_of_names(opinions: Iterable[Opinion]) -> frozenset[str]:
    """Return the names of everybody the plant knows, as single words. They say who it is about, not what."""
    return frozenset(word for one in opinions if one.kind in {"person", "plant"} for word in re.findall(r"[^\W_]+", one.name.casefold()))


def gives_away(text: str, person: Opinion, names: frozenset[str] = frozenset(), *, is_to_them: bool = False) -> bool:
    """Tell whether words tell a fact of a person's life. This is the one rule for it, whoever hears the words.

    They do when they name the person, or speak of "somebody", and share a word with the fact that says what it is about.
    With "she" or "he" that has to be a word that the plant does not use for itself. Without any of these they need two such
    words. What the plant says of its body, its feeling or the room is not about a person.

    Args:
        text: What the plant says or wants to say
        person: Whose facts these are
        names: Every name it knows, as single words, which say nothing of what a fact is about
        is_to_them: The words are for this person, so that "you" names them
    """
    plain = straight(text).casefold()
    is_about_them = is_to_them or is_named(plain, called(person.name))
    of_people = _about_people(plain, person.name, is_to_them=is_to_them)
    held_by, others = about_words(plain) - names, about_words(of_people)
    for one in person.known:
        about = about_words(one.text) - names
        held = [word for word in about if any(is_alike(word, other) and (other in others or not _is_own(other)) for other in held_by)]
        is_of_her = bool(_SHE.search(of_people)) and any(is_alike(word, other) and not _is_own(other) for word in held for other in others)
        if len(held) >= (1 if is_about_them or is_of_her or SOMEBODY.search(plain) else 2):
            return True
        if not about and is_about_them and _holds_all(one.text, of_people):  # "they love Carl"
            return True
    return False


def called(name: str) -> set[str]:
    """Return what somebody can be called: the whole name, or the first word if that is no small word such as "de"."""
    first = name.casefold().split()[0]
    return {name.casefold()} | ({first} if len(first) > 2 and first not in COMMON else set())


def parts_of_name(name: str) -> set[str]:
    """Return every word that can stand for somebody: "Anna Bee" and "anna_bee92" both give "anna" and "bee", with a possessive s too."""
    parts = {one for one in re.findall(r"[^\W\d_]+", name.casefold()) if len(one) > 2 and one not in COMMON}
    return called(name) | parts | {f"{one}s" for one in parts}


def _holds_all(fact: str, text: str) -> bool:
    wanted = {word for word in words_in(fact) if word not in {"they", "them", "their", "that", "with", "have"}}
    return bool(wanted) and all(any(is_alike(word, other) for other in words_in(text)) for word in wanted)


def _is_own(word: str) -> bool:
    return word in OWN or word.removesuffix("s") in OWN


def _about_people(text: str, name: str, *, is_to_them: bool) -> str:
    """Return those parts of a text that tell of a person, and not of the plant itself or the room."""
    found: list[str] = []
    their_name = re.compile(rf"\b(?:{'|'.join(map(re.escape, called(name)))})\b")
    for sentence in re.split(r"[.!?\n]+", text):
        goes_on = False  # a part that names nobody goes on about whom the part before it was about
        for part in _CLAUSE.split(_AND_I.sub("", _REPORTS.sub("", sentence))):
            start = _STARTS_WITH.match(part)
            is_named_here, i_am = their_name.search(part), _I_AM.search(part)
            of_itself = i_am or (not is_named_here and (_OF_ITSELF.search(part) or (start and _is_own(start[1]))))
            of_a_person = is_named_here or SOMEBODY.search(part) or _THEY.search(part)
            of_a_person = of_a_person or (is_to_them and _YOU.search(part))
            rest = their_name.sub("", _GREETS.sub("", part))
            if of_itself or not re.search(r"\w", rest):  # only a greeting
                goes_on = False
            elif of_a_person:
                goes_on = True
            elif _FIRST_PERSON.search(part):
                goes_on = False
            if goes_on:
                found.append(part)
            goes_on = goes_on or bool(i_am and is_named_here)  # "I feel sorry for Anna, ill and alone"
    return " ".join(found)


# ---------- facts ----------


def same(text: str) -> str:
    """Return a text in the form in which two of them are compared."""
    return " ".join(text.split()).casefold().rstrip(". ")


def learned_about(opinion: Opinion, heard: Heard, now: datetime) -> Opinion:
    """Take in what somebody told about their own life, and let go of what they want forgotten."""
    gone = {same(text) for text in heard.forget}
    new = [] if heard.asks_to_forget else [one for one in heard.facts if same(one.text) != same(FORGOTTEN)]
    gone |= {same(one.replaces) for one in new if one.replaces} | {same(one.text) for one in new}
    if not (gone or new or heard.is_secret):
        return opinion
    known = [one for one in opinion.known if same(one.text) not in gone]
    if heard.is_secret:
        known = [one.model_copy(update={"is_secret": one.is_secret or now - one.learned <= JUST_SAID}) for one in known]
    for one in new:
        due = None if one.due_hours is None else now + timedelta(hours=one.due_hours)
        old = [it for it in opinion.known if same(it.text) in {same(one.text), same(one.replaces or "")}]
        earlier = dict.fromkeys(text for it in old for text in (*it.earlier, it.text) if same(text) != same(one.text))
        times = sorted({time for it in old for time in (*it.told, it.learned)})
        is_secret = heard.is_secret or any(it.is_secret for it in old)  # what is told again stays a secret
        known.append(Known(
            text=one.text, learned=now, due=due, is_secret=is_secret, told=tuple(times[-TIMES_KEPT:]), earlier=tuple(earlier),
        ))
    while len(known) > FACTS_KEPT:
        known.remove(min(known, key=lambda one: (bool(one.due and one.due > now), one.learned)))
    return opinion.model_copy(update={"known": tuple(known)})


def without(opinion: Opinion, text: str) -> tuple[Opinion, tuple[Known, ...]]:
    """Return the opinion without one fact, and what was taken away. What it was before it was replaced counts too."""
    gone = tuple(one for one in opinion.known if same(text) in map(same, (one.text, *one.earlier)))
    return opinion.model_copy(update={"known": tuple(one for one in opinion.known if one not in gone)}), gone


def is_due(one: Known, now: datetime) -> bool:
    """Tell whether it is time to ask how something went."""
    return one.due is not None and not one.asked and one.due <= now <= one.due + STILL_ASKS


def facts_in_words(opinion: Opinion, now: datetime, *, message: str = "", with_secrets: bool = True) -> tuple[str, ...]:
    """Tell the few facts that matter now: what is due, what the words are about, what comes soon, and the newest."""
    words = about_words(message)

    def rank(one: Known) -> tuple[bool, bool, bool, datetime]:
        return is_due(one, now), shares(words, one.text), bool(one.due and now < one.due <= now + SOON), one.learned

    known = [one for one in opinion.known if with_secrets or not one.is_secret]
    return tuple(_fact(one, now) for one in sorted(known, key=rank, reverse=True)[:FACTS_TOLD])


def words_in(text: str) -> set[str]:
    """Return the words of a text that say what it is about."""
    return {word for word in re.findall(r"[^\W\d_]+", text.casefold()) if len(word) > 3}


def _fact(one: Known, now: datetime) -> str:
    when = ""
    if is_due(one, now) and one.due:
        when = f" That was to be {ago(one.due, now)}. You may ask once how it went."
    elif one.due and one.due > now:
        when = f" That is in about {span((one.due - now) / timedelta(minutes=1))}."
    secret = " They asked you to tell nobody." if one.is_secret else ""
    return f"{ago(one.learned, now)}: {quoted(one.text)}.{when}{secret}"


def after_asking(opinion: Opinion, text: str, now: datetime) -> Opinion:
    """Keep that the plant asked how something went that was due, so that it does so once."""
    if "?" not in text or not any(is_due(one, now) for one in opinion.known):
        return opinion
    due = [one for one in opinion.known if is_due(one, now)]
    asked = [one for one in due if shares(about_words(one.text), text)] or (due[:1] if HOW_IT_WENT.search(text) else [])
    return opinion.model_copy(update={"known": tuple(one.model_copy(update={"asked": one.asked or one in asked}) for one in opinion.known)})


# ---------- regrets ----------


def regret_left(regret: Regret, now: datetime, settings: Settings) -> float:
    """Return what is left of a regret. A small one passes sooner."""
    days = max(0.0, (now - (regret.updated or regret.time)) / timedelta(days=1))
    return regret.left * 0.5 ** (days / (settings.regret_half_life_days * regret.size))


def regretted(opinion: Opinion, heard: Heard, now: datetime) -> Opinion:
    """Regret own words that hurt this person or were mistaken. Being told so again and again counts less each time."""
    if heard.own_fault < FAULT or any(now - one.time < ONE_REGRET for one in opinion.regrets):
        return opinion
    size = heard.own_fault / (1 + sum(now - one.time < AGAIN_WITHIN for one in opinion.regrets))
    what = heard.own_fault_what or "said something that hurt them"
    regret = Regret(time=now, what=what, size=size, left=size, updated=now)
    return opinion.model_copy(update={"regrets": (*opinion.regrets, regret)[-REGRETS_KEPT:]})


def after_forgiveness(opinion: Opinion, now: datetime, settings: Settings) -> Opinion:
    """Let regrets go when the person forgives."""
    return _changed(opinion, now, settings, FORGIVEN_LEAVES, "forgiven")


def after_saying_sorry(opinion: Opinion, text: str, now: datetime, settings: Settings) -> Opinion:
    """Keep that the plant said sorry, if it did."""
    return _changed(opinion, now, settings, SORRY_LEAVES, "said_sorry") if SAYS_SORRY.search(straight(text)) else opinion


def _changed(opinion: Opinion, now: datetime, settings: Settings, leaves: float, field: str) -> Opinion:
    if all(getattr(one, field) for one in opinion.regrets):
        return opinion
    regrets = tuple(
        one if getattr(one, field)
        else one.model_copy(update={field: True, "left": leaves * regret_left(one, now, settings), "updated": now})
        for one in opinion.regrets
    )
    return opinion.model_copy(update={"regrets": regrets})


def worst_regret(opinion: Opinion, now: datetime, settings: Settings) -> Regret | None:
    """Return the regret that still weighs most, if one does."""
    found = max(opinion.regrets, key=lambda one: regret_left(one, now, settings), default=None)
    return found if found and regret_left(found, now, settings) >= STILL_REGRETS else None


def regrets_in_words(opinion: Opinion, now: datetime, settings: Settings) -> list[str]:
    """Tell what the plant still regrets, and what is left to do about it."""
    told = []
    for one in opinion.regrets:
        if regret_left(one, now, settings) < STILL_REGRETS:
            continue
        rest = "They forgave you." if one.forgiven else "You have said sorry; let it rest." if one.said_sorry else NOT_YET
        told.append(f"What you regret, {ago(one.time, now)}: you {quoted(one.what)}. {rest}")
    return told
