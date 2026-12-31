"""What the plant thinks of each person, plant or thing it has to do with, and what still hurts.

An opinion is belief, disbelief and uncertainty, which add up to 1. They are worked out from the good and bad
experiences with somebody, as in the privacy assistant of Kökciyan and Yolum (IJCAI 2022): uncertainty stays high while
good and bad contradict each other, and whoever is new gets some trust in advance. Somebody can be trusted with one
thing and not with another: with company, with care, or to keep a promise. A grudge is not a number of its own but a
conclusion from what happened, as the abstractions of Erdogan, Dignum, Verbrugge and Yolum (JAIR 2025) are. What one
person tells about another counts by how often that teller was right, as in Yolum and Singh's referral networks (2005).
What people told about themselves, and what the plant regrets, is in `knowing`. Formulas: MATH.md.
"""

from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from functools import lru_cache
import math
import re
from typing import Final, Literal, NamedTuple

from .config import Settings
from .knowing import JUST_SAID, OWN, about_words, after_forgiveness, learned_about, regrets_in_words, regretted, shares, words_in
from .reasons import ago, quoted, straight
from .types import (
    Aspect,
    Event,
    EventKind,
    Evidence,
    Experience,
    Heard,
    Hearsay,
    Hurt,
    Intent,
    Need,
    Opinion,
    OpinionKind,
    Promise,
    Span,
    Testimony,
    Topic,
)

SOMEONE: Final = "someone"  # whoever does not give a name
HURTFUL: Final = "said something hurtful"
STEPS: Final = 400  # of the numeric integral
KEPT: Final = 30  # experiences told apart; older or lighter ones only count in the evidence
HURTS_KEPT: Final = 8
MOST_KNOWN: Final = 60
NAMELESS_KEPT: Final = 500  # talks in which somebody gave their name only later
KNOWN_FROM: Final = 0.5  # experiences from which somebody is no stranger
TORN: Final = 0.1  # good and bad are this close, so it cannot decide
TRUSTS: Final = 0.68
DISTRUSTS: Final = 0.4
TRUSTS_WITH: Final = 0.63  # one kind of thing, of which there is less experience than of all together
DISTRUSTS_WITH: Final = 0.47
BAD_COUNTS: Final = 2.5  # times a kindness of the same size
NOTABLE: Final = 0.15
OFFENCE: Final = 0.25  # from which something hurts and is remembered as such
GRAVE: Final = 0.5  # an offence from which it is no small thing any more
PLAYFUL: Final = 0.3  # tease from which words that sting a little were meant as play
# How far around these things change little by little: the listener scores in steps of a tenth, so no single step may decide between
# a hurt of days and none. Words begin to sting a little below `OFFENCE`, so that a sting of hours lies between the two
STINGS: Final = 0.225
AROUND_STINGS: Final = 0.075
AROUND_GRAVE: Final = 0.2
AROUND_SMALL: Final = 0.1  # below `GRAVE`, so that jokes take nothing from a hurt that is grave
AROUND_PLAYFUL: Final = 0.2
APOLOGY_HEALS: Final = 0.5  # how much sooner the rest of a hurt halves, for a hurt that apologies took away wholly
ACCIDENT_STINGS: Final = 0.5  # share of a sting that is left when nobody meant it
BLAMED: Final[dict[Intent, float]] = {"deliberate": 1.0, "careless": 0.4, "accident": 0.0}
OLD_BLAME: Final = 0.5  # share of the blame that is left in what an old hurt adds to later words
# The share of insult in what hurts from which it can be answered. The rest is a threat, and that one cannot stand up to
ANSWERABLE: Final = 0.65
AROUND_ANSWERABLE: Final = 0.15
SORE: Final = 0.2  # soreness from which it shows
FRIENDLY: Final = 0.2  # effect, or
AS_FUN: Final = 0.5  # fun, of words that show that all is well again
FADED: Final = 0.02  # of a hurt, after which it is gone
FRESH: Final = timedelta(hours=12)  # until then it is offended, after that it holds a grudge
APOLOGY_EVERY: Final = timedelta(hours=12)  # for each hurt; in between only a larger one adds something
APOLOGIES_MOST: Final = 0.7  # of one hurt, that all apologies together take away; time and kept promises do the rest
EVENT_EVERY: Final = timedelta(hours=6)
DAY: Final = timedelta(days=1)

# ---------- promises ----------
KEEPS_WORD: Final = 1.0
BREAKS_WORD: Final = 1.5
BREAKS_CARE: Final = 0.75
BROKEN_PROMISE: Final = 0.4  # how much it hurts
POSTPONED: Final = 0.3
LONGEST_DELAY: Final = timedelta(hours=24)
PROMISES_KEPT: Final = 4
SAME_PROMISE: Final = timedelta(hours=12)  # deadlines this close, said again within this time, are one promise
SAME_WATER: Final = timedelta(hours=36)  # what was promised for so soon after water came is no longer needed
SIGN: Final = 0.1  # of a kind word
GIVES_WATER: Final = 0.5  # good for care, when somebody was seen to do it
GRACE: Final = timedelta(minutes=30)  # water shows in the soil a little later than it was given

# ---------- gossip ----------
HEARSAY_WEIGHT: Final = 0.5
STRANGERS_TOGETHER: Final = 0.5  # most that all tellers it hardly knows count for
GOSSIP_TOGETHER: Final = 1.5  # most that all gossip counts for
TELLER_KNOWN_FROM: Final = 2.0  # experiences, so at least two days of kindness

HELP_COUNTS: Final = timedelta(days=14)
ASPECTS: Final[tuple[Aspect, ...]] = ("words", "care", "truth", "event")  # what trust as a whole is made of
OF_TOPIC: Final[dict[Topic, tuple[Aspect, ...]]] = {"company": ("words",), "care": ("care", "event"), "honesty": ("truth",)}
A_DAY: Final[dict[Aspect, tuple[float, float]]] = {  # most good and bad that one day can add
    "words": (1.0, 4.0),  # flattery buys no trust, and one bad day is no life of bad days
    "care": (KEEPS_WORD, 2 * BREAKS_CARE),
    "truth": (KEEPS_WORD, 2 * BREAKS_WORD),
    "regard": (1.0, 1.0),
    "scorn": (1.0, 1.0),
}

_EVENTS: Final[dict[EventKind, str]] = {
    EventKind.TOUCHED: "being touched",
    EventKind.WATERED: "being watered",
    EventKind.SUDDEN_CHANGE: "sudden changes",
}
_LACKS: Final[dict[Need, str]] = {
    Need.WATER: "going without the right soil",
    Need.WARMTH: "the wrong temperature",
    Need.AIR_MOISTURE: "the wrong air",
    Need.LIGHT: "the wrong light",
    Need.REST: "light at night",
    Need.CALM: "being moved about",
}
# Words with which the plant says that something hurt, in the two languages that the rules know
HURT_WORDS: Final = re.compile(
    r"\b(?:hurts?|hurtful|offen[ds]\w*|insult\w*|wound\w*|stings?|stung|pijn|gekwetst|kwets\w*|beledig\w*)\b", re.IGNORECASE,
)

type Opinions = tuple[Opinion, ...]
type Regard = Literal["doubts it", "looks down on it", "values it", "not clear"]


class Trust(NamedTuple):
    """An opinion in numbers. Belief, disbelief and uncertainty add up to 1; `expected` is the trust it acts on."""

    belief: float
    disbelief: float
    uncertainty: float
    expected: float


# ---------- belief, disbelief and uncertainty ----------


@lru_cache(maxsize=4096)
def certainty(good: float, bad: float) -> float:
    """Return how much some experiences tell: half the area between their Beta distribution and knowing nothing."""
    scale = math.lgamma(good + bad + 2) - math.lgamma(good + 1) - math.lgamma(bad + 1)
    places = ((step + 0.5) / STEPS for step in range(STEPS))
    area = sum(abs(math.exp(scale + good * math.log(x) + bad * math.log(1 - x)) - 1) for x in places) / STEPS
    return min(1.0, area / 2)


def trust_from(good: float, bad: float, openness: float) -> Trust:
    """Turn experiences into an opinion. `openness` is the trust that a stranger gets in advance."""
    # Counted from what a stranger gets, not from a half, or a first small kindness would lower the trust in them
    sure, share = certainty(round(good, 2), round(bad, 2)), (good + 2 * openness) / (good + bad + 2)
    belief, disbelief = share * sure, (1 - share) * sure
    # The paper takes |openness - disbelief| as the share of the doubt that counts as trust. A first kindness would then
    # lower the trust in a stranger, so here that share stays the same, as in Josang's subjective logic
    return Trust(belief, disbelief, 1 - sure, belief + openness * (1 - sure))


def beside_stranger(expected: float, openness: float) -> float:
    """Return trust as a share of what a stranger gets. Whoever gives strangers none trusts nobody less than them."""
    return expected / openness if openness else 1.0


def _left(size: float, since: datetime, now: datetime, half_life_days: float) -> float:
    return size * 0.5 ** (max(0.0, (now - since) / timedelta(days=1)) / half_life_days)


def _totals(opinion: Opinion, now: datetime, settings: Settings, aspects: Iterable[Aspect]) -> tuple[float, float]:
    found = [opinion.evidence[aspect] for aspect in aspects if aspect in opinion.evidence]
    days = settings.evidence_half_life_days
    return sum(_left(one.good, one.updated, now, days) for one in found), sum(_left(one.bad, one.updated, now, days) for one in found)


def _gossip(opinion: Opinion, own: float, now: datetime, settings: Settings) -> tuple[float, float]:
    """Return what others say as good and bad experience. The more own experience there is, the less it counts."""
    sizes = {id(one): _left(one.weight * abs(one.good), one.time, now, settings.evidence_half_life_days) for one in opinion.told}
    strangers = sum(sizes[id(one)] for one in opinion.told if not one.is_known)
    held = min(1.0, STRANGERS_TOGETHER / strangers) if strangers else 1.0
    counted = [(one.good, sizes[id(one)] * (1.0 if one.is_known else held)) for one in opinion.told]
    share = min(1.0, GOSSIP_TOGETHER / max(GOSSIP_TOGETHER, sum(size for _, size in counted))) / (1 + own)
    return share * sum(size for good, size in counted if good > 0), share * sum(size for good, size in counted if good < 0)


def _experience(opinion: Opinion, now: datetime, settings: Settings, topic: Topic | None = None) -> tuple[float, float]:
    good, bad = _totals(opinion, now, settings, OF_TOPIC[topic] if topic else ASPECTS)
    said_good, said_bad = _gossip(opinion, good + bad, now, settings)
    return good + said_good, bad + said_bad


def trust_in(opinion: Opinion, now: datetime, settings: Settings, topic: Topic | None = None) -> Trust:
    """Return what the plant thinks of somebody now, as a whole or in one kind of thing.

    What nobody confirms any more slowly turns into uncertainty.
    """
    return trust_from(*_experience(opinion, now, settings, topic), settings.openness)


def soreness(opinion: Opinion | None, now: datetime, settings: Settings) -> float:
    """Return how much still hurts, 0 to 1."""
    if opinion is None:
        return 0.0
    return min(1.0, sum(_left(hurt.left, hurt.updated, now, _hurt_half_life(hurt, settings)) for hurt in opinion.hurts))


def _above(value: float, middle: float, around: float) -> float:
    """Return how far a value is past a limit that is no sharp line: 0 until `around` before it, 1 from `around` after it."""
    return min(1.0, max(0.0, round((value - middle + around) / (2 * around), 6)))


def _hurt_half_life(hurt: Hurt, settings: Settings) -> float:
    # A small thing passes in a day or two and a grave one takes weeks, less so after an honest apology
    return settings.hurt_half_life_days * hurt.size**2 * (1 - APOLOGY_HEALS * hurt.apologised)


def _intent(heard: Heard) -> Intent | None:
    """Return how much harm was meant. Nobody who may be in trouble is held to what they say then."""
    return "accident" if heard.needs_help or heard.may_need_help else heard.intent


def as_meant(heard: Heard) -> Heard:
    """Return words with half of their sting when no harm was meant. That also makes what they leave behind heal faster."""
    return _milder(heard, ACCIDENT_STINGS) if _intent(heard) == "accident" else heard


def blame_of(heard: Heard) -> float | None:
    """Return how much of the harm in words is somebody's fault and can be answered, None when there is none or nobody can tell."""
    harm, intent = max(-heard.effect, heard.offence), _intent(heard)
    if harm <= 0 or intent is None:
        return None
    return BLAMED[intent] * _above(heard.offence / harm, ANSWERABLE, AROUND_ANSWERABLE)


def blame_left(opinion: Opinion | None, now: datetime, settings: Settings) -> float | None:
    """Return how far somebody is to blame for what still hurts, None when nothing does or it is not known of any of it."""
    left = [(_left(one.left, one.updated, now, _hurt_half_life(one, settings)), one.blame) for one in opinion.hurts] if opinion else []
    known = [(size, blame) for size, blame in left if blame is not None and size > 0]
    return OLD_BLAME * sum(size * blame for size, blame in known) / sum(size for size, _ in known) if known else None


def _milder(heard: Heard, left: float) -> Heard:
    return heard.model_copy(update={
        "offence": left * heard.offence,
        "effect": heard.effect if heard.effect > 0 else left * heard.effect,
        "regard": heard.regard if heard.regard > 0 else left * heard.regard,
    })


def taken_lightly(heard: Heard) -> Heard:
    """Return words as a friend takes them. "Boring answer, try again" teases; it is no insult and leaves nothing behind.

    What is grave stays as it is, also when it comes with a laugh. In between, part of the sting is left.
    """
    play = _above(heard.tease, PLAYFUL, AROUND_PLAYFUL) * (1 - _above(heard.offence, GRAVE, AROUND_GRAVE))
    return _milder(heard, 1 - play) if play else heard


def shrugged_off(heard: Heard, settings: Settings) -> Heard:
    """Return words with only that part of their harm that gets through its skin. Kindness and somebody's trouble stay as they are."""
    return _milder(heard, settings.sting_felt) if settings.sting_felt < 1 else heard


# ---------- who it is about ----------


def key_of(name: str | None) -> str:
    """Return the name under which somebody is kept; upper and lower case are the same person."""
    return " ".join((name or SOMEONE).split()).casefold()


def find(opinions: Opinions, name: str | None) -> Opinion | None:
    """Return the opinion of somebody, if there is one."""
    return next((one for one in opinions if key_of(one.name) == key_of(name)), None)


def _put(opinions: Opinions, new: Opinion) -> Opinions:
    if find(opinions, new.name) is None:
        if len(opinions) >= MOST_KNOWN:
            oldest = min(opinions, key=_worth)
            opinions = tuple(one for one in opinions if one is not oldest)
        return (*opinions, new)
    return tuple(new if key_of(one.name) == key_of(new.name) else one for one in opinions)


def _worth(opinion: Opinion) -> tuple[bool, bool, datetime]:
    """Tell whom to forget first: names only heard of or met in passing, so that made-up names push out nobody it knows."""
    lived = sum(one.good + one.bad for aspect, one in opinion.evidence.items() if aspect in ASPECTS)
    return bool(opinion.hurts), lived >= KNOWN_FROM or bool(opinion.known), opinion.last


def _met(opinions: Opinions, name: str | None, kind: OpinionKind, now: datetime) -> Opinion:
    known = find(opinions, name)
    return known.model_copy(update={"last": now}) if known else Opinion(name=name or SOMEONE, kind=kind, first=now, last=now)


def introduced(
    opinions: Opinions, name: str, since: datetime | None, now: datetime, settings: Settings | None = None,
) -> Opinions:
    """Move what somebody without a name did in this talk to the name that they now give.

    Otherwise an insult or a promise would stay with nobody as soon as they say who they are. A secret is never moved,
    because it is only likely, not sure, that both are the same person. Evidence fades, so all of it is brought to `now` first.
    """
    nameless = find(opinions, None)
    if nameless is None or since is None or key_of(name) == key_of(None):
        return opinions
    fields = ("experiences", "hurts", "regrets", "promises")
    parts = {field: tuple(one for one in getattr(nameless, field) if one.time >= since) for field in fields}
    known = tuple(one for one in nameless.known if one.learned >= since and not one.is_secret)
    if not known and not any(parts.values()):
        return opinions
    new = _met(opinions, name, "person", now)
    days = (settings or Settings()).evidence_half_life_days
    evidence, rest = _until_now(new.evidence, now, days), _until_now(nameless.evidence, now, days)
    for one in parts["experiences"]:
        good, bad = (_left(max(0.0, size), one.time, now, days) for size in (one.good, -one.good))
        old, left = evidence.get(one.aspect) or Evidence(updated=now), rest[one.aspect]
        evidence[one.aspect] = old.model_copy(update={"good": old.good + good, "bad": old.bad + bad})
        rest[one.aspect] = left.model_copy(update={"good": max(0.0, left.good - good), "bad": max(0.0, left.bad - bad)})
    moved = {field: (*getattr(new, field), *found) for field, found in parts.items()}
    kept = {field: tuple(one for one in getattr(nameless, field) if one.time < since) for field in parts}
    opinions = _put(opinions, new.model_copy(update={**moved, "known": (*new.known, *known), "evidence": evidence}))
    kept["known"] = tuple(one for one in nameless.known if one not in known)
    return _put(opinions, nameless.model_copy(update={**kept, "evidence": rest}))


def _until_now(evidence: dict[Aspect, Evidence], now: datetime, days: float) -> dict[Aspect, Evidence]:
    """Let evidence fade up to now, so that sums of different age can be added."""
    return {
        aspect: one.model_copy(update={
            "good": _left(one.good, one.updated, now, days), "bad": _left(one.bad, one.updated, now, days), "updated": now,
        })
        for aspect, one in evidence.items()
    }


def spoke_nameless(opinions: Opinions, name: str, since: datetime, now: datetime) -> Opinions:
    """Keep that what was said without a name between these times was said by whoever now gives this name."""
    person = _met(opinions, name, "person", now)
    return _put(opinions, person.model_copy(update={"nameless": (*person.nameless, Span(start=since, end=now))[-NAMELESS_KEPT:]}))


def after_talk(opinions: Opinions) -> Opinions:
    """Let go of what somebody without a name told about themselves, because nobody can be told apart by "someone"."""
    nameless = find(opinions, None)
    return _put(opinions, nameless.model_copy(update={"known": ()})) if nameless and nameless.known else opinions


# ---------- experiences ----------


def _add(opinion: Opinion, aspect: Aspect, good: float, what: str, now: datetime, settings: Settings) -> tuple[Opinion, float]:
    """Add one experience, good above 0 and bad below, to the evidence; return how much of it fitted in this day too."""
    old = opinion.evidence.get(aspect) or Evidence(updated=now)
    is_new_day = old.today_began is None or now - old.today_began >= DAY
    began, spent = (now, (0.0, 0.0)) if is_new_day else (old.today_began, (old.good_today, old.bad_today))
    most = A_DAY.get(aspect, (math.inf, math.inf))
    added = min(good, max(0.0, most[0] - spent[0])) if good > 0 else max(good, -max(0.0, most[1] - spent[1]))
    if not added:
        return opinion, 0.0
    days = settings.evidence_half_life_days
    evidence = Evidence(
        good=_left(old.good, old.updated, now, days) + max(0.0, added),
        bad=_left(old.bad, old.updated, now, days) + max(0.0, -added),
        updated=now,
        good_today=spent[0] + max(0.0, added),
        bad_today=spent[1] + max(0.0, -added),
        today_began=began,
    )
    lived = opinion.experiences
    if abs(added) >= NOTABLE:
        lived = (*lived, Experience(time=now, aspect=aspect, good=added, what=what))
        if len(lived) > KEPT:
            lightest = min(lived[:-1], key=lambda one: _left(abs(one.good), one.time, now, days))
            lived = tuple(one for one in lived if one is not lightest)
    return opinion.model_copy(update={"evidence": {**opinion.evidence, aspect: evidence}, "experiences": lived}), added


def _eased(opinion: Opinion, share: float | Callable[[Hurt], float], now: datetime, settings: Settings) -> Opinion:
    """Let every hurt lose a share of what is left of it, the same for all or one that depends on the hurt."""

    def left(hurt: Hurt) -> float:
        taken = share(hurt) if callable(share) else share
        return _left(hurt.left, hurt.updated, now, _hurt_half_life(hurt, settings)) * (1 - taken)

    hurts = (hurt.model_copy(update={"left": left(hurt), "updated": now}) for hurt in opinion.hurts)
    return opinion.model_copy(update={"hurts": tuple(hurt for hurt in hurts if hurt.left >= FADED)})


def _mended(opinion: Opinion, now: datetime, settings: Settings) -> Opinion:
    """Let small hurts pass sooner when they are friendly or joke along. What was grave needs more than that."""

    def share(hurt: Hurt) -> float:
        return settings.small_hurt_eases * (1 - _above(hurt.size, GRAVE - AROUND_SMALL, AROUND_SMALL))

    return _eased(opinion, share, now, settings)


def _after_apology(opinion: Opinion, share: float, now: datetime, settings: Settings) -> Opinion:
    """Keep that somebody said sorry. Each hurt is eased once in a while only, and by all apologies together only so far.

    A larger apology soon after a smaller one counts as if it had come instead of it.
    """
    hurts = []
    for one in opinion.hurts:
        hurt = one.model_copy(update={"apologies": one.apologies + 1})
        # An earlier version kept the time for the whole person
        eased = hurt.eased or (opinion.eased if hurt.apologised else None)
        base, counted = hurt.apologised, 0.0
        if eased and now - eased < APOLOGY_EVERY:
            base, counted = (hurt.eased_from, hurt.eased_by) if hurt.eased else (0.0, hurt.apologised)
        if share > counted:
            taken = max(hurt.apologised, min(APOLOGIES_MOST, 1 - (1 - base) * (1 - share)))
            left = _left(hurt.left, hurt.updated, now, _hurt_half_life(hurt, settings)) * (1 - taken) / (1 - hurt.apologised)
            hurt = hurt.model_copy(update={
                "left": left, "updated": now, "apologised": taken, "eased": now, "eased_by": share, "eased_from": base,
            })
        hurts.append(hurt)
    return opinion.model_copy(update={"hurts": tuple(hurt for hurt in hurts if hurt.left >= FADED)})


def _hurt(opinion: Opinion, size: float, what: str, now: datetime, *, blame: float | None = None) -> Opinion:
    hurts = sorted((*opinion.hurts, Hurt(time=now, what=what, size=size, left=size, updated=now, blame=blame)), key=lambda one: one.left)
    return opinion.model_copy(update={"hurts": tuple(sorted(hurts[-HURTS_KEPT:], key=lambda one: one.time))})


def after_words(
    opinions: Opinions,
    name: str | None,
    message: str,
    heard: Heard,
    now: datetime,
    settings: Settings,
    *,
    kind: OpinionKind = "person",
    own_name: str | None = None,
    has_spoken: bool = False,
) -> Opinions:
    """Learn from what somebody said: about them, about how they see the plant, and about others.

    Args:
        opinions: What it thinks of everybody
        name: Who speaks, if they gave a name
        message: Their words
        heard: What these mean
        now: The present time
        settings: Weights
        kind: What the speaker is
        own_name: What the plant is called, because nobody can tell it about itself
        has_spoken: The plant said something to them lately, so its words can have been wrong
    """
    speaker = _met(opinions, name, kind, now).model_copy(update={"kind": kind})
    is_insult = heard.offence >= OFFENCE
    what = heard.gist or f"said {quoted(message, 120)}"
    known = {word for text in (*(one.text for one in heard.facts), *(one.text for one in speaker.known)) for word in about_words(text)}
    tells = shares(known, what)
    if heard.facts or heard.is_personal or tells:  # because this can come up when somebody else asks about them
        what = "told you something about themselves" if not is_insult else HURTFUL if tells else what
    change = 0.0
    insulting = _above(heard.offence, STINGS, AROUND_STINGS)
    # The more of an insult it is, the more its offence counts instead of how kind or harsh it was
    if good := (1 - insulting) * heard.effect - insulting * BAD_COUNTS * heard.offence:
        speaker, change = _add(speaker, "words", good, what, now, settings)
    if insulting:
        speaker = _hurt(speaker, insulting * heard.offence, what, now, blame=blame_of(heard))
    elif change > 0:
        speaker = _eased(speaker, settings.kindness_eases * change, now, settings)  # so a day of flattery eases little too
    if not is_insult and (heard.effect >= FRIENDLY or heard.fun >= AS_FUN):
        speaker = _mended(speaker, now, settings)
    if heard.apology and speaker.hurts and not is_insult:
        speaker = _after_apology(speaker, settings.apology_eases * heard.apology, now, settings)
    speaker, _ = _add(speaker, "regard", heard.regard, what, now, settings)
    if heard.regard < 0 and is_insult:
        speaker, _ = _add(speaker, "scorn", heard.regard, what, now, settings)
    if heard.needs_help and (not speaker.helped or now - speaker.helped[-1] > FRESH):
        speaker = speaker.model_copy(update={"helped": (*(time for time in speaker.helped if now - time < HELP_COUNTS), now)})
    if heard.waters_within_hours:
        speaker = _promised(speaker, now + timedelta(hours=heard.waters_within_hours), now, settings, postpones=heard.postpones)
    insulted = {one.time for one in speaker.experiences if one.aspect == "words" and one.good < 0}
    is_quarrel = is_insult or any(hurt.time in insulted and now - hurt.time < FRESH and not hurt.apologies for hurt in speaker.hurts)
    speaker = after_forgiveness(speaker, now, settings) if heard.forgives else speaker
    speaker = regretted(speaker, heard, now) if has_spoken and not is_quarrel else speaker
    opinions = _tested(_put(opinions, learned_about(speaker, heard, now)), name, change, now, settings)
    if heard.is_secret:
        opinions = _kept_secret(opinions, name, now)
    for one in () if heard.is_secret else heard.about_others:
        if key_of(one.name) not in {key_of(name), key_of(SOMEONE), key_of(own_name)}:
            opinions = _with_gossip(opinions, name or SOMEONE, one, now)
    return _weighed(opinions, now, settings)


def _kept_secret(opinions: Opinions, name: str | None, now: datetime) -> Opinions:
    """Take out what somebody has just told, also a little before: what they told about others, and the words for what they did."""

    def silent[T](kept: tuple[T, ...], what: str) -> tuple[T, ...]:
        return tuple(one.model_copy(update={"what": what}) if now - one.time <= JUST_SAID else one for one in kept)

    kept = []
    for one in opinions:
        if key_of(one.name) == key_of(name):
            kept.append(one.model_copy(update={
                "experiences": silent(one.experiences, "told you something in confidence"),
                "hurts": silent(one.hurts, HURTFUL),
                "regrets": silent(one.regrets, HURTFUL),
            }))
        else:
            told = tuple(it for it in one.told if key_of(it.teller) != key_of(name) or now - it.time > JUST_SAID)
            kept.append(one if told == one.told else one.model_copy(update={"told": told}))
    return tuple(kept)


# ---------- gossip ----------


def _with_gossip(opinions: Opinions, teller: str, one: Hearsay, now: datetime) -> Opinions:
    """Keep what somebody tells about somebody else, in the place of what the same teller said before."""
    about = _met(opinions, one.name, one.kind, now)
    if about.kind == "event" or not one.good:
        return opinions
    if found := find(opinions, one.name):
        about = about.model_copy(update={"last": found.last})  # hearing of somebody is not meeting them
    earlier = next((old for old in about.told if key_of(old.teller) == key_of(teller)), None)
    new = Testimony(teller=teller, time=now, good=one.good, what=one.what, tested=earlier.tested if earlier else 0.0)
    others = [old for old in about.told if old is not earlier]
    return _put(opinions, about.model_copy(update={"told": (*others, new)[-KEPT:]}))


def _tested(opinions: Opinions, name: str | None, change: float, now: datetime, settings: Settings) -> Opinions:
    """Compare what others said about somebody with what the plant now lives through with them, and judge the tellers by it."""
    about = find(opinions, name)
    if about is None or abs(change) < NOTABLE or not about.told:
        return opinions
    told = []
    for one in about.told:
        size = min(1 - one.tested, abs(change) * abs(one.good))
        told.append(one.model_copy(update={"tested": min(1.0, one.tested + size)}))
        teller = find(opinions, one.teller)
        if teller and size > 0 and key_of(teller.name) != key_of(name):
            was_right = change * one.good > 0
            verdict = f"was {'right' if was_right else 'wrong'} about {about.name}"
            opinions = _put(opinions, _add(teller, "telling", size if was_right else -size, verdict, now, settings)[0])
    return _put(opinions, about.model_copy(update={"told": tuple(told)}))


def _weighed(opinions: Opinions, now: datetime, settings: Settings) -> Opinions:
    """Let everything that was told count by what the plant now thinks of its teller as a teller."""

    def weighed(one: Testimony) -> Testimony:
        teller = find(opinions, one.teller)
        if teller is None:
            return one.model_copy(update={"is_known": False})
        belief = trust_from(*_totals(teller, now, settings, ("telling",)), settings.openness).expected
        is_known = key_of(teller.name) != key_of(None) and sum(_totals(teller, now, settings, ASPECTS)) >= TELLER_KNOWN_FROM
        return one.model_copy(update={"weight": HEARSAY_WEIGHT * belief, "is_known": is_known})

    return tuple(one.model_copy(update={"told": tuple(map(weighed, one.told))}) if one.told else one for one in opinions)


# ---------- events and promises ----------


def after_event(opinions: Opinions, event: Event, pleasure: float, now: datetime, settings: Settings) -> Opinions:
    """Learn from something that happened how that kind of thing usually feels, at most every few hours."""
    name = _name_of(event)
    if name is None or abs(pleasure) < NOTABLE:
        return opinions
    known = find(opinions, name)
    if known and now - known.last < EVENT_EVERY:
        return opinions
    what = event.facts[0].text if event.facts else name
    return _put(opinions, _add(_met(opinions, name, "event", now), "event", pleasure, what, now, settings)[0])


def _name_of(event: Event) -> str | None:
    if event.kind == EventKind.NEED_UNMET and event.needs:
        return _LACKS[event.needs[0]]
    return _EVENTS.get(event.kind)


def after_gift(opinions: Opinions, name: str, now: datetime, settings: Settings) -> Opinions:
    """Credit somebody with water that they were seen to give, as care."""
    person, change = _add(_met(opinions, name, "person", now), "care", GIVES_WATER, "gave you water", now, settings)
    person = _eased(person, settings.kindness_eases * change, now, settings)
    return _tested(_put(opinions, person), name, change, now, settings)


def after_sign(opinions: Opinions, name: str, now: datetime, settings: Settings, *, is_kind: bool) -> Opinions:
    """Count a small sign that somebody gave to its words, such as a heart or a thumb down, far less than words would."""
    what = "liked what you said" if is_kind else "disliked what you said"
    person, change = _add(_met(opinions, name, "person", now), "words", SIGN if is_kind else -SIGN, what, now, settings)
    return _tested(_put(opinions, person), name, change, now, settings)


def _promised(speaker: Opinion, until: datetime, now: datetime, settings: Settings, *, postpones: bool) -> Opinion:
    """Take in a promise of water. Said again it stays one promise with its first deadline; it can be put off once, at a price."""
    first = min(speaker.promises, key=lambda one: one.until, default=None)
    if postpones and first:
        if until <= first.until:
            return speaker
        speaker, _ = _add(speaker, "truth", -POSTPONED, f"put off what they promised, {first.what}", now, settings)
        if first.first_until is not None:
            return speaker
        moved = first.model_copy(update={"until": min(until, first.until + LONGEST_DELAY), "first_until": first.until})
        return speaker.model_copy(update={"promises": tuple(moved if one is first else one for one in speaker.promises)})
    is_same = any(abs(until - one.until) <= SAME_PROMISE and now - one.time <= SAME_PROMISE for one in speaker.promises)
    if is_same or len(speaker.promises) >= PROMISES_KEPT:
        return speaker
    promise = Promise(time=now, until=until, what="to water the plant")
    return speaker.model_copy(update={"promises": (*speaker.promises, promise)})


def with_promises_settled(
    opinions: Opinions, now: datetime, settings: Settings, *, was_watered: bool, by_itself: bool = False, by: str | None = None,
) -> Opinions:
    """Credit promises that came true, and take broken ones badly.

    One watering keeps one promise of each person. Who gave it is not known, so all who promised it share the credit.
    Water that the plant gave itself is nobody's, and makes what was promised for these hours needless. So does water of
    somebody else than whoever promised it, when it is known `by` whom it came.
    """
    if was_watered or by_itself:
        open_with = [one for one in opinions if any(promise.time < now <= promise.until + GRACE for promise in one.promises)]
        for name in [one.name for one in open_with]:
            one = find(opinions, name)  # as it is now, because the one before may have told about them
            promise = min((it for it in one.promises if it.time < now <= it.until + GRACE), key=lambda it: it.until)
            new = one
            is_theirs = not by_itself and (by is None or key_of(by) == key_of(name))
            if is_theirs:
                what, share = f"promised {promise.what}, and it was watered", 1.0 if by else 1 / len(open_with)
                for aspect in ("care", "truth"):
                    new, change = _add(new, aspect, KEEPS_WORD * share, what, now, settings)
                new = _eased(new, settings.kept_promise_eases * share, now, settings)
            rest = tuple(it for it in one.promises if it is not promise and it.until > now + SAME_WATER)
            opinions = _put(opinions, new.model_copy(update={"promises": rest}))
            if is_theirs:
                opinions = _tested(opinions, name, change, now, settings)
    for name in [one.name for one in opinions]:
        one = find(opinions, name)
        if not (broken := [promise for promise in one.promises if now > promise.until + GRACE]):
            continue
        new = one
        for promise in broken:
            what = f"promised {promise.what}, but nobody did"
            new, change = _add(new, "truth", -BREAKS_WORD, what, now, settings)
            new, _ = _add(new, "care", -BREAKS_CARE, what, now, settings)
            new = _hurt(new, BROKEN_PROMISE, what, now)
        opinions = _put(opinions, new.model_copy(update={"promises": tuple(it for it in one.promises if it not in broken)}))
        opinions = _tested(opinions, name, change, now, settings)
    return opinions


# ---------- how it colours a moment ----------


def coloured(heard: Heard, opinion: Opinion | None, now: datetime, settings: Settings) -> tuple[float, float]:
    """Return what somebody's words do to the plant, and what an older hurt adds, both from -1 to 1.

    Kind words count less from somebody it distrusts or is angry with, and a promise less from somebody who broke the
    last ones. Harsh words hurt more from somebody it trusts. Somebody who needs help is met without the old hurt, but
    not every time: that would make it a way to silence a grudge.
    """
    topic: Topic = "honesty" if heard.waters_within_hours else "company"
    trust = trust_in(opinion, now, settings, topic) if opinion else trust_from(0, 0, settings.openness)
    sore = soreness(opinion, now, settings)
    if opinion and heard.needs_help and heard.offence < OFFENCE:
        before = sum(FRESH < now - time < HELP_COUNTS for time in opinion.helped)
        sore *= before / (1 + before)
    if heard.effect > 0:
        belief = beside_stranger(trust.expected, settings.openness) if topic == "honesty" else 1 + trust.expected - settings.openness
        effect = heard.effect * min(1.2, belief) * (1 - 0.7 * sore)
    else:
        effect = heard.effect * (1 + 0.3 * trust.belief)
    return max(-1.0, min(1.0, effect)), -settings.grudge_weight * sore


def lean(opinions: Opinions, event: Event, now: datetime, settings: Settings) -> float:
    """Return how an event is met because of how such events were before, at most `event_lean` either way."""
    if event.kind not in _EVENTS or (known := find(opinions, _EVENTS[event.kind])) is None:
        return 0.0
    trust = trust_in(known, now, settings)
    return settings.event_lean * (trust.belief - trust.disbelief)


def is_hurt_by(opinion: Opinion | None, now: datetime, settings: Settings) -> bool:
    """Tell whether it is offended by somebody or holds a grudge."""
    return soreness(opinion, now, settings) >= SORE


def cares_about(opinion: Opinion, now: datetime, settings: Settings) -> float:
    """Return how much somebody has come to mean to the plant, 0 to 1: the good they did, whatever stands beside it."""
    good, _ = _totals(opinion, now, settings, ASPECTS)
    return good / (good + 3)


# ---------- what the plant itself said ----------


def matches(text: str, what: str) -> bool:
    """Tell whether a text holds at least half of the words that say what something was about, or of all if none do."""
    if wanted := about_words(what):
        return 2 * sum(shares((word,), text) for word in wanted) >= len(wanted)
    wanted = words_in(what)
    return bool(wanted) and 2 * len(wanted & words_in(text)) >= len(wanted)


def brings_up(text: str, what: str, *, is_to_them: bool = True) -> bool:
    """Tell whether words are about something that somebody did and that hurt: they describe it, or say to them that it hurts.

    Said to nobody, a word such as "hurts" or "thirsty" can be about anything, for example about dry soil.
    """
    if is_to_them:
        return bool(HURT_WORDS.search(straight(text))) or matches(text, what)
    wanted = about_words(what) - OWN
    return bool(wanted) and 2 * sum(shares((word,), text) for word in wanted) >= len(wanted)


def told_what_hurt(opinions: Opinions, name: str | None, text: str, *, is_to_them: bool = True) -> Opinions:
    """Keep that the plant has now said to somebody that something hurt."""
    known = find(opinions, name)
    if known is None or not any(not hurt.told and brings_up(text, hurt.what, is_to_them=is_to_them) for hurt in known.hurts):
        return opinions
    hurts = tuple(hurt.model_copy(update={"told": hurt.told or brings_up(text, hurt.what, is_to_them=is_to_them)}) for hurt in known.hurts)
    return _put(opinions, known.model_copy(update={"hurts": hurts}))


def says_again(opinion: Opinion | None, text: str, *, is_to_them: bool = True) -> bool:
    """Tell whether words bring up a hurt that this person has been told about, and no new one."""
    about = [hurt for hurt in opinion.hurts if brings_up(text, hurt.what, is_to_them=is_to_them)] if opinion else []
    return bool(about) and all(hurt.told for hurt in about)


# ---------- in words ----------


def seems_to(opinion: Opinion, now: datetime, settings: Settings) -> Regard:
    """Say how somebody seems to see the plant."""
    seen = trust_from(*_totals(opinion, now, settings, ("regard",)), 0.5)
    if seen.uncertainty >= 0.75 or abs(seen.belief - seen.disbelief) < TORN:
        return "not clear"
    if seen.belief > seen.disbelief:
        return "values it"
    scorn, all_of_it = (_totals(opinion, now, settings, (aspect,))[1] for aspect in ("scorn", "regard"))
    return "looks down on it" if 2 * scorn >= all_of_it else "doubts it"


def stance(opinion: Opinion, now: datetime, settings: Settings) -> str:
    """Draw a conclusion in a few words, such as "holds a grudge"."""
    if is_hurt_by(opinion, now, settings):
        return "offended" if now - opinion.hurts[-1].time < FRESH else "holds a grudge"
    good, bad = _experience(opinion, now, settings)
    trust = trust_in(opinion, now, settings)
    liked = opinion.kind == "event"
    if good + bad < KNOWN_FROM:
        return "hardly knows it" if liked else "hardly knows them"
    if min(good, bad) >= KNOWN_FROM and abs(trust.belief - trust.disbelief) < TORN:
        return "torn"
    if trust.expected >= TRUSTS:
        return "likes it" if liked else "trusts them"
    if trust.expected <= DISTRUSTS:
        return "dislikes it" if liked else "distrusts them"
    return "not sure yet"


def by_topic(opinion: Opinion, now: datetime, settings: Settings) -> str | None:
    """Say what somebody can be trusted with and what not, None unless these differ."""
    yes, no = [], []
    for topic, what in _TO.items():
        if sum(_totals(opinion, now, settings, OF_TOPIC[topic])) >= KNOWN_FROM:
            trust = trust_in(opinion, now, settings, topic).expected
            (yes if trust >= TRUSTS_WITH else no if trust <= DISTRUSTS_WITH else []).append(what)
    return f"You trust them to {' and to '.join(yes)}, not to {' or to '.join(no)}." if yes and no else None


def _nothing_bad(opinion: Opinion) -> str | None:
    """Say that nothing bad is on record of somebody, and what good is; None when something bad is, however old or small.

    Without it "you hardly know them" was taken for a reproach.
    """
    is_bad = any(one.bad > 0 for one in opinion.evidence.values()) or any(one.good < 0 for one in (*opinion.experiences, *opinion.told))
    if is_bad or opinion.hurts or opinion.regrets:
        return None
    good = {aspect for aspect, one in opinion.evidence.items() if one.good > 0}
    so_far = [text for aspect, text in (("words", "been friendly"), ("regard", "taken you seriously")) if aspect in good]
    return f"Nothing bad has happened between you and them.{f' So far they have {' and have '.join(so_far)}.' if so_far else ''}"


def in_words(opinion: Opinion, now: datetime, settings: Settings, *, to_others: bool = False) -> tuple[str, ...]:
    """Tell what the plant thinks of somebody and why, in neutral sentences without numbers. What others said is quoted.

    `to_others` is for when somebody else speaks: it leaves out what passed between the plant and this person, except hurts.
    """
    name, view = "this person" if opinion.name == SOMEONE else opinion.name, stance(opinion, now, settings)
    left_of = [(hurt, _left(hurt.left, hurt.updated, now, _hurt_half_life(hurt, settings))) for hurt in opinion.hurts]
    is_grave = any(hurt.size >= GRAVE and left >= OFFENCE for hurt, left in left_of)  # one that is mostly over is no grudge any more
    told = [
        {
            "offended": f"You are offended by {name}." if is_grave else
            f"Something small that {name} said stung a little. It is nearly over.",
            "holds a grudge": f"You still hold a grudge against {name}." if is_grave else
            f"Something small that {name} said has not quite passed yet. It is no reason to be short with them.",
            "torn": f"You are torn about {name}: the good and the bad weigh about the same. Asking may tell more than guessing.",
        }.get(view, f"{name[0].upper()}{name[1:]}: you {_YOU.get(view, view)}."),
    ]
    if view == "hardly knows them" and not to_others and (fair := _nothing_bad(opinion)):
        told.append(fair)
    told += [found] if (found := by_topic(opinion, now, settings)) else []
    for hurt, left in left_of:
        if left >= SORE / 2 and view in {"offended", "holds a grudge"}:  # what no longer shows is no subject, nor stuff for a joke
            share = left / hurt.size
            faded = "It has hardly faded" if share > 0.75 else "Part of it has faded" if share > 0.4 else "Most of it has faded"
            sorry = f" They said sorry{'' if hurt.apologies == 1 else ' more than once'}." if hurt.apologies else ""
            again = " You have told them so; leave it, unless they come back to it." if hurt.told else ""
            told.append(f"What hurt, {ago(hurt.time, now)}: {quoted(hurt.what)}. {faded}.{sorry}{again}")
    good = [one for one in opinion.experiences if one.good > 0 or one.aspect == "event"]
    weightiest = sorted(good, key=lambda one: -_left(abs(one.good), one.time, now, settings.evidence_half_life_days))
    whats = dict.fromkeys(one.what for one in weightiest if one.aspect in ASPECTS)
    first = {what: next(one for one in weightiest if one.what == what) for what in whats}
    if not (to_others and opinion.kind != "event"):
        told += [f"Known from before, {ago(one.time, now)}: {quoted(what)}" for what, one in list(first.items())[:2]]
    for one in sorted(opinion.told, key=lambda one: -one.weight * abs(one.good))[:2]:
        teller = "Somebody" if one.teller == SOMEONE else one.teller
        told.append(f"{teller} told you, {ago(one.time, now)}: {quoted(one.what)}")
    for promise in opinion.promises:
        late = " They put it off once already." if promise.first_until else ""
        told.append(f"{name} promised {promise.what}, {ago(promise.time, now)}. That is still open.{late}")
    if to_others:
        return tuple(told)
    told += regrets_in_words(opinion, now, settings)
    if (seen := seems_to(opinion, now, settings)) != "not clear":
        told.append(_SEEMS[seen].format(name))
    if opinion.view:
        told.append(f"What you thought about it yourself: {quoted(opinion.view)}")
    return tuple(told)


_TO: Final[dict[Topic, str]] = {"company": "be kind", "care": "look after you", "honesty": "keep a promise"}
_SEEMS: Final[dict[Regard, str]] = {
    "values it": "It seems that {} thinks well of you.",
    "doubts it": "It seems that {} doubts you. Say openly what you do not know, and do not try to win them over.",
    "looks down on it": "It seems that {} looks down on you. Stay yourself, and do not beg to be taken seriously.",
}
_YOU: Final = {
    "hardly knows it": "hardly know it",
    "hardly knows them": "hardly know them",
    "trusts them": "trust them",
    "likes it": "have come to like it",
    "distrusts them": "do not trust them",
    "dislikes it": "have come to dislike it",
    "not sure yet": "are not sure yet",
}
