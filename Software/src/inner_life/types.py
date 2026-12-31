"""Data shapes shared by every part of the inner life. All are immutable and can be saved as JSON."""

from datetime import date, datetime
from enum import StrEnum
import math
from typing import Annotated, Any, Final, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

type Unit = Annotated[float, Field(ge=0, le=1)]
type Signed = Annotated[float, Field(ge=-1, le=1)]

OLD_GOSSIP: Final = 3.0  # gossip was saved times half the trust in its teller; this turns it back, about


class Shape(BaseModel):
    """Base of all shapes: immutable, no unknown fields, no infinite numbers."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


# ---------- feeling ----------


class Pad(Shape):
    """A feeling as pleasure, arousal and dominance, each from -1 to 1."""

    pleasure: Signed = 0.0
    arousal: Signed = 0.0
    dominance: Signed = 0.0

    @classmethod
    def clipped(cls, pleasure: float, arousal: float, dominance: float) -> Self:
        """Make a feeling from values that may lie outside -1 to 1."""
        return cls(**{
            name: max(-1.0, min(1.0, value))
            for name, value in (("pleasure", pleasure), ("arousal", arousal), ("dominance", dominance))
        })

    @property
    def size(self) -> float:
        """Distance from neutral, 0 to about 1.73."""
        return math.hypot(self.pleasure, self.arousal, self.dominance)

    def distance(self, other: "Pad") -> float:
        """Return how far apart two feelings are, 0 to about 3.46."""
        return math.dist(self.values, other.values)

    @property
    def values(self) -> tuple[float, float, float]:
        """Pleasure, arousal and dominance, in that order."""
        return self.pleasure, self.arousal, self.dominance

    def towards(self, other: "Pad", share: float) -> "Pad":
        """Move part of the way to another feeling: share 0 stays here, 1 arrives there."""
        return Pad.clipped(*(a + (b - a) * share for a, b in zip(self.values, other.values, strict=True)))


NEUTRAL = Pad()


# ---------- body ----------


class Sensor(StrEnum):
    """What the board measures. The names are the keys of its message; see _shared/sensor-message.md."""

    TEMPERATURE = "temperature"
    HUMIDITY = "humidity"
    SOIL_MOISTURE = "soil_moisture"
    LIGHT = "light_lux"
    LIGHT_COLOR = "light_rgb"
    COLOR_TEMPERATURE = "color_temperature"
    SHOCKS = "shocks"


class SensorStatus(StrEnum):
    """Whether a value can be trusted."""

    OK = "ok"
    FAILED = "failed"
    OUT_OF_RANGE = "out_of_range"
    STUCK = "stuck"
    MISSING = "missing"


class LightColor(Shape):
    """Raw counts of the colour sensor."""

    red: float
    green: float
    blue: float
    clear: float


class Reading(Shape):
    """One message of the board. A sensor without a usable value is absent from `values`."""

    time: AwareDatetime
    received_at: AwareDatetime
    values: dict[Sensor, float]
    status: dict[Sensor, SensorStatus]
    color: LightColor | None = None
    sequence: int | None = None
    boot: int | None = None


class Need(StrEnum):
    """What the plant needs to be well."""

    WATER = "water"
    WARMTH = "warmth"
    AIR_MOISTURE = "air_moisture"
    LIGHT = "light"
    REST = "rest"
    CALM = "calm"


class NeedState(Shape):
    """How one need is met now.

    Attributes:
        need: Which need
        comfort: 0 not met at all to 1 fully met; None when it is unknown or does not apply now
        side: Whether there is too little or too much of it
        trend: Direction of the comfort
        unmet_hours: How long it has gone unmet
        reliable: False when its sensors are failed, stuck or silent; it then has no part in the feeling
    """

    need: Need
    comfort: Unit | None
    side: Literal["too_little", "right", "too_much"] = "right"
    trend: Literal["improving", "steady", "worsening"] = "steady"
    unmet_hours: Annotated[float, Field(ge=0)] = 0.0
    reliable: bool = True


class Fact(Shape):
    """A neutral sentence written by code, with the sensors it rests on."""

    text: str
    sensors: tuple[Sensor, ...] = ()


class BodyState(Shape):
    """The body at one time.

    Attributes:
        time: Time of the latest reading used
        needs: Every need once
        facts: Neutral sentences, most relevant first
        gut: What the needs feel like, before any reasoning
        gut_strength: How strong that is
        readings_age_minutes: Age of the latest reading
    """

    time: AwareDatetime
    needs: tuple[NeedState, ...]
    facts: tuple[Fact, ...]
    gut: Pad = NEUTRAL
    gut_strength: Unit = 0.0
    readings_age_minutes: float = 0.0

    def need(self, need: Need) -> NeedState:
        """Return the state of one need."""
        return next(state for state in self.needs if state.need == need)


class EventKind(StrEnum):
    """What starts a moment."""

    NEED_UNMET = "need_unmet"
    NEED_MET = "need_met"
    SUDDEN_CHANGE = "sudden_change"
    WATERED = "watered"
    TOUCHED = "touched"
    NIGHT_BEGAN = "night_began"
    NIGHT_ENDED = "night_ended"
    QUIET = "quiet"
    CHAT = "chat"
    REFLECTION = "reflection"


class Cause(Shape):
    """A reading that made an event happen, so an event can never contradict the sensors."""

    sensor: Sensor
    value: float
    previous: float | None = None


class Event(Shape):
    """Something that happened. Sensor events name their causes; chat, quiet, night and reflection need none."""

    kind: EventKind
    time: AwareDatetime
    facts: tuple[Fact, ...] = ()
    causes: tuple[Cause, ...] = ()
    needs: tuple[Need, ...] = ()
    message: str | None = None  # a person's words, chat only
    who: str | None = None  # the name that this person goes by, if any
    to: str | None = None  # the other person whom these words answer or tag, when they are not to the plant
    seen: str | None = None  # what a photo showed that came with the words, in neutral sentences


class Situation(Shape):
    """What the plant faces in this moment. `body` holds facts and needs even when body feeling is off."""

    time: AwareDatetime
    event: Event
    body: BodyState | None = None

    @property
    def fact_texts(self) -> tuple[str, ...]:
        """Facts of the event, then of the body, each once."""
        facts = (*self.event.facts, *(self.body.facts if self.body else ()))
        return tuple(dict.fromkeys(fact.text for fact in facts))


# ---------- memory ----------

type Privacy = Literal["open", "personal", "secret"]


class Memory(Shape):
    """Something remembered. Only strength, last_recalled, times_recalled, pull and softened ever change.

    Attributes:
        strength: Strength at `last_recalled`; use `fading.strength_now` for the present
        pull: Share of its weight with which it still moves the present feeling; painful memories lose some of it
        softened: When it last lost some
        who: Names of the people who were there, if they gave one
        privacy: "personal" holds what somebody told about their own life, "secret" what they asked to keep
        confided_by: Who told that; "someone" for a person without a name
        owners: Of whose life each of `facts` can tell, "" for nobody's. Empty when it was not kept, as in earlier versions
        story_warning: The story's tone contradicts the saved feeling even after a rewrite
    """

    id: str
    time: AwareDatetime
    kind: Literal["episode", "moment", "night", "talk"]
    event_kind: EventKind
    facts: tuple[str, ...]
    needs: dict[Need, Unit] = {}  # comfort at the time, reliable needs only
    before: Pad
    peak: Pad
    end: Pad
    emotion: str
    importance: Unit
    story: str
    story_warning: bool = False
    strength: Annotated[float, Field(ge=0)] = 1.0
    last_recalled: AwareDatetime
    times_recalled: int = 0
    pull: Unit = 1.0
    softened: AwareDatetime | None = None
    who: tuple[str, ...] = ()
    privacy: Privacy = "open"
    confided_by: tuple[str, ...] = ()
    owners: tuple[str, ...] = ()


class RecalledMemory(Shape):
    """A memory that surfaced, and why."""

    memory: Memory
    score: float
    likeness: Unit
    mood_bonus: float = 0.0
    relation_bonus: float = 0.0  # because of whoever speaks now
    strength: float
    reasons: tuple[str, ...]


# ---------- judgement and feeling ----------


class Judgement(Shape):
    """A judge's answers about a situation.

    Attributes:
        unexpected: 0 routine to 1 never seen before
        helps: -1 seriously harms the needs to 1 strongly helps them
        relief: 0 no relief in sight to 1 relief is certain or not needed
        matters: 0 not at all to 1 more than almost anything
        cause: What brought it about
        blame: How far somebody is to blame whom the plant can stand up to, 0 not at all to 1; None when that is not known
        emotion: Closest name in `emotions.EMOTIONS`; for logs only
        judge: Exact name and version of the judge
        raw: The judge's answer as received
    """

    unexpected: Unit
    helps: Signed
    relief: Unit
    matters: Unit
    cause: Literal["nature", "person", "unknown"]
    blame: Unit | None = None
    emotion: str
    judge: str
    raw: dict = {}


class ReplyJudgement(Shape):
    """What a reply shows of how the plant deals with its situation, each 0 to 1."""

    acceptance: Unit = 0.0
    worry: Unit = 0.0
    hope: Unit = 0.0
    blame: Unit = 0.0
    judge: str
    raw: dict = {}


class Tone(Shape):
    """How pleasant a text sounds."""

    pleasure: Signed
    judge: str
    raw: dict = {}


class Appraisal(Shape):
    """The feeling of one moment and where it came from. A part that is off or silent is None.

    Attributes:
        expected_relief: The relief that was counted on, when trust made it differ from what the judge answered
    """

    feeling: Pad
    strength: Unit
    importance: Unit
    emotion: str
    gut: Pad | None = None
    reasoned: Pad | None = None
    recalled: Pad | None = None
    recalled_share: Unit = 0.0
    expected_relief: Unit | None = None


class Episode(Shape):
    """A feeling with a cause that lasts, such as "dry soil since Tuesday"."""

    id: str
    cause: str
    need: Need | None = None
    event_kind: EventKind
    facts: tuple[str, ...]
    started: AwareDatetime
    ended: AwareDatetime | None = None
    before: Pad
    peak: Pad
    end: Pad
    importance: Unit


class Concern(Shape):
    """How much something bad that somebody told of themselves weighs on it, 1 for a death in their family."""

    size: Unit
    time: AwareDatetime  # when they told it
    told: Unit = 0.0  # its size then
    also: tuple[AwareDatetime, ...] = ()  # when they told more of it that is not kept by itself, so that forgetting finds it


class MoodState(Shape):
    """What a talk stirs up, on top of emotion that passes in hours, on top of mood that passes in days, all as of `updated`."""

    updated: AwareDatetime
    talk: Pad = NEUTRAL
    talk_by: str = ""  # the key of the name of whoever stirred that up most
    emotion: Pad = NEUTRAL
    stung: Pad = NEUTRAL  # the part of the emotion that harsh words did
    stung_by: str = ""  # the key of the name of whoever said them last
    concerns: dict[str, tuple[Concern, ...]] = {}  # what people told of their own trouble, by the key of their name
    held: Pad = NEUTRAL  # what a need that is still unmet holds the emotion at; it fades to this instead of to nothing
    held_until: AwareDatetime | None = None  # unless the body tells of it again before
    mood: Pad = NEUTRAL
    episodes: tuple[Episode, ...] = ()  # open ones only

    @property
    def concern(self) -> float:
        """How much the trouble of others weighs on it: the worst of all counts, and not the sum."""
        return max(map(self.concern_for, self.concerns), default=0.0)

    def concern_for(self, key: str) -> float:
        """Return how much the trouble of one person weighs on it, 0 when they told of none. `key` is that of their name."""
        return max((one.size for one in self.concerns.get(key, ())), default=0.0)


# ---------- character ----------

type Part = Literal["pleasure", "arousal", "dominance", "trust", "sensitivity", "openness"]  # the first three are the resting mood


class Influence(Shape):
    """What one kind of day did to one part of character, as far as it still counts.

    A part is what the plant was born with plus the shifts of all its influences, so these are the whole explanation.

    Attributes:
        reason: The kind of day in neutral words, such as "days in which every known need was met"
        shift: How far it moves the part from what it was born with
        nights: How many days of this kind there were
    """

    part: Part
    need: Need | None = None
    reason: str
    shift: float
    nights: Annotated[int, Field(ge=1)] = 1
    first: AwareDatetime
    last: AwareDatetime


class Character(Shape):
    """What months of life made of the plant. Empty is as it was born.

    Attributes:
        influences: What each kind of day did
        unmet_days: Days in a row that ended with a need unmet, for the needs that are unmet now
    """

    influences: tuple[Influence, ...] = ()
    unmet_days: dict[Need, Annotated[int, Field(ge=1)]] = {}


class Traits(Shape):
    """What character comes down to at one time. A need that is absent is as it was born."""

    rest: Pad  # the mood in which it rests
    trust: dict[Need, Unit] = {}
    sensitivity: dict[Need, Annotated[float, Field(gt=0)]] = {}
    openness: Unit | None = None  # trust that a stranger gets in advance


class CharacterStep(Shape):
    """One nightly change of one part of character.

    Attributes:
        nights: More than 1 when nights were missed; they are taken together
    """

    part: Part
    need: Need | None = None
    old: float
    new: float
    reason: str
    nights: Annotated[int, Field(ge=1)] = 1


# ---------- speaking ----------


class Exchange(Shape):
    """One line that was said, or something that was noticed.

    Attributes:
        who: The person who said it or to whom it was said, if known
        is_private: It was said in confidence, so only `who` gets to hear of it
        is_personal: It can tell something of `who`'s own life, so nobody else gets to hear of it; the plant in its own time does
        is_overheard: A person said it, but not to the plant; of a line of the plant, that it joined in with others
        is_open: Others could read it. A line of an earlier version does not tell that, and counts as private
        to: The other person whom these words answer or tag
    """

    time: AwareDatetime
    speaker: Literal["person", "surroundings", "plant"]
    text: str
    who: str | None = None
    is_private: bool = False
    is_personal: bool = False
    is_overheard: bool = False
    is_open: bool = False
    to: str | None = None


class ModelReply(Shape):
    """An answer of a language model, with what it cost."""

    text: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0


type Way = Literal["open", "plays down", "lies"]
type Hides = Literal["feeling", "somebody", "play"]  # how it is, what it thinks of somebody, or nothing: a tall tale


class Shown(Shape):
    """What it let a person see of itself, chosen before it spoke; see `showing`.

    Attributes:
        about: What it was open about or hid
        feeling: The feeling that could be noticed, beside the true one in `Moment.feeling`
        why: Why it chose that, in words of the code
    """

    way: Way
    about: Hides
    feeling: Pad
    why: str


class Lie(Shape):
    """Something untrue that it chose to say.

    Attributes:
        to: The key of the name of whom it told
        truth: What was so
        said: Its words
        owned: When it owned up to it
    """

    time: AwareDatetime
    to: str
    about: Hides
    truth: str
    said: str
    owned: AwareDatetime | None = None


class Reply(Shape):
    """What the plant said.

    Attributes:
        text: None when it stayed silent; `reason` says why
        is_personal: It was said with facts about the person's own life at hand, so it can tell something of them
        kind: Why it stayed silent, for code to read: "hurt" or "wants_quiet"; "says_wants_quiet" is the notice before that
        earlier: The ids of the moments whose answers it looked up for this one, see `own_words`
    """

    text: str | None
    reason: str = ""
    model: str | None = None
    is_personal: bool = False
    kind: Literal["hurt", "wants_quiet", "says_wants_quiet"] | None = None
    earlier: tuple[str, ...] = ()


class Reflection(Shape):
    """The small correction that the plant's own words give to its feeling."""

    pleasure: float = 0.0
    arousal: float = 0.0
    dominance: float = 0.0
    judgement: ReplyJudgement | None = None


class Story(Shape):
    """A memory in the plant's own words."""

    text: str
    warning: bool = False


# ---------- opinions ----------

type OpinionKind = Literal["person", "plant", "thing", "event"]
# `words`: how they talk to it; `care`: what they do for it; `truth`: whether they keep their word; `telling`: whether what
# they tell about others turns out so; `regard`: how they seem to see the plant; `scorn`: how much of that is contempt
type Aspect = Literal["words", "care", "truth", "event", "telling", "regard", "scorn"]
type Topic = Literal["company", "care", "honesty"]  # what somebody can be trusted with


class Hearsay(Shape):
    """What somebody told about somebody else."""

    name: str
    kind: OpinionKind
    good: Signed
    what: str


class Told(Shape):
    """Something that a person told about their own life.

    Attributes:
        text: One short neutral sentence that calls them "they"
        replaces: The known fact that this one makes out of date, word for word
        due_hours: In how many hours it happens, when it is still to come
    """

    text: str
    replaces: str | None = None
    due_hours: Annotated[float, Field(ge=0)] | None = None


Intent = Literal["deliberate", "careless", "accident"]


class Heard(Shape):
    """What a person's words mean to the plant.

    Attributes:
        effect: -1 very hurtful to 1 very kind
        intent: How much harm was meant by what hurts: on purpose, through carelessness or not at all. None when it cannot be told
        offence: How insulting they were
        apology: How sincerely they said sorry
        regard: -1 looks down on the plant or doubts it to 1 trusts and values it
        needs_help: The person is clearly in trouble or very upset
        may_need_help: They are perhaps upset, perhaps joking; it cannot be told
        is_for_plant: The words are meant for the plant, not for somebody else or for anybody who is there
        joining: When they are not: whether a remark of the plant would be welcome
        asks_everybody: They are an open question or call to whoever is there
        name: The name that they gave themselves
        gist: What they did, after their name: "called you useless"
        waters_within_hours: Within how many hours they promised water
        postpones: That promise only moves an earlier one
        leaves: They say goodbye or go away
        language: The language of their words in English, "Dutch"; None when too short to tell
        facts: What they told about their own life
        is_personal: The words touch on what they told about their own life, now or before
        is_secret: They want what they said kept to itself
        is_private: They tell of a private matter of anybody, such as health, love, money or trouble. It counts only for words to others
        forget: Known facts that they want forgotten, word for word
        asks_to_forget: They want something forgotten, known or not
        own_fault: How much the plant's own last words hurt them or were mistaken
        own_fault_what: What was wrong with them: "said that they never come"
        forgives: They forgive the plant
        asks_how_it_is: They ask how the plant is, or whether it is all right
        asks_view: They want an answer of its own: what it thinks is right, would do or would pick. Not what it feels, or thinks of somebody
        room_right: The guess about the room that they say is right
        room_wrong: The one that they say is wrong
        room_told: What they tell about the room themselves
        about_plant: The words are about the plant itself, its body, its care or how it is. True when nobody could tell
        fun: How playful or funny they are
        interest: How much there is in them to think or talk about
        tease: How much they tease the plant, as friends do
        surprise: How unexpected they are in this talk
        their_mood: How the person seems to feel, -1 very bad to 1 very good
        trouble: How bad something is that happened to them or to somebody close to them, 0 nothing to 1 a death
        problem: Why a simpler listener had to answer
    """

    effect: Signed = 0.0
    intent: Intent | None = None
    offence: Unit = 0.0
    apology: Unit = 0.0
    regard: Signed = 0.0
    needs_help: bool = False
    may_need_help: bool = False
    is_for_plant: bool = True
    joining: Literal["stay out", "could", "good moment"] = "stay out"
    asks_everybody: bool = False
    name: str | None = None
    gist: str = ""
    waters_within_hours: Annotated[float, Field(gt=0)] | None = None
    postpones: bool = False
    leaves: bool = False
    language: str | None = None
    facts: tuple[Told, ...] = ()
    is_personal: bool = False
    is_secret: bool = False
    is_private: bool = False
    forget: tuple[str, ...] = ()
    asks_to_forget: bool = False
    own_fault: Unit = 0.0
    own_fault_what: str = ""
    forgives: bool = False
    asks_how_it_is: bool = False
    asks_view: bool = False
    about_others: tuple[Hearsay, ...] = ()
    room_right: str | None = None
    room_wrong: str | None = None
    room_told: str = ""
    about_plant: bool = True
    fun: Unit = 0.0
    interest: Unit = 0.0
    tease: Unit = 0.0
    surprise: Unit = 0.0
    their_mood: Signed = 0.0
    trouble: Unit = 0.0
    listener: str
    problem: str | None = None


class Evidence(Shape):
    """Good and bad experiences of one kind, added up, as of `updated`.

    Attributes:
        good_today: How much good was added since `today_began`, so that one day cannot add without end
        bad_today: The same for bad
    """

    good: Annotated[float, Field(ge=0)] = 0.0
    bad: Annotated[float, Field(ge=0)] = 0.0
    updated: AwareDatetime
    good_today: Annotated[float, Field(ge=0)] = 0.0
    bad_today: Annotated[float, Field(ge=0)] = 0.0
    today_began: AwareDatetime | None = None


class Experience(Shape):
    """One thing that made an opinion. `good` is below 0 when it was bad."""

    time: AwareDatetime
    aspect: Aspect
    good: float
    what: str


class Testimony(Shape):
    """What one teller says about somebody. There is only one per teller.

    Attributes:
        weight: How far the teller is believed at present
        is_known: The teller is no stranger
        tested: How much own experience has already shown whether the teller was right
    """

    teller: str
    time: AwareDatetime
    good: Signed
    what: str
    weight: Unit = 0.3
    is_known: bool = False
    tested: Unit = 0.0


class Hurt(Shape):
    """Something that offended the plant.

    Attributes:
        left: What is left of it as of `updated`
        apologies: How often they said sorry since
        apologised: The share of it that these took away
        eased: When an apology last took something away
        eased_by: How large that apology was
        eased_from: What `apologised` was before it, so that a larger one soon after adds only the difference
        told: The plant has said that this hurt
        blame: How far they were to blame for it; None when that was not known
    """

    time: AwareDatetime
    what: str
    size: Annotated[float, Field(gt=0, le=1)]
    left: Unit
    updated: AwareDatetime
    apologies: Annotated[int, Field(ge=0)] = 0
    apologised: Unit = 0.0
    eased: AwareDatetime | None = None
    eased_by: Unit = 0.0
    eased_from: Unit = 0.0
    told: bool = False
    blame: Unit | None = None


class Regret(Shape):
    """Something that the plant itself said wrong. `left` is what is left of it as of `updated`, else as of `time`."""

    time: AwareDatetime
    what: str
    size: Annotated[float, Field(gt=0, le=1)]
    left: Unit
    said_sorry: bool = False
    forgiven: bool = False
    updated: AwareDatetime | None = None


class Known(Shape):
    """Something that somebody told about their own life.

    Attributes:
        told: Every time at which it, or what it replaced, was told before `learned`
        earlier: What it replaced
        asked: The plant has asked how it went, or let it go
    """

    text: str
    learned: AwareDatetime
    told: tuple[AwareDatetime, ...] = ()
    earlier: tuple[str, ...] = ()
    due: AwareDatetime | None = None
    is_secret: bool = False
    asked: bool = False


class Promise(Shape):
    """Something that somebody said they would do. `first_until` is the deadline from before it was postponed."""

    time: AwareDatetime
    until: AwareDatetime
    what: str
    first_until: AwareDatetime | None = None


class Span(Shape):
    """From when to when something lasted."""

    start: AwareDatetime
    end: AwareDatetime


class Opinion(Shape):
    """What the plant has lived through with somebody or something. Trust and grudges are worked out in `opinions`.

    Attributes:
        told: What others say about them
        known: What they told about their own life
        regrets: What the plant said wrong to them
        helped: When they were in trouble, once for each talk about it
        eased: When an apology of theirs last eased a hurt, in lives of an earlier version; now each hurt keeps that
        nameless: When they spoke without a name in a talk in which they gave it later
        view: What the plant itself thought about it, in its own words
        usual: How good their words usually are for it, -1 to 1, against which new ones are felt
    """

    name: str
    kind: OpinionKind
    first: AwareDatetime
    last: AwareDatetime
    evidence: dict[Aspect, Evidence] = {}
    experiences: tuple[Experience, ...] = ()
    told: tuple[Testimony, ...] = ()
    hurts: tuple[Hurt, ...] = ()
    regrets: tuple[Regret, ...] = ()
    promises: tuple[Promise, ...] = ()
    known: tuple[Known, ...] = ()
    helped: tuple[AwareDatetime, ...] = ()
    eased: AwareDatetime | None = None
    nameless: tuple[Span, ...] = ()
    view: str | None = None
    usual: Signed = 0.0

    @model_validator(mode="before")
    @classmethod
    def _from_earlier_version(cls, given: Any) -> Any:  # noqa: ANN401
        """Read gossip as it was kept before: added up as evidence, however often one teller repeated it."""
        lived = given.get("experiences", ()) if isinstance(given, dict) else ()
        if not any(isinstance(one, dict) and "teller" in one for one in lived):
            return given
        latest = {one["teller"]: one for one in lived if one["aspect"] == "hearsay" and one.get("teller")}
        told = [
            {"teller": teller, "time": one["time"], "good": max(-1.0, min(1.0, OLD_GOSSIP * one["good"])), "what": one["what"]}
            for teller, one in latest.items()
        ]
        kept = [{name: value for name, value in one.items() if name != "teller"} for one in lived if one["aspect"] != "hearsay"]
        evidence = {aspect: one for aspect, one in given.get("evidence", {}).items() if aspect != "hearsay"}
        return given | {"evidence": evidence, "experiences": kept, "told": told}


# ---------- own time ----------


class Act(Shape):
    """One thing that the plant did in its own time, and what came of it."""

    thought: str
    action: str
    to: str = ""
    text: str = ""
    result: str
    is_done: bool = True


class OwnTurn(Shape):
    """A time in which the plant was awake by itself.

    Attributes:
        woke_because: Why it wanted to wake up, in its own words, or what woke it
        wakes_at: When it wants to wake up again
        why: Why then
    """

    id: str
    time: AwareDatetime
    woke_because: str
    acts: tuple[Act, ...]
    wakes_at: AwareDatetime
    why: str


type NoteKind = Literal["thing", "belief", "way", "self"]


class Link(Shape):
    """How one note of its own relates to another, in its own words: "is a kind of"."""

    how: str
    to: str


class PastView(Shape):
    """What it thought before it changed its mind."""

    text: str
    why: str
    until: AwareDatetime


class Note(Shape):
    """Something that the plant thinks by itself, in its own words.

    Attributes:
        kind: What it likes or not, what it holds to be true, how it wants to talk, or who it thinks it is
        words: What people say when they talk about it
        why: Its reason: what makes this matter to a being like it
        used: When it last came to mind in a talk
        past: What it thought of it before, oldest first
    """

    name: str
    kind: NoteKind
    text: str
    words: tuple[str, ...] = ()
    links: tuple[Link, ...] = ()
    why: str
    first: AwareDatetime
    changed: AwareDatetime
    used: AwareDatetime | None = None
    past: tuple[PastView, ...] = ()


class OwnMind(Shape):
    """All that it thinks by itself. Nobody else writes in it.

    Attributes:
        gone: The last notes that it let go of
        looked_back: When it last went over its notes
        seen_until: Up to when it has looked back at its talks
        again_at: When it tries again, after a look back that failed
        just_told: The keys of the views that came to mind with its last answer
    """

    notes: tuple[Note, ...] = ()
    gone: tuple[Note, ...] = ()
    looked_back: AwareDatetime | None = None
    seen_until: AwareDatetime | None = None
    again_at: AwareDatetime | None = None
    just_told: tuple[str, ...] = ()


class Trial(Shape):
    """One use of a thing, of which it is still to be seen what follows. `before` is what was measured then."""

    thing: str
    state: str
    time: AwareDatetime
    before: dict[Sensor, float] = {}


class Tried(Shape):
    """What the plant knows of a thing by having used it. `learned` has what followed, by the state it was put in."""

    first_seen: AwareDatetime
    looked_at: Annotated[int, Field(ge=0)] = 0  # uses of which it saw what followed
    learned: dict[str, str] = {}


# ---------- talking ----------


class Talked(Shape):
    """How much the plant talked lately. How it feels about talking is worked out from this in `talking`.

    Attributes:
        load: Exchanges that weighed on it as of `as_of`
        quiet: From when to when it wants to be left alone, since it last said so
        to_answer: What was said to it in that time and is still to be answered
        checked_on: When it last wrote unasked to whoever was in trouble, by the key of their name
        joined: When it last joined in with people who talk with each other; None once somebody spoke to it after that
        impulse: What it last wanted to do in a talk, see `impulses`; it goes on for a while
        impulse_at: When that was
        impulse_to: Towards whom, by the key of their name
        impulse_row: How many times in a row it wanted that, whoever it was for
        trouble: When somebody last was, or perhaps was, in trouble or felt bad in a talk with it, by the key of their name
    """

    load: Annotated[float, Field(ge=0)] = 0.0
    as_of: AwareDatetime | None = None
    quiet: Span | None = None
    to_answer: tuple[Exchange, ...] = ()
    checked_on: dict[str, AwareDatetime] = {}
    joined: AwareDatetime | None = None
    impulse: str | None = None
    impulse_at: AwareDatetime | None = None
    impulse_to: str = ""
    impulse_row: Annotated[int, Field(ge=0)] = 0
    trouble: dict[str, AwareDatetime] = {}


# ---------- between it and people ----------


class LeftOpen(Shape):
    """Something in a talk that was left open, to which the plant may come back once.

    Attributes:
        what: What they said, in their own words
        why: They told something of their life, got only a sign, or got no answer to what held the plant
        time: When they said that
        last: When they last said anything
        at: When it means to come back to it; None while that is not decided
        is_open: Others could read those words too
    """

    who: str
    what: str
    why: Literal["told", "sign", "gripped"]
    time: AwareDatetime
    last: AwareDatetime
    at: AwareDatetime | None = None
    is_open: bool = False


class Awaited(Shape):
    """Words of the plant in the channel that somebody is still to answer.

    Attributes:
        who: Whose turn it is
        time: When the plant said them
        lines: What they had said, and the words of the plant
        is_next: Nobody has said anything else there since
    """

    who: str
    time: AwareDatetime
    lines: tuple[Exchange, ...]
    is_next: bool = True


class Later(Shape):
    """What the plant may come back to. `rests` tells when it last did so, or was asked not to, by the key of a name."""

    left_open: tuple[LeftOpen, ...] = ()
    rests: dict[str, AwareDatetime] = {}


class Joke(Shape):
    """Something about which the plant and somebody laugh.

    Attributes:
        who: Whose joke it is
        theirs: What they said
        mine: What the plant said to that
        about: The words that say what it is about; fewer once it came back
        time: When it began
        last: When they last laughed at it or brought it up
        laughs: How many times they laughed
        came_back: In how many talks they brought it up themselves
        told: When it was last given to the model to play on
        used: How many times the plant did play on it
        awaits: It just did, and nobody has reacted yet
        misses: How many times in a row nobody laughed then
        is_open: It was said where others could read it
        is_personal: It touches on their own life, so nobody else gets to hear of it
        there: The keys of the others who were there
    """

    who: str
    theirs: str
    mine: str = ""
    about: tuple[str, ...]
    time: AwareDatetime
    last: AwareDatetime
    laughs: Annotated[int, Field(ge=0)] = 0
    came_back: Annotated[int, Field(ge=0)] = 0
    told: AwareDatetime | None = None
    used: Annotated[int, Field(ge=0)] = 0
    awaits: bool = False
    misses: Annotated[int, Field(ge=0)] = 0
    is_open: bool = False
    is_personal: bool = False
    there: tuple[str, ...] = ()


# ---------- the room ----------

type RoomTopic = Literal["sun", "light", "early lamp", "late lamp", "nights", "heating", "airing", "watering", "touches"]


class LampHours(Shape):
    """From when to when a lamp was on, in minutes after local midnight, and how many lux it added."""

    on: Annotated[int, Field(ge=0, lt=1440)]
    off: Annotated[int, Field(ge=0, lt=1440)]
    lux: float


class RoomDay(Shape):
    """What one day, from four in the morning to the next, tells of the room. This is all that is kept of its readings.

    Attributes:
        day: The date on which it began
        light: Middle light of each local hour in lux, without that of a lamp. None when it was not measured well or the plant
            had changed it itself
        sees_steps: Readings came often enough to notice that a lamp is switched
        lamps: When a lamp was on
        middle: Middle of the daylight in minutes after midnight UTC, None when dawn or dusk was not seen
        daylight: Minutes from dawn to dusk
        side: How much more light the first half of the daylight had than the second, -1 to 1
        warmth: Middle temperature by day
        warmth_at_night: The same in the night after it
        warmed: When it became warmer while it was still dark, in minutes after local midnight
        felt_morning: The warmth of the morning was measured
        aired: When warmth and moisture dropped at once and came back
        watered: The soil became wetter, and not by the plant itself
        touches: Taps and shakes, None when they were not counted
    """

    day: date
    light: tuple[float | None, ...] = ()
    sees_steps: bool = False
    lamps: tuple[LampHours, ...] = ()
    middle: float | None = None
    daylight: float | None = None
    side: Signed | None = None
    warmth: float | None = None
    warmth_at_night: float | None = None
    warmed: int | None = None
    felt_morning: bool = False
    aired: int | None = None
    watered: bool = False
    touches: int | None = None


class RoomGuess(Shape):
    """Something that the plant believes of its room.

    Attributes:
        value: Which of the possible guesses on this topic it is, such as "morning" for the sun
        text: A plain sentence without its first capital and last stop
        reasons: What it rests on, in plain words
        first: When it was first held
        last: When something last supported it
        asked: When the plant last asked somebody whether it is right
        confirmed_by: Who said that it is right, "someone" for a person without a name
    """

    topic: RoomTopic
    value: str = ""
    text: str
    sureness: Unit
    reasons: tuple[str, ...] = ()
    first: AwareDatetime
    last: AwareDatetime
    asked: AwareDatetime | None = None
    confirmed_by: str | None = None


class RoomAnswer(Shape):
    """What somebody said about a guess. `weight` is how far they were believed then."""

    topic: RoomTopic
    value: str = ""
    is_right: bool
    by: str
    weight: Unit
    time: AwareDatetime


class RoomTold(Shape):
    """What somebody told about the room: heard, not sensed. `instead_of` is the topic on which they corrected a guess."""

    text: str
    by: str
    weight: Unit
    time: AwareDatetime
    instead_of: RoomTopic | None = None


class RoomPicture(Shape):
    """How the plant pictures its room, from what it sensed over days. It never saw it.

    Attributes:
        days: The last days, oldest first
        until: The first day that was not looked at yet
        since: From which day on a topic counts, because everything before was contradicted
        left_so: Things that the plant itself left in another state than their usual one, since when
        asked: When it last asked about any guess
    """

    days: tuple[RoomDay, ...] = ()
    until: date | None = None
    guesses: tuple[RoomGuess, ...] = ()
    answers: tuple[RoomAnswer, ...] = ()
    told: tuple[RoomTold, ...] = ()
    since: dict[RoomTopic, date] = {}
    left_so: dict[str, AwareDatetime] = {}
    asked: AwareDatetime | None = None


# ---------- photos of itself, and games ----------


class Look(Shape):
    """How it looked on a photo, in words; the photo itself is never kept. `by` is who showed it.

    `is_personal` is for words that touch on that person's life, so nobody else gets to hear them. Nobody else does either
    unless `is_open`: others could see the photo. A look of an earlier version does not tell that, and counts as private.
    """

    time: AwareDatetime
    text: str
    by: str | None = None
    is_personal: bool = False
    is_open: bool = False


type GameName = Literal["choice", "it thinks", "they think", "riddle", "rather"]


class Game(Shape):
    """A game that goes on, or waits.

    Attributes:
        name: Which one; "choice" is that it asked which game they want
        place: The key of whoever plays it alone with the plant; empty for one where others read along and may join in
        who: Who asked for it
        last: When it last went on
        secret: The key in `game_lists` of what it thinks of, or of the riddle or question that it asked last
        asked: Questions so far, or rounds
        lines: What was said in it
        language: "Dutch" or "English", in which it was asked for
    """

    name: GameName
    place: str = ""
    who: str | None = None
    last: AwareDatetime
    secret: str = ""
    asked: Annotated[int, Field(ge=0)] = 0
    lines: tuple[Exchange, ...] = ()
    language: str = "English"


class Score(Shape):
    """How the games with somebody ended. `shared` are those of their wins that others could read along with."""

    who: str
    wins: Annotated[int, Field(ge=0)] = 0
    losses: Annotated[int, Field(ge=0)] = 0
    shared: Annotated[int, Field(ge=0)] = 0


class Games(Shape):
    """Every game that goes on, one for each place, with the scores.

    Attributes:
        over: The last game that ended, without what was said in it
        used: What it thought of or asked lately, so that this does not come back soon
    """

    playing: tuple[Game, ...] = ()
    over: Game | None = None
    scores: tuple[Score, ...] = ()
    used: tuple[str, ...] = ()


# ---------- a whole moment ----------


class Moment(Shape):
    """Everything that happened in one pass, enough to explain or replay it.

    Attributes:
        reasons: Where the feeling came from, in neutral sentences
        impulses: What the feeling made it want to do, strongest first, by the names in `impulses`
        traits: The character that took part; None when it was as born
        character_steps: How the day that ended changed it, only at the first moment of a night
        notes: Fallbacks and problems, such as "jev unreachable, rules judged"
        switches: The resolved switches, from `Switches.model_dump()`
    """

    id: str
    time: AwareDatetime
    situation: Situation
    recalled: tuple[RecalledMemory, ...] = ()
    judgement: Judgement | None = None
    appraisal: Appraisal | None = None
    mood_before: MoodState
    mood_after: MoodState
    feeling: Pad  # the one current feeling that was used for the reply
    reasons: tuple[str, ...] = ()
    impulses: tuple[str, ...] = ()
    reply: Reply | None = None
    reflection: Reflection | None = None
    remembered: tuple[str, ...] = ()  # ids of memories written
    traits: Traits | None = None
    character_steps: tuple[CharacterStep, ...] = ()
    switches: dict = {}
    notes: tuple[str, ...] = ()
    heard: Heard | None = None  # what the words of a person meant
    opinion: tuple[str, ...] = ()  # what it thought of whom or what this moment was about
    is_game: bool = False  # its answer was a move in a game, so it is no view of its own
    shown: Shown | None = None  # what it let them see; None when it made no choice about that


class Freshness(Shape):
    """How much of what happened lately is still fresh, 1 for all of it, as of a time."""

    left: Unit = 1.0
    updated: AwareDatetime


class LifeState(Shape):
    """What must survive between moments and restarts.

    Attributes:
        event_times: When each kind of event last happened, so that it is not repeated all the time
        exchanges: What was noticed, and what the plant said unasked
        talk: The talk that goes on: a person's words and the answers
        talk_began: When that talk began, because `talk` keeps only its last lines
        spoken_times: Unprompted messages of the last day
        urge: Urge to speak, as of `mood.updated`
        last_night_memory: When the nightly memory was last written
        last_night_step: The moment in which character last took its nightly step
        opinions: What it thinks of everybody and everything it has met
        talks_with: The name of whoever talks now
        wakes_at: When it wants to do something by itself again
        wakes_because: Why then
        diary: The last notes that it wrote for itself
        unanswered: Things it said unasked since a person last spoke
        left: Who said goodbye and when, until they speak again
        side_talks: The last lines with each other plant, kept apart from the talk with people
        last_company: When it last talked with somebody
        last_turn: When it was last awake by itself
        woken_by_want: When a strong want last woke it before its time
        woken_for: What it woke to mend, because each thing wakes it only once
        watered_itself: When it last gave itself water
        trials: Uses of things of which it does not know yet what follows
        tried: What it knows of each thing around it
        untold: What it lived through or found out and has told nobody
        talked: How much it talked lately, and whether it wants quiet
        fresh: What is new to it, which fades into boredom; None before the first moment, and when it never gets bored
        gaps: The last times in which it did not live, because the program was off
        room: How it pictures the room it lives in
        own_mind: What it thinks by itself
        later: What it may come back to in its own time
        jokes: What it laughs about with people
        looks: How it looked on the photos of itself that people showed it, oldest first
        games: The games that it plays with people
        lies: What it said that it knew to be untrue, with the truth
        awaited: What it said in the channel that is still to be answered
    """

    mood: MoodState
    body: BodyState | None = None
    event_times: dict[str, AwareDatetime] = {}
    exchanges: tuple[Exchange, ...] = ()
    talk: tuple[Exchange, ...] = ()
    talk_began: AwareDatetime | None = None
    spoken_times: tuple[AwareDatetime, ...] = ()
    urge: Unit = 0.0
    last_night_memory: AwareDatetime | None = None
    last_moment: str | None = None
    character: Character = Character()
    last_night_step: str | None = None
    opinions: tuple[Opinion, ...] = ()
    talks_with: str | None = None
    wakes_at: AwareDatetime | None = None
    wakes_because: str = ""
    diary: tuple[Exchange, ...] = ()
    unanswered: Annotated[int, Field(ge=0)] = 0
    left: dict[str, AwareDatetime] = {}
    side_talks: dict[str, tuple[Exchange, ...]] = {}
    last_company: AwareDatetime | None = None
    last_turn: AwareDatetime | None = None
    woken_by_want: AwareDatetime | None = None
    woken_for: tuple[str, ...] = ()
    watered_itself: AwareDatetime | None = None
    trials: tuple[Trial, ...] = ()
    tried: dict[str, Tried] = {}
    untold: tuple[Exchange, ...] = ()
    talked: Talked = Talked()
    fresh: Freshness | None = None
    gaps: tuple[Span, ...] = ()
    room: RoomPicture = RoomPicture()
    own_mind: OwnMind = OwnMind()
    later: Later = Later()
    jokes: tuple[Joke, ...] = ()
    looks: tuple[Look, ...] = ()
    games: Games = Games()
    lies: tuple[Lie, ...] = ()
    awaited: tuple[Awaited, ...] = ()

    @classmethod
    def newborn(cls, now: datetime, temperament: Pad = NEUTRAL) -> Self:
        """Return the state of a plant whose life starts now."""
        return cls(mood=MoodState(updated=now, mood=temperament))
