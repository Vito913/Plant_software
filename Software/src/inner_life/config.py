"""Every number and switch of the inner life, in one place. All numbers are starting values, not measurements."""

import json
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import Field, model_validator

from .types import NEUTRAL, Pad, Shape, Unit

type Positive = Annotated[float, Field(gt=0)]
type NotNegative = Annotated[float, Field(ge=0)]
type Chance = Annotated[float, Field(gt=0, lt=1)]
type JudgeName = Literal["jev", "rules", "wording", "recorded"]


class Switches(Shape):
    """Which parts are on. Facts always flow; `body` switches needs and gut feeling."""

    body: bool = True
    recall: bool = True
    reasoning: bool = True
    mood: bool = True  # off: every event starts from the temperament
    response: bool = True
    reflection: bool = True
    memory: bool = True
    mood_bias: bool = True  # recall prefers memories that felt like now
    shuffled_recall: bool = False  # control condition: random memories
    character: bool = True  # off: as born, every day
    opinions: bool = True  # off: everybody is met as for the first time
    talking: bool = False  # on for the living plant: it does not always feel like talking; off, as in the lab, it always does
    # On for the living plant: what is said stirs it, and in a talk it is told what it wants to do instead of what it feels
    impulses: bool = False
    own_mind: bool = False  # on for the living plant: it keeps notes of what it thinks by itself, and changes them
    hides: bool = False  # on for the living plant: it chooses what to show of its feelings, and may lie
    judge: JudgeName = "jev"

    @model_validator(mode="after")
    def _refuse_contradictions(self) -> Self:
        rules = {
            "recall needs memory": self.recall and not self.memory,
            "memory without recall would be written and never read": self.memory and not self.recall,
            "shuffled_recall needs recall": self.shuffled_recall and not self.recall,
            "shuffled_recall excludes mood_bias": self.shuffled_recall and self.mood_bias,
            "reflection needs response": self.reflection and not self.response,
            "the wording judge reads the reply, so it needs response": self.reasoning and self.judge == "wording" and not self.response,
            "opinions need reasoning": self.opinions and not self.reasoning,
            "talking needs response": self.talking and not self.response,
            "hides needs impulses": self.hides and not self.impulses,
            "own_mind needs impulses": self.own_mind and not self.impulses,
            "impulses need opinions, response and body": self.impulses and not (self.opinions and self.response and self.body),
            "without body and reasoning there is no feeling for mood, reflection, memory or character": (
                not (self.body or self.reasoning) and (self.mood or self.reflection or self.memory or self.character)
            ),
        }
        if broken := [text for text, is_broken in rules.items() if is_broken]:
            msg = "; ".join(broken)
            raise ValueError(msg)
        return self


class Comfort(Shape):
    """Ranges in which this plant is well."""

    temperature: tuple[float, float]
    humidity: tuple[float, float]
    soil_moisture: tuple[float, float]
    day_light_lux: Positive = 400.0  # enough light by day
    night_light_lux: Positive = 150.0  # more than this disturbs the night
    day_hours: tuple[int, int] = (9, 18)
    night_hours: tuple[int, int] = (21, 6)
    timezone: str = "Europe/Amsterdam"  # day and night follow the plant's place, not UTC

    @classmethod
    def from_plant_config(cls, path: Path = Path("configs/plant.json")) -> Self:
        """Read the ranges that the old agent uses too."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            temperature=(raw["min_temp"], raw["max_temp"]),
            humidity=(raw["humidity_min"], raw["humidity_max"]),
            soil_moisture=(raw["soil_moisture_min"], raw["soil_moisture_max"]),
        )


class Settings(Shape):
    """Weights, limits and half-lives."""

    # body
    stale_minutes: Positive = 5.0  # readings are called old
    unknown_minutes: Positive = 30.0  # needs become unknown
    repeat_hours: Positive = 3.0  # an ongoing problem starts a new moment at most this often
    quiet_hours: Positive = 3.0  # nothing happened for this long is itself an event

    # recall
    recall_places: Annotated[int, Field(ge=1)] = 3
    mood_bonus_limit: Unit = 0.25  # most of a score that may come from mood
    recall_floor: Unit = 0.35  # memories that score lower do not surface

    # appraisal
    recalled_limit: Unit = 0.25  # most that recalled feelings can move the present one

    # mood
    temperament: Pad = NEUTRAL
    emotion_half_life_hours: Positive = 3.0
    sting_half_life_hours: Positive | None = None  # of what harsh words did to the emotion; None is as long as any emotion
    sting_carried: Unit = 1.0  # share of what one person's words did to its mood that is still there when somebody else speaks
    mood_half_life_hours: Positive = 48.0
    mood_uptake: Unit = 0.15  # share of an emotion that settles into mood
    episode_importance: Unit = 0.6
    episode_floor: Unit = 0.1  # an episode closes when its feeling is weaker than this

    # what a talk stirs up. Which way things push follows from research, how far does not
    talk_half_life_minutes: Positive = 40.0
    talk_hurt_half_life_minutes: Positive = 90.0  # of what is unpleasant in it, which people get over more slowly
    talk_arousal_half_life_minutes: Positive = 12.0  # being stirred up passes first
    talk_most: Annotated[float, Field(gt=0, le=1)] = 0.6  # most that a talk can add on each side; it gets there ever more slowly
    talk_uptake: Unit = 0.02  # share of it that settles into mood
    usual_share: Unit = 0.2  # of the way to each new message, by which it gets used to how somebody is
    usual_weight: Unit = 0.6  # how much of what is usual is no longer felt
    contagion: Unit = 0.24  # share of somebody's own mood that passes to it, when it likes them fully
    concern_half_life_hours: Positive = 6.0  # of what somebody's trouble does to it; longer than a talk, shorter than a hurt

    # what it wants to do in a talk
    impulse_floor: Unit = 0.15  # weaker ones are not told
    impulse_near: Unit = 0.08  # a second one this close to the first is told too
    impulse_lasts: Unit = 0.2  # what an impulse from just before adds to the same one now
    impulse_half_life_minutes: Positive = 6.0
    impulse_asked: Unit = 0.2  # what a question adds to telling its view
    impulse_unasked: Unit = 0.04  # and what is taken from it when nobody asked
    impulse_tires: Unit = 0.4  # what it wanted twice in a row pulls this much less, and as much less again after three times

    # reflection
    reflection_limit_pleasure: Unit = 0.05
    reflection_limit_other: Unit = 0.15

    # memory
    memory_importance: Unit = 0.8  # a single moment this important is kept by itself
    half_life_days_mild: Positive = 30.0
    half_life_days_intense: Positive = 365.0
    strength_floor: Unit = 0.1  # weaker memories do not surface by themselves
    strength_ceiling: Positive = 2.0
    recall_gain: Unit = 0.2
    recall_gain_every_hours: Positive = 24.0

    # character
    character_share: Unit = 0.015  # of the way to what a day taught, each night: half of it in 45 days
    resting_share: Unit = 0.01  # the same for the resting mood, half in 69 days; faster, one terrible day would count too much
    character_half_life_days: Positive = 180.0  # what is not taught again fades like this towards what it was born with
    resting_limit: Unit = 0.15  # most that the resting mood can move away from the temperament, on each axis
    trust_born: Annotated[float, Field(gt=0, lt=1)] = 0.5
    trust_reach: Unit = 0.2  # most that trust can add to or take from the relief that is expected
    sensitivity_limit: Annotated[float, Field(ge=0, lt=1)] = 0.3  # it stays within 1 plus or minus this
    softening: Unit = 0.05  # share of its pull that a painful memory loses when it surfaces in a good hour
    softening_every_hours: Positive = 24.0
    softest_pull: Unit = 0.4

    # opinions
    openness: Unit = 0.6  # trust that a stranger gets in advance; character moves it
    openness_limit: Unit = 0.25
    evidence_half_life_days: Positive = 60.0
    hurt_half_life_days: Positive = 21.0  # of the gravest offence, times its size squared: a small one is over in a day or two
    small_hurt_eases: Unit = 0.4  # share of what is left of a small hurt that friendly or funny words take away
    apology_eases: Unit = 0.5  # share of what is left of a hurt that a sincere apology takes away
    kindness_eases: Unit = 0.08
    kept_promise_eases: Unit = 0.3
    sting_felt: Unit = 1.0  # share of the harm in words that gets to it at all; a thick skin has less
    grudge_weight: Unit = 0.5  # how much an old hurt weighs when its cause speaks again
    event_lean: Unit = 0.15
    regret_weight: Unit = 0.5  # how much it hurts to hear that its own words were wrong
    regret_half_life_days: Positive = 14.0  # of the gravest; a smaller one passes sooner in proportion
    relation_bonus_limit: Unit = 0.1  # most of a memory's score that may come from who was there
    left_alone_minutes: Positive = 60.0  # after a goodbye it says nothing to them unasked

    # own mind
    look_back_hours: Positive = 20.0  # at least, between two times that it goes over its own notes
    look_back_again_hours: Positive = 3.0  # when that failed
    note_changes_most: Annotated[int, Field(ge=1)] = 3  # each time
    new_notes_most: Annotated[int, Field(ge=1)] = 1  # of these
    new_note_days: Annotated[float, Field(ge=0)] = 1.5  # from one new note to the next; changing one can be earlier
    notes_most: Annotated[int, Field(ge=1)] = 40
    note_lasts_days: Positive = 45.0  # without coming to mind

    # own time
    diary_kept: Annotated[int, Field(ge=0)] = 5
    acts_most: Annotated[int, Field(ge=1)] = 10  # in one turn; it can go on in the next
    wake_after_talk_minutes: Positive = 2.0
    unanswered_most: Annotated[int, Field(ge=1)] = 2  # then it waits for a person
    want_wakes: Unit = 0.7  # a want this strong can wake it before the time it chose
    want_rest_hours: Positive = 3.0  # but not so soon after it was awake
    want_wakes_every_hours: Positive = 24.0
    reach_out_per_day: Annotated[int, Field(ge=0)] = 8  # outside a talk

    # coming back later, and jokes
    come_back_chance: Unit = 0.4  # that it means to come back to what a talk left open; the limits above stay on top
    come_back_after_minutes: Positive = 40.0  # at the earliest, after their last words
    come_back_within_hours: Positive = 3.0
    joke_chance: Unit = 0.25  # that it is reminded of a joke that fits

    # speaking
    exchanges_kept: Annotated[int, Field(ge=0)] = 4  # things noticed, and said unasked
    talk_lines_kept: Annotated[int, Field(ge=2)] = 40  # words of a person and answers, kept apart from the above
    talk_letters: Annotated[int, Field(ge=0)] = 6000  # most of a talk that a prompt repeats, about 1500 tokens
    talk_pause_minutes: Positive = 60.0  # silence after which a talk is over
    unprompted_per_hour: Annotated[int, Field(ge=0)] = 1
    unprompted_per_day: Annotated[int, Field(ge=0)] = 4
    speak_threshold: Unit = 0.5

    # how much it feels like talking: chances of a rested, calm plant with a stranger, just after it had company
    write_first_chance: Chance = 0.35  # to write unasked when it wants to say something; the limits above stay on top
    ask_back_chance: Chance = 0.25  # to ask something back in an answer
    carry_on_chance: Chance = 0.9  # to keep a talk going instead of letting it end
    talk_mood_weight: NotNegative = 1.5  # how strongly a pleasant mood raises these chances and an unpleasant one lowers them
    talk_trust_weight: NotNegative = 2.0  # the same for more or less trust than a stranger gets
    talk_hurt_weight: NotNegative = 3.0  # how strongly what still hurts lowers them
    talk_company_weight: NotNegative = 1.0  # how strongly a want for company raises them
    nod_chance: Unit = 0.25  # that a few words which ask nothing get only a sign, where it can give one, such as on Discord
    join_in_chance: Unit = 0.12  # that it says something about light talk between others, times the chance to carry on
    join_in_good_chance: Unit = 0.75  # the same when it has a reason, such as talk about plants or a question to everybody
    join_rests_minutes: NotNegative = 10.0  # after joining in, unless somebody speaks to it
    talk_due_weight: NotNegative = 1.5  # raises only asking, when it is time to ask how something went
    write_first_every_hours: Positive = 4.0  # one decision to write first holds this long, unless somebody speaks
    talk_tires_after: Positive = 25.0  # exchanges in a row after which it is half as rested
    talk_load_most: Positive = 45.0  # more exchanges than this do not make it more tired
    talk_plant_tires: Unit = 0.3  # how much an exchange with another plant counts
    talk_rest_half_life_hours: Positive = 3.0  # quiet time in which half of the tiredness goes
    short_below: Unit = 0.8  # less rested than this, its answers get shorter
    words_when_tired: Annotated[int, Field(ge=6)] = 30  # most words of an answer, times how rested it is
    enough_below: Unit = 0.5  # only when it is less rested than this can it ask for quiet
    quiet_below: Unit = 0.3  # and only when the chance to carry on is smaller than this
    rested_again: Annotated[float, Field(gt=0, lt=1)] = 0.75  # its quiet lasts until it is this rested
    quiet_least_hours: Positive = 1.0
    long_silence_hours: Positive = 12.0  # the first words of somebody after this long are always answered
    urgent_comfort: Unit = 0.4  # a need met less than this is told, whether it feels like talking or not


# How the living plant takes what people say: it shrugs most of it off, is over the rest soon, and takes nothing out on the next person.
# What its body needs, somebody's trouble, kindness and a broken promise count as before. The lab keeps the values above, so that its
# results stay comparable. To make it more or less touchy, change `sting_felt` first
EASYGOING: Final = Settings(
    sting_felt=0.4,
    sting_half_life_hours=1.0,
    sting_carried=0.15,
    talk_hurt_half_life_minutes=30.0,
    talk_hurt_weight=1.5,
    hurt_half_life_days=4.0,
    small_hurt_eases=0.6,
    apology_eases=0.7,
    kindness_eases=0.2,
    grudge_weight=0.2,
)
