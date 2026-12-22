"""Every number and switch of the inner life, in one place. All numbers are starting values, not measurements."""

import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .types import NEUTRAL, Pad, Shape, Unit

type Positive = Annotated[float, Field(gt=0)]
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
    mood_half_life_hours: Positive = 48.0
    mood_uptake: Unit = 0.15  # share of an emotion that settles into mood
    episode_importance: Unit = 0.6
    episode_floor: Unit = 0.1  # an episode closes when its feeling is weaker than this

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
    hurt_half_life_days: Positive = 21.0  # of the gravest offence; a smaller one passes sooner in proportion
    apology_eases: Unit = 0.5  # share of what is left of a hurt that a sincere apology takes away
    kindness_eases: Unit = 0.08
    kept_promise_eases: Unit = 0.3
    grudge_weight: Unit = 0.5  # how much an old hurt weighs when its cause speaks again
    event_lean: Unit = 0.15
    regret_weight: Unit = 0.5  # how much it hurts to hear that its own words were wrong
    regret_half_life_days: Positive = 14.0  # of the gravest; a smaller one passes sooner in proportion
    relation_bonus_limit: Unit = 0.1  # most of a memory's score that may come from who was there
    left_alone_minutes: Positive = 60.0  # after a goodbye it says nothing to them unasked

    # own time
    diary_kept: Annotated[int, Field(ge=0)] = 5
    acts_most: Annotated[int, Field(ge=1)] = 10  # in one turn; it can go on in the next
    wake_after_talk_minutes: Positive = 2.0
    unanswered_most: Annotated[int, Field(ge=1)] = 2  # then it waits for a person
    want_wakes: Unit = 0.7  # a want this strong can wake it before the time it chose
    want_rest_hours: Positive = 3.0  # but not so soon after it was awake
    want_wakes_every_hours: Positive = 24.0
    reach_out_per_day: Annotated[int, Field(ge=0)] = 8  # outside a talk

    # speaking
    exchanges_kept: Annotated[int, Field(ge=0)] = 4  # things noticed, and said unasked
    talk_lines_kept: Annotated[int, Field(ge=2)] = 40  # words of a person and answers, kept apart from the above
    talk_letters: Annotated[int, Field(ge=0)] = 6000  # most of a talk that a prompt repeats, about 1500 tokens
    talk_pause_minutes: Positive = 60.0  # silence after which a talk is over
    unprompted_per_hour: Annotated[int, Field(ge=0)] = 1
    unprompted_per_day: Annotated[int, Field(ge=0)] = 4
    speak_threshold: Unit = 0.5
