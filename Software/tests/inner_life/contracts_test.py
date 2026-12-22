"""The shapes, switches and fakes that every other part builds on."""

import subprocess  # noqa: S404
import sys
from typing import TYPE_CHECKING

from pydantic import ValidationError
import pytest

from src.helpers.emotion_helpers import EMOTION_PAD_VALUES
from src.inner_life.config import Comfort, Settings, Switches
from src.inner_life.emotions import EMOTIONS, closest_emotion, describe
from src.inner_life.types import NEUTRAL, LifeState, Moment, MoodState, Pad, RecalledMemory

from .fakes import AFRAID, HAPPY, NOON, FakeJudge, FakeModel, FakeStore, WordEmbedder, make_memory, make_reading, make_situation

if TYPE_CHECKING:
    from src.inner_life.ports import Embedder, Judge, LanguageModel, LifeStore


def test_feelings_stay_in_range() -> None:
    with pytest.raises(ValidationError):
        Pad(pleasure=1.2)
    assert Pad.clipped(3, -3, 0.5).values == (1, -1, 0.5)
    assert NEUTRAL.towards(AFRAID, 1) == AFRAID
    assert NEUTRAL.towards(AFRAID, 0.5).pleasure == pytest.approx(-0.32)


def test_emotion_values_are_those_of_the_thesis() -> None:
    assert {name: feeling.model_dump() for name, feeling in EMOTIONS.items()} == EMOTION_PAD_VALUES


def test_feelings_in_words() -> None:
    assert closest_emotion(AFRAID) == "frightened"
    assert describe(AFRAID) == "strongly frightened"
    assert describe(NEUTRAL.towards(HAPPY, 0.4)) == "slightly pleasant"
    assert "calm" in describe(Pad(pleasure=0.05))


def test_a_moment_survives_being_saved() -> None:
    mood = MoodState(updated=NOON, emotion=AFRAID)
    recalled = RecalledMemory(memory=make_memory(), score=0.8, likeness=0.8, strength=1, reasons=("same need: water",))
    moment = Moment(
        id="x",
        time=NOON,
        situation=make_situation(),
        recalled=(recalled,),
        mood_before=MoodState(updated=NOON),
        mood_after=mood,
        feeling=AFRAID,
        switches=Switches().model_dump(),
    )
    assert Moment.model_validate_json(moment.model_dump_json()) == moment
    state = LifeState.newborn(NOON)
    assert LifeState.model_validate_json(state.model_dump_json()) == state


@pytest.mark.parametrize(
    "off",
    [
        {"memory": False},
        {"recall": False},
        {"response": False},
        {"reasoning": False},
        {"body": False, "reasoning": False},
        {"shuffled_recall": True},
        {"judge": "wording", "response": False, "reflection": False},
    ],
)
def test_contradictory_switches_are_refused(off: dict) -> None:
    with pytest.raises(ValidationError):
        Switches(**off)


# The arms of the design, section 8.3
ARMS = {
    "full": {},
    "no feelings": {
        "body": False,
        "reasoning": False,
        "mood": False,
        "reflection": False,
        "memory": False,
        "recall": False,
        "character": False,
        "opinions": False,
    },
    "no memory": {"memory": False, "recall": False},
    "no body feeling": {"body": False},
    "no reasoning": {"reasoning": False, "opinions": False},
    "no carry-over": {"mood": False},
    "no reflection": {"reflection": False},
    "mood-blind recall": {"mood_bias": False},
    "shuffled recall": {"mood_bias": False, "shuffled_recall": True},
    "wording judge": {"judge": "wording"},
    "no character": {"character": False},
    "no opinions": {"opinions": False},
}


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_of_the_design_is_allowed(arm: str) -> None:
    assert Switches(**ARMS[arm])


def test_settings_and_comfort_load() -> None:
    assert Settings().mood_bonus_limit == 0.25
    assert Comfort.from_plant_config().soil_moisture == (10, 60)


def test_fakes_fit_the_ports() -> None:
    judge: Judge = FakeJudge(helps=-1)
    model: LanguageModel = FakeModel()
    embedder: Embedder = WordEmbedder()
    store: LifeStore = FakeStore([make_reading(soil_moisture=None)])
    assert judge.name
    assert model.write("a", "b").text
    assert len(embedder.embed(["a b", "c"])) == 2
    assert store.latest(NOON)


def test_the_core_does_not_load_the_old_agent() -> None:
    code = (
        "import pkgutil, importlib, sys, src.inner_life as core\n"
        "for m in pkgutil.walk_packages(core.__path__, 'src.inner_life.'): importlib.import_module(m.name)\n"
        "old = ('torch', 'transformers', 'langchain_core', 'chromadb', 'mysql', 'src.agent', 'src.helpers')\n"
        "print([m for m in old if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert result.stdout.strip() == "[]"
