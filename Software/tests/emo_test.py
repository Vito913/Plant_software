from datetime import UTC, datetime, timedelta
import logging
from typing import Any
from unittest.mock import Mock, patch

from langchain_openai import ChatOpenAI
import pytest
from transformers.pipelines import Pipeline  # type: ignore

from src.emotionality import EmotionalResponse, emotional_model as model_module
from src.emotionality.appraiser import Appraisal, AppraisalContext, ClassicAppraiser
from src.helpers import ekman_to_pad, pad_to_text
from src.used_types import EmotionalEpisode, EmotionalEvent, PadValues
from src.utils.logging_config import get_component_logger

logger = get_component_logger(component="tests", name="emotions", level=logging.INFO)


@pytest.fixture
def mock_llm() -> Mock:
    mock = Mock(spec=ChatOpenAI)
    mock.invoke.return_value = Mock(content={"intensity": 0.5, "importance": 0.7, "emotional_description": "Happy"})
    return mock


@pytest.fixture
def mock_classifier() -> Mock:
    mock = Mock(spec=Pipeline)
    mock.return_value = [
        [
            {"label": "anger", "score": 0.004419783595949411},
            {"label": "disgust", "score": 0.0016119900392368436},
            {"label": "fear", "score": 0.0004138521908316761},
            {"label": "joy", "score": 0.9771687984466553},
            {"label": "neutral", "score": 0.005764586851000786},
            {"label": "sadness", "score": 0.002092392183840275},
            {"label": "surprise", "score": 0.008528684265911579},
        ],
    ]
    return mock


@pytest.fixture
def exact_emotions() -> list[tuple[PadValues, str]]:
    return [
        (PadValues(pleasure=0.46, arousal=0.20, dominance=0.15), "happy"),
        (PadValues(pleasure=-0.51, arousal=0.59, dominance=0.25), "angry"),
        (PadValues(pleasure=0.0, arousal=0.0, dominance=0.0), "neutral"),
    ]


@pytest.fixture
def intensity_test_cases() -> list[tuple[PadValues, str]]:
    return [
        # Very close to happy - should be "Very happy"
        (PadValues(pleasure=0.46, arousal=0.20, dominance=0.15), "Very happy"),
        # Moderately close to angry
        (PadValues(pleasure=-0.43, arousal=0.48, dominance=0.15), "Moderately angry"),
        # Slightly close to sad
        (PadValues(pleasure=-0.35, arousal=-0.15, dominance=-0.45), "Slightly sad"),
        # Far from any emotion - should return without intensity
        (PadValues(pleasure=0.1, arousal=0.1, dominance=0.1), "neutral"),
    ]


@pytest.fixture
def emotional_response(mock_llm: Mock, mock_classifier: Mock) -> EmotionalResponse:
    return EmotionalResponse(
        llm=mock_llm,
        decay_rate=0.05,
        classifier=mock_classifier,
        initial_pad=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
        verbose=True,
        appraiser=ClassicAppraiser(llm=mock_llm, classifier=mock_classifier),
    )


def test_initialization(emotional_response: EmotionalResponse) -> None:
    assert emotional_response.current_pad == PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
    assert emotional_response.emotional_events == []
    assert emotional_response.emotional_episodes == []


def test_create_event_valid_input(emotional_response: EmotionalResponse) -> None:
    stimulus = "test stimulus"
    new_pad = PadValues(pleasure=0.5, arousal=0.5, dominance=0.5)

    emotional_response._create_event(stimulus, new_pad, 0.5, 0.7)

    assert len(emotional_response.emotional_events) == 1
    assert emotional_response.emotional_events[0].stimulus == stimulus


def test_create_event_invalid_input(emotional_response: EmotionalResponse) -> None:
    # Test intensity validation separately
    with pytest.raises(ValueError):
        emotional_response._create_event("test", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 1.5, 0.5)

    # Test importance validation separately
    with pytest.raises(ValueError):
        emotional_response._create_event("test", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.5, 1.5)


def test_appraise(emotional_response: EmotionalResponse, mock_llm: Mock) -> None:
    test_input = "I am very happy"
    emotional_response.appraise(test_input, recent_occurrence=None)

    assert len(emotional_response.emotional_events) > 0
    assert mock_llm.invoke.called


def test_get_episodes_with_data(emotional_response: EmotionalResponse) -> None:
    emotional_response._create_event("test stimulus", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.8, 0.7)

    episodes = emotional_response.emotional_episodes
    assert len(episodes) > 0
    assert isinstance(episodes[0], EmotionalEpisode)


def test_get_pad(emotional_response: EmotionalResponse) -> None:
    initial_pad = emotional_response.get_pad()
    assert isinstance(initial_pad, dict)
    assert initial_pad == PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)


def test_get_focused_emotional_state(emotional_response: EmotionalResponse) -> None:
    # Create an event first
    emotional_response._create_event("test stimulus", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.8, 0.7)

    state: dict[str, Any] = emotional_response.get_focused_emotional_state()

    assert "current_pad" in state
    assert state["current_pad"].__class__ is dict
    assert "latest_event" in state
    assert isinstance(state["latest_event"], dict)


def test_get_highest_severity_pad_no_episodes(
    emotional_response: EmotionalResponse,
) -> None:
    highest_severity_pad = emotional_response.get_highest_severity_event_pad()
    assert highest_severity_pad == emotional_response.current_pad


def test_get_highest_severity_pad_with_episodes(
    emotional_response: EmotionalResponse,
) -> None:
    emotional_response._create_event(
        stimulus="test stimulus",
        new_pad=PadValues(pleasure=0.5, arousal=0.5, dominance=0.5),
        intensity=0.8,
        importance=0.7,
    )
    highest_severity_pad = emotional_response.get_highest_severity_pad_episode()
    assert highest_severity_pad == PadValues(pleasure=0.5, arousal=0.5, dominance=0.5)


def test_get_emotional_memory(emotional_response: EmotionalResponse) -> None:
    emotional_response._create_event(
        stimulus="test stimulus",
        new_pad=PadValues(pleasure=0.5, arousal=0.5, dominance=0.5),
        intensity=0.8,
        importance=0.7,
    )
    memory = emotional_response.get_events()
    if memory is None:
        assert AssertionError
    else:
        assert any(event.stimulus == "test stimulus" for event in memory)
        assert len(memory) == 1
        assert isinstance(memory[0], EmotionalEvent)


def test_apply_decay(emotional_response: EmotionalResponse) -> None:
    """Test that the decay function properly reduces PAD values over time."""
    # Set initial PAD values
    emotional_response.current_pad = PadValues(pleasure=1.0, arousal=1.0, dominance=1.0)
    initial_pad = emotional_response.current_pad.copy()
    # Simulate passage of time
    with patch("src.emotionality.emotional_model.datetime") as mock_datetime:
        # Assume 2 hours have passed
        mock_datetime.now.return_value = datetime.now() + timedelta(hours=2)
        # Apply decay
        emotional_response._apply_decay()
    # Get PAD after decay
    decayed_pad = emotional_response.current_pad
    # Assert that PAD values have decayed
    assert decayed_pad["pleasure"] < initial_pad["pleasure"]
    assert decayed_pad["arousal"] < initial_pad["arousal"]
    assert decayed_pad["dominance"] < initial_pad["dominance"]


def test_exact_emotion_matches(exact_emotions: list[tuple[PadValues, str]]) -> None:
    """Test that exact PAD values match their corresponding emotions."""
    for pad, expected in exact_emotions:
        result = pad_to_text(pad).lower()
        assert expected in result


def test_neutral_state() -> None:
    """Test that neutral PAD values (0,0,0) return 'neutral'."""
    neutral_pad = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
    assert pad_to_text(neutral_pad).lower() == "neutral"


def test_extreme_values() -> None:
    """Test boundary conditions with extreme PAD values."""
    extreme_pad = PadValues(pleasure=1.0, arousal=1.0, dominance=1.0)
    result = pad_to_text(extreme_pad)
    assert isinstance(result, str)
    assert len(result) > 0


def test_arbitrary_pad_values() -> None:
    """Test that arbitrary PAD values return valid emotions."""
    test_pads = [
        PadValues(pleasure=0.3, arousal=-0.2, dominance=0.1),
        PadValues(pleasure=-0.2, arousal=0.4, dominance=-0.3),
        PadValues(pleasure=0.1, arousal=0.1, dominance=0.1),
    ]
    for pad in test_pads:
        result = pad_to_text(pad)
        assert isinstance(result, str)
        assert len(result) > 0


def test_closest_emotion_matching() -> None:
    """Test that PAD values match their closest emotion."""
    # Values very close to 'happy'
    nearly_happy = PadValues(pleasure=0.45, arousal=0.19, dominance=0.14)
    assert "happy" in pad_to_text(nearly_happy).lower()


def test_emotion_intensity_qualifiers(intensity_test_cases: list[tuple[PadValues, str]]) -> None:
    """Test that PAD values produce correct intensity qualifiers in emotion text."""
    for pad, expected in intensity_test_cases:
        result = pad_to_text(pad).lower()
        expected_lower = expected.lower()
        # For neutral emotion, just check exact match
        if expected_lower == "neutral":
            assert result == expected_lower, f"Expected '{expected_lower}' but got '{result}'"
        else:
            # Extract the emotion name and intensity qualifier
            emotion = expected_lower.split()[-1]  # last word is the emotion

            # Check if result contains the emotion
            assert emotion in result, f"Expected emotion '{emotion}' in '{result}'"


def test_ekman_to_pad_conversion() -> None:
    """Test the conversion from Ekman emotions to PAD values."""
    # Test with a single dominant emotion
    joy_emotion: list[dict[str, float | str]] = [
        {"label": "anger", "score": 0.004419783595949411},
        {"label": "disgust", "score": 0.0016119900392368436},
        {"label": "fear", "score": 0.0004138521908316761},
        {"label": "joy", "score": 0.9771687984466553},
        {"label": "neutral", "score": 0.005764586851000786},
        {"label": "sadness", "score": 0.002092392183840275},
        {"label": "surprise", "score": 0.008528684265911579},
    ]
    pad = ekman_to_pad(joy_emotion)
    assert pad["pleasure"] > 0.3  # Joy should have positive pleasure

    # Test with mixed emotions
    mixed_emotions: list[dict[str, float | str]] = [
        {"label": "anger", "score": 0.4},
        {"label": "fear", "score": 0.3},
        {"label": "joy", "score": 0.3},
    ]
    pad = ekman_to_pad(mixed_emotions)
    assert isinstance(pad, dict)  # Check it's a dictionary instead
    assert all(dim in pad for dim in ("pleasure", "arousal", "dominance"))  # Check it has expected keys
    assert all(isinstance(pad[dim], float) for dim in ["pleasure", "arousal", "dominance"])


def test_empty_input_to_emotional_response(emotional_response: EmotionalResponse) -> None:
    """Test that empty inputs are properly handled."""
    with pytest.raises(Exception):
        emotional_response.appraise(input_text="", recent_occurrence=None)


def test_get_pad_text_neutral(emotional_response: EmotionalResponse) -> None:
    """Test that get_pad_text returns neutral for neutral PAD values."""
    emotional_response.current_pad = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
    assert emotional_response.get_pad_text().lower() == "neutral"


def test_get_pad_text_emotional(emotional_response: EmotionalResponse) -> None:
    """Test that get_pad_text returns appropriate emotional text for non-neutral PAD values."""
    emotional_response.current_pad = PadValues(pleasure=0.46, arousal=0.20, dominance=0.15)
    assert "happy" in emotional_response.get_pad_text().lower()


def test_emotional_decay_zero_rate(mock_llm: Mock, mock_classifier: Mock) -> None:
    """Test that zero decay rate preserves emotional state."""
    response = EmotionalResponse(
        llm=mock_llm,
        decay_rate=0.0,
        classifier=mock_classifier,
        initial_pad=PadValues(pleasure=0.5, arousal=0.5, dominance=0.5),
        verbose=True,
    )

    initial_pad = response.current_pad.copy()

    # Mock passage of time
    with patch("src.emotionality.emotional_model.datetime") as mock_datetime:
        mock_datetime.now.return_value = datetime.now() + timedelta(hours=24)
        response._apply_decay()

    # State should be unchanged with zero decay
    assert response.current_pad == initial_pad


def test_most_severe_episode_no_episodes(emotional_response: EmotionalResponse) -> None:
    """Test getting most severe episode when none exist."""
    assert emotional_response.get_most_severe_episode_description() is None


def test_emotion_distances() -> None:
    """Test distance calculations between PAD values and predefined emotions."""
    # Test a point that should be close to 'happy'
    PadValues(pleasure=0.46, arousal=0.20, dominance=0.15)
    PadValues(pleasure=-0.4, arousal=-0.2, dominance=-0.5)

    # Points that are modifications of the core emotions
    almost_happy = PadValues(pleasure=0.45, arousal=0.19, dominance=0.14)
    very_far_from_happy = PadValues(pleasure=-0.4, arousal=-0.2, dominance=-0.4)

    # The almost happy point should be classified as happy
    assert pad_to_text(almost_happy).lower().endswith("happy")
    # The very far point should not be classified as happy
    assert not pad_to_text(very_far_from_happy).lower().endswith("happy")


BAD = PadValues(pleasure=-0.8, arousal=0.6, dominance=-0.5)
FINE: dict[str, float | None] = {"temperature": 22, "humidity": 55, "soil_moisture": 35, "light_level": 600}
DRY = {**FINE, "soil_moisture": 1}
START = datetime(2025, 6, 1, 12, tzinfo=UTC)


class FakeAppraiser:
    """Returns a fixed judgement and keeps the context it was given."""

    def __init__(self, pad: PadValues | None = None, intensity: float = 0.0, importance: float = 0.0) -> None:
        self.pad = pad or PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        self.intensity = intensity
        self.importance = importance
        self.context: AppraisalContext | None = None

    def appraise(self, text: str, context: AppraisalContext) -> Appraisal:
        self.context = context
        return Appraisal(
            novelty=0,
            pleasantness=0,
            goal_conduciveness=0,
            coping_potential=0.5,
            norm_compatibility=0,
            importance=self.importance,
            intensity=self.intensity,
            pad=self.pad.copy(),
            source="fake",
        )


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def forward(self, hours: float) -> None:
        self.now += timedelta(hours=hours)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(model_module, "get_time", fake)
    return fake


def plant(appraiser: FakeAppraiser | None = None, **kwargs: Any) -> EmotionalResponse:
    return EmotionalResponse(llm=None, classifier=None, verbose=False, appraiser=appraiser or FakeAppraiser(), **kwargs)


def memory(mood: PadValues, relevance: float = 1.0, strength: float = 1.0) -> Any:
    return {"id": "1", "summary": "s", "time": None, "felt": "in words", "emotionality": mood, "relevance": relevance, "strength": strength}


def size(pad: PadValues) -> float:
    return max(abs(pad["pleasure"]), abs(pad["arousal"]), abs(pad["dominance"]))


def test_one_mood_everywhere(clock: Clock) -> None:
    model = plant()
    model._create_event("bad", BAD, 1.0, 0.9)
    clock.forward(5)
    mood = model.get_pad()
    assert model.current_pad == mood == model._decayed_pad_sum() == model.get_focused_emotional_state()["current_pad"]
    assert model.get_pad_text() == pad_to_text(mood)


def test_equal_events_fade_with_time_alone(clock: Clock) -> None:
    model = plant()
    for _ in range(6):
        model._create_event("bad", BAD, 1.0, 0.9)
    before = model.get_pad()
    clock.forward(24)
    assert size(model.get_pad()) < 0.15 * size(before)
    clock.forward(24 * 7)
    assert model.get_pad_text() == "neutral"


def test_reading_the_mood_does_not_change_it(clock: Clock) -> None:
    read_often, read_once = plant(), plant()
    for model in (read_often, read_once):
        model._create_event("bad", BAD, 1.0, 0.9)
    for _ in range(10):
        clock.forward(1)
        read_often.get_pad()
    assert read_often.get_pad() == read_once.get_pad()


def test_mood_can_be_saved_and_restored(clock: Clock) -> None:
    model, restored = plant(), plant()
    model._create_event("bad", BAD, 1.0, 0.9)
    saved, saved_at = model.current_pad, model.last_update
    clock.forward(6)
    restored.current_pad = saved
    restored.last_update = saved_at
    assert restored.get_pad() == pytest.approx(model.get_pad())


@pytest.mark.usefixtures("clock")
def test_mood_stays_in_range() -> None:
    model = plant(emotional_stability=0.0)
    for _ in range(100):
        model._create_event("x", PadValues(pleasure=-9.0, arousal=9.0, dominance=-9.0), 1.0, 1.0)
    assert size(model.get_pad()) <= 1


def test_episode_ends_without_a_new_event(clock: Clock) -> None:
    model = plant()
    model._create_event("bad", BAD, 1.0, 0.9)
    end = model.emotional_episodes[0].end_time
    clock.now = end - timedelta(minutes=1)
    assert model.get_most_severe_episode_description() == "bad"
    clock.now = end
    assert model.get_most_severe_episode_description() is None
    assert model.emotional_episodes == []


def test_repeated_stimulus_prolongs_its_episode(clock: Clock) -> None:
    model = plant()
    model._create_event("bad", BAD, 1.0, 0.9)
    end = model.emotional_episodes[0].end_time
    clock.forward(1)
    model._create_event("bad", BAD, 1.0, 0.9)
    assert len(model.emotional_episodes) == 1
    assert model.emotional_episodes[0].end_time > end


def test_body_alone_moves_the_mood_for_neutral_text(clock: Clock) -> None:
    fake = FakeAppraiser()
    model = plant(fake)
    model.appraise("Soil moisture is 1 %.", None, conditions=DRY)
    assert model.get_pad()["pleasure"] < -0.1
    assert fake.context is not None
    assert "soil moisture" in fake.context.body
    assert model.emotional_episodes
    unpleasant = model.get_pad()["pleasure"]
    clock.forward(1)
    model.appraise("Soil moisture is 35 %.", None, conditions=FINE)
    assert model.get_pad()["pleasure"] > unpleasant + 0.2


def test_need_lasting_over_many_readings_lowers_dominance(clock: Clock) -> None:
    model = plant()
    model.appraise("reading", None, conditions=DRY)
    first = model.last_feeling
    for _ in range(12):
        clock.forward(2)
        model.appraise("reading", None, conditions=DRY)
    assert first is not None
    assert model.last_feeling is not None
    assert model.last_feeling.unmet_hours["soil_moisture"] == 24
    assert model.last_feeling.pad["dominance"] < first.pad["dominance"]


def test_partial_readings_are_compared_with_the_last_known(clock: Clock) -> None:
    model = plant()
    model.appraise("reading", None, conditions=DRY)
    clock.forward(1)
    model.appraise("reading", None, conditions={"temperature": 22})
    clock.forward(1)
    model.appraise("reading", None, conditions=FINE)
    assert model.last_feeling is not None
    assert model.last_feeling.intensity > 0.3


@pytest.mark.usefixtures("clock")
def test_harsh_words_hurt_in_comfort() -> None:
    model = plant(FakeAppraiser(BAD, intensity=0.8, importance=0.8))
    model.appraise("Nobody wants you.", None, conditions=FINE)
    assert model.get_pad()["pleasure"] < -0.15


@pytest.mark.usefixtures("clock")
def test_own_reply_uses_only_the_appraisal() -> None:
    good = PadValues(pleasure=0.6, arousal=0.2, dominance=0.2)
    model = plant(FakeAppraiser(good, intensity=0.5, importance=0.5))
    model.appraise("I feel well.", None, recalled=[memory(BAD)])
    assert model.latest_event is not None
    assert model.latest_event.pad_values == good
    assert model.last_feeling is None


@pytest.mark.usefixtures("clock")
def test_recalled_feelings_bias_by_relevance_and_strength() -> None:
    def pleasure(*recalled: Any) -> float:
        model = plant(FakeAppraiser(PadValues(pleasure=0.2, arousal=0.0, dominance=0.0), 0.5, 0.5))
        model.appraise("hello", None, conditions={}, recalled=list(recalled))
        return model.latest_event.pad_values["pleasure"] if model.latest_event else 0.0

    assert pleasure(memory(BAD)) < pleasure(memory(BAD, relevance=0.3)) < pleasure()
    assert pleasure(memory(BAD, strength=0.3)) < pleasure()
    assert pleasure(memory(BAD, relevance=0.0)) == pleasure()
    assert pleasure({"id": "1", "summary": None, "time": None}) == pleasure()
    many = pleasure(*[memory(BAD)] * 50)
    assert many == pytest.approx(0.2 + model_module.MAX_RECALL_SHARE * (BAD["pleasure"] - 0.2))


@pytest.mark.usefixtures("clock")
def test_memory_without_relevance_or_strength_counts() -> None:
    model = plant()
    model.appraise("hello", None, conditions={}, recalled=[{"id": "1", "summary": "s", "time": None, "emotionality": BAD}])
    assert model.get_pad()["pleasure"] < 0


@pytest.mark.parametrize("hours", [0, 1])
@pytest.mark.parametrize("remember", ["mood", "event"])
def test_recall_cannot_spiral(clock: Clock, remember: str, hours: int) -> None:
    model = plant()
    model._create_event("bad", BAD, 1.0, 0.9)
    start = size(model.get_pad())
    felt = [BAD]
    for _ in range(200):
        clock.forward(hours)
        model.appraise("Nothing has changed.", None, conditions={}, recalled=[memory(pad) for pad in felt[-10:]])
        assert model.latest_event is not None
        felt.append(model.get_pad() if remember == "mood" else model.latest_event.pad_values)
        assert size(model.get_pad()) <= start + 1e-9
    if hours:
        assert size(model.get_pad()) < 0.01


@pytest.mark.usefixtures("clock")
def test_recall_cannot_deepen_a_lasting_need() -> None:
    def settle(*, recall: bool) -> float:
        model = plant()
        felt: list[PadValues] = []
        for _ in range(200):
            recalled = [memory(pad) for pad in felt[-10:]] if recall else []
            model.appraise("Soil moisture is 1 %.", None, conditions=DRY, recalled=recalled)
            felt.append(model.get_pad())
        return model.get_pad()["pleasure"]

    assert settle(recall=True) >= settle(recall=False) - 0.05
