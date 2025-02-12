import logging
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import Mock, patch

import pytest
from langchain_openai import ChatOpenAI
from transformers import Pipeline

from emotionality import EmotionalResponse
from emotionality.emo_helpers import pad_to_text
from used_types import EmotionalEpisode, EmotionalEvent, PadValues


logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)



@pytest.fixture
def mock_llm() -> Mock:
    mock = Mock(spec=ChatOpenAI)
    mock.invoke.return_value = Mock(
        content={"intensity": 0.5, "importance": 0.7, "emotional_description": "Happy"}
    )
    return mock


@pytest.fixture
def mock_classifier() -> Mock:
    mock = Mock(spec=Pipeline)
    mock.return_value = [[
        {"label": "anger", "score": 0.004419783595949411},
        {"label": "disgust", "score": 0.0016119900392368436},
        {"label": "fear", "score": 0.0004138521908316761},
        {"label": "joy", "score": 0.9771687984466553},
        {"label": "neutral", "score": 0.005764586851000786},
        {"label": "sadness", "score": 0.002092392183840275},
        {"label": "surprise", "score": 0.008528684265911579},
    ]]
    return mock


@pytest.fixture
def exact_emotions() -> list[tuple[PadValues, str]]:
    return [
        (PadValues(pleasure=0.46, arousal=0.20, dominance=0.15), "happy"),
        (PadValues(pleasure=-0.51, arousal=0.59, dominance=0.25), "angry"),
        (PadValues(pleasure=0.0, arousal=0.0, dominance=0.0), "neutral")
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
        (PadValues(pleasure=0.1, arousal=0.1, dominance=0.1), "neutral")
    ]


@pytest.fixture
def emotional_response(mock_llm: Mock, mock_classifier: Mock) -> EmotionalResponse:
    return EmotionalResponse(
        llm=mock_llm,
        decay_rate=0.05,
        classifier=mock_classifier,
        initial_pad=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
    )


def test_initialization(emotional_response:EmotionalResponse) -> None:
    assert emotional_response.current_pad == PadValues(
        pleasure=0.0, arousal=0.0, dominance=0.0
    )
    assert emotional_response.emotional_events == []
    assert emotional_response.emotional_episodes == []



def test_create_event_valid_input(emotional_response:EmotionalResponse) -> None:
    stimulus = "test stimulus"
    new_pad = PadValues(pleasure=0.5, arousal=0.5, dominance=0.5)

    emotional_response._create_event(stimulus, new_pad, 0.5, 0.7)

    assert len(emotional_response.emotional_events) == 1
    assert emotional_response.emotional_events[0].stimulus == stimulus


def test_create_event_invalid_input(emotional_response:EmotionalResponse) -> None:
    with pytest.raises(ValueError):
        emotional_response._create_event(
            "", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.5, 0.5
        )

    with pytest.raises(ValueError):
        emotional_response._create_event(
            "test", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 1.5, 0.5
        )


def test_appraise(emotional_response:EmotionalResponse, mock_llm: Mock) -> None:
    test_input = "I am very happy"
    emotional_response.appraise(test_input)

    assert len(emotional_response.emotional_events) > 0
    assert mock_llm.invoke.called




def test_get_episodes_with_data(emotional_response:EmotionalResponse) -> None:
    emotional_response._create_event(
        "test stimulus", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.8, 0.7
    )

    episodes = emotional_response.emotional_episodes
    assert len(episodes) > 0
    assert isinstance(episodes[0], EmotionalEpisode)


def test_get_pad(emotional_response: EmotionalResponse) -> None:
    initial_pad = emotional_response.get_pad()
    assert isinstance(initial_pad, dict)
    assert initial_pad == PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)


def test_get_focused_emotional_state(emotional_response: EmotionalResponse) -> None:
    # Create an event first
    emotional_response._create_event(
        "test stimulus", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.8, 0.7
    )

    state: dict[str, Any] = emotional_response.get_focused_emotional_state()

    assert "current_pad" in state
    assert state["current_pad"].__class__ is dict
    assert "latest_event" in state
    assert isinstance(state["latest_event"], dict)



def test_get_highest_severity_pad_no_episodes(emotional_response: EmotionalResponse) -> None:
    highest_severity_pad = emotional_response.get_highest_severity_pad_event()
    assert highest_severity_pad == emotional_response.current_pad


def test_get_highest_severity_pad_with_episodes(emotional_response: EmotionalResponse) -> None:
    emotional_response._create_event(
        stimulus="test stimulus", new_pad=PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), intensity=0.8, importance=0.7
    )
    highest_severity_pad = emotional_response.get_highest_severity_pad_episode()
    assert highest_severity_pad == PadValues(pleasure=0.5, arousal=0.5, dominance=0.5)


def test_get_episode_description(emotional_response: EmotionalResponse) -> None:
    event = EmotionalEvent(
        stimulus="test stimulus",
        pad_values=PadValues(pleasure=0.5, arousal=0.5, dominance=0.5),
        timestamp=datetime.now(),
        intensity=0.8,
        importance=0.7,
    )
    episode = EmotionalEpisode(
        event=event,
        start_time=datetime.now(),
        end_time=datetime.now() + timedelta(hours=1),
        duration=timedelta(hours=1),
        severity=0.8 * 0.7,
    )
    description = emotional_response.get_episode_description(episode=episode)
    assert description == "test stimulus"


def test_get_emotional_memory(emotional_response: EmotionalResponse) -> None:
    emotional_response._create_event(
        stimulus="test stimulus", new_pad=PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), intensity=0.8, importance=0.7
    )
    memory = emotional_response.get_events()
    if memory is None:
        assert False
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
    with patch('emotionality.emotional_model.datetime') as mock_datetime:
        # Assume 2 hours have passed
        mock_datetime.now.return_value = datetime.now() + timedelta(hours=2)
        # Apply decay
        emotional_response._apply_decay()
    # Get PAD after decay
    decayed_pad = emotional_response.current_pad
    # Assert that PAD values have decayed
    assert decayed_pad['pleasure'] < initial_pad['pleasure']
    assert decayed_pad['arousal'] < initial_pad['arousal']
    assert decayed_pad['dominance'] < initial_pad['dominance']
    
    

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
        PadValues(pleasure=0.1, arousal=0.1, dominance=0.1)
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

