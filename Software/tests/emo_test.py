import logging
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import Mock, patch

import pytest
from langchain_openai import ChatOpenAI
from transformers import Pipeline

from agent.emotional_model import EmotionalResponse
from agent.agent_types.agent_types import EmotionalEpisode, EmotionalEvent, PadValues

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
    assert emotional_response.emotional_memory == {}



def test_create_event_valid_input(emotional_response:EmotionalResponse) -> None:
    stimulus = "test stimulus"
    new_pad = PadValues(pleasure=0.5, arousal=0.5, dominance=0.5)

    emotional_response._create_event(stimulus, new_pad, 0.5, 0.7)

    assert len(emotional_response.emotional_events) == 1
    assert emotional_response.emotional_events[0].stimulus == stimulus
    assert stimulus in emotional_response.emotional_memory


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


def test_get_episodes_empty(emotional_response:EmotionalResponse) -> None:
    assert emotional_response.get_episodes() == []


def test_get_episodes_with_data(emotional_response:EmotionalResponse) -> None:
    emotional_response._create_event(
        "test stimulus", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.8, 0.7
    )

    episodes = emotional_response.get_episodes()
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
    highest_severity_pad = emotional_response.get_highest_severity_pad()
    assert highest_severity_pad == emotional_response.current_pad


def test_get_highest_severity_pad_with_episodes(emotional_response: EmotionalResponse) -> None:
    emotional_response._create_event(
        stimulus="test stimulus", new_pad=PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), intensity=0.8, importance=0.7
    )
    highest_severity_pad = emotional_response.get_highest_severity_pad()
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
    memory = emotional_response.get_emotional_memory()
    assert "test stimulus" in memory
    assert len(memory["test stimulus"]) == 1
    assert isinstance(memory["test stimulus"][0], EmotionalEvent)


def test_apply_decay(emotional_response: EmotionalResponse) -> None:
    """Test that the decay function properly reduces PAD values over time."""
    # Set initial PAD values
    emotional_response.current_pad = PadValues(pleasure=1.0, arousal=1.0, dominance=1.0)
    initial_pad = emotional_response.current_pad.copy()
    # Simulate passage of time
    with patch('agent.emotional_model.datetime') as mock_datetime:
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