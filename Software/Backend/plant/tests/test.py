import pytest
from unittest.mock import Mock, patch
from datetime import datetime, timedelta
from transformers import Pipeline
from langchain_openai import ChatOpenAI
from agent.emotional_model import EmotionalResponse
from agent.types import PadValues, EmotionalEpisode


@pytest.fixture
def mock_llm():
    mock = Mock(spec=ChatOpenAI)
    mock.invoke.return_value = Mock(
        content={"intensity": 0.5, "importance": 0.7, "emotional_description": "Happy"}
    )
    return mock


@pytest.fixture
def mock_classifier():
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
def emotional_response(mock_llm, mock_classifier):
    return EmotionalResponse(
        llm=mock_llm,
        decay_rate=0.1,
        classifier=mock_classifier,
        initial_pad=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
    )


def test_initialization(emotional_response:EmotionalResponse):
    assert emotional_response.current_pad == PadValues(
        pleasure=0.0, arousal=0.0, dominance=0.0
    )
    assert emotional_response.emotional_events == []
    assert emotional_response.emotional_episodes == []
    assert emotional_response.emotional_memory == {}



def test_create_event_valid_input(emotional_response:EmotionalResponse):
    stimulus = "test stimulus"
    new_pad = PadValues(pleasure=0.5, arousal=0.5, dominance=0.5)

    emotional_response._create_event(stimulus, new_pad, 0.5, 0.7)

    assert len(emotional_response.emotional_events) == 1
    assert emotional_response.emotional_events[0].stimulus == stimulus
    assert stimulus in emotional_response.emotional_memory


def test_create_event_invalid_input(emotional_response:EmotionalResponse):
    with pytest.raises(ValueError):
        emotional_response._create_event(
            "", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.5, 0.5
        )

    with pytest.raises(ValueError):
        emotional_response._create_event(
            "test", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 1.5, 0.5
        )


def test_appraise(emotional_response:EmotionalResponse, mock_llm):
    test_input = "I am very happy"
    emotional_response.appraise(test_input)

    assert len(emotional_response.emotional_events) > 0
    assert mock_llm.invoke.called


def test_get_episodes_empty(emotional_response:EmotionalResponse):
    assert emotional_response.get_episodes() == []


def test_get_episodes_with_data(emotional_response:EmotionalResponse):
    emotional_response._create_event(
        "test stimulus", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.8, 0.7
    )

    episodes = emotional_response.get_episodes()
    assert len(episodes) > 0
    assert isinstance(episodes[0], EmotionalEpisode)


def test_get_pad(emotional_response):
    initial_pad = emotional_response.get_pad()
    assert isinstance(initial_pad, dict)
    assert initial_pad == PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)


def test_get_focused_emotional_state(emotional_response):
    # Create an event first
    emotional_response._create_event(
        "test stimulus", PadValues(pleasure=0.5, arousal=0.5, dominance=0.5), 0.8, 0.7
    )

    state = emotional_response.get_focused_emotional_state()

    assert "current_pad" in state
    assert state["current_pad"].__class__ is dict
    assert "latest_event" in state
    assert isinstance(state["latest_event"], dict)


def test_decay_over_time(emotional_response:EmotionalResponse):
    # Create initial event
    emotional_response._create_event(
        "test stimulus", PadValues(pleasure=.5, arousal=.5, dominance=.5), 1.0, 1.0
    )

    initial_pad = emotional_response.get_pad()

    # Force decay by creating a new event after artificial delay
    with patch("datetime.datetime") as mock_datetime:
        mock_datetime.now.return_value = datetime.now() + timedelta(hours=1)
        emotional_response._apply_decay()

    final_pad = emotional_response.get_pad()

    # Verify decay occurred
    assert final_pad["pleasure"] < initial_pad["pleasure"]
    assert final_pad["arousal"] < initial_pad["arousal"]
    assert final_pad["dominance"] < initial_pad["dominance"]

# def test_decay_over_time_detailed(emotional_response: EmotionalResponse):
#     # Initial setup - create an emotional event
#     initial_pad = PadValues(pleasure=0.8, arousal=0.7, dominance=0.6)
#     emotional_response._create_event(
#         "test stimulus", initial_pad, 1.0, 1.0
#     )
    
#     # Capture initial state
#     start_pad = emotional_response.get_pad()
#     print(f"\nInitial PAD values: {start_pad}")  # Debug print
    
#     # Add a breakpoint to inspect initial state
#     breakpoint()
    
#     # Simulate time passage (1 hour)
#     with patch("datetime.datetime") as mock_datetime:
#         future_time = datetime.now() + timedelta(hours=1)
#         mock_datetime.now.return_value = future_time
        
#         # Add another breakpoint before decay
#         breakpoint()
        
#         emotional_response._apply_decay()
        
#         # Add breakpoint after decay
#         breakpoint()
        
#         decayed_pad = emotional_response.get_pad()
#         print(f"Decayed PAD values: {decayed_pad}")  # Debug print
        
#         # Verify decay for each dimension
#         assert decayed_pad["pleasure"] < start_pad["pleasure"], \
#             f"Pleasure should decay: {start_pad['pleasure']} -> {decayed_pad['pleasure']}"
#         assert decayed_pad["arousal"] < start_pad["arousal"], \
#             f"Arousal should decay: {start_pad['arousal']} -> {decayed_pad['arousal']}"
#         assert decayed_pad["dominance"] < start_pad["dominance"], \
#             f"Dominance should decay: {start_pad['dominance']} -> {decayed_pad['dominance']}"

# def test_decay_multiple_intervals(emotional_response: EmotionalResponse):
#     # Set initial state
#     initial_pad = PadValues(pleasure=1.0, arousal=1.0, dominance=1.0)
#     emotional_response._create_event(
#         "test stimulus", initial_pad, 1.0, 1.0
#     )
    
#     breakpoint()
    
#     time_intervals = [1, 2, 4, 8]  # Hours
#     pad_values = []
    
#     # Simulate decay over multiple time intervals
#     for hours in time_intervals:
#         with patch("datetime.datetime") as mock_datetime:
#             mock_datetime.now.return_value = datetime.now() + timedelta(hours=hours)
#             emotional_response._apply_decay()
#             pad_values.append(emotional_response.get_pad())
#             print(f"\nPAD values after {hours} hours: {pad_values[-1]}")  # Debug print
    
#     # Verify decay is progressive
#     for i in range(1, len(pad_values)):
#         assert pad_values[i]["pleasure"] < pad_values[i-1]["pleasure"], \
#             "Pleasure should continuously decay"
#         assert pad_values[i]["arousal"] < pad_values[i-1]["arousal"], \
#             "Arousal should continuously decay"
#         assert pad_values[i]["dominance"] < pad_values[i-1]["dominance"], \
#             "Dominance should continuously decay"