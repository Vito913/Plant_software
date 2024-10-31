import json
import math
import logging
from typing import Any, TypedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from transformers import Pipeline, pipeline
from langchain_openai import ChatOpenAI
from threading import Lock
import re
from custom_errors import InitializationError

logger = logging.getLogger(__name__)


class PadValues(TypedDict):
    pleasure: float
    arousal: float
    dominance: float


@dataclass
class EmotionalEvent:
    stimulus: str
    pad_values: PadValues
    timestamp: datetime
    intensity: float
    importance: float


@dataclass
class EmotionalEpisode:
    event: EmotionalEvent
    start_time: datetime
    end_time: datetime
    duration: timedelta
    severity: float = 0.0

    def __lt__(self, other):
        if not isinstance(other, EmotionalEpisode):
            return NotImplemented
        return self.severity < other.severity


class EmotionalResponse:
    """
    The EmotionalResponse class models the emotional state of an entity over time using the PAD (Pleasure, Arousal, Dominance) emotional model.
    It processes emotional stimuli, updates the emotional state, and manages emotional episodes.

    Methods:
        appraise(input_text: str) -> Dict[str, Any]:
            Appraises the emotional content of the input text and updates the emotional state.

        get_episodes() -> list[EmotionalEpisode]:
            Returns a list of all emotional episodes.

        get_highest_severity_pad() -> PadValues:
            Returns the PAD values of the current most severe emotional episode.

        get_episode_description(episode: EmotionalEpisode) -> str:
            Returns a description of the given emotional episode.

        get_emotional_memory() -> Dict[str, list[EmotionalEvent]]:
            Returns the emotional memory.

        get_pad() -> PadValues:
            Returns the current PAD values.

        get_focused_emotional_state() -> Dict[str, Any]:
            Returns a focused view of the current emotional state, including the current PAD values, the most severe episode, and the latest event.
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        initial_pad: PadValues = {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0},
        decay_rate: float = 0.01,
        emotional_stability: float = 0.3,
        max_episode_duration: timedelta = timedelta(hours=12),
        classifier: Pipeline = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        ),
    ):
        self.current_pad = initial_pad
        self.decay_rate = decay_rate
        self.emotional_stability = emotional_stability
        self.max_episode_duration = max_episode_duration
        self.emotional_events: list[EmotionalEvent] = []
        self.emotional_episodes: list[EmotionalEpisode] = []
        self.active_episodes: dict[str, Any] = {}
        self.emotional_memory: dict[str, list[EmotionalEvent]] = {}
        self.llm = llm
        self.emotion_classifier = classifier
        self.lock = Lock()
        logger.info("EmotionalResponse initialized")

    def reset_emotional_state(self) -> None:
        """Resets the emotional state to the initial PAD values."""
        with self.lock:
            self.current_pad = PadValues(pleasure= 0.0, arousal= 0.0, dominance= 0.0)
            self.emotional_events.clear()
            self.emotional_episodes.clear()
            self.active_episodes.clear()
            self.emotional_memory.clear()
        logger.info("Emotional state has been reset.")

    def _create_event(
        self,
        stimulus: str,
        new_pad: PadValues,
        intensity: float,
        importance: float,
    ):
        if not stimulus:
            raise ValueError("Stimulus cannot be empty")
        if not 0 <= intensity <= 1:
            raise ValueError("Intensity must be between 0 and 1")
        if not 0 <= importance <= 1:
            raise ValueError("Importance must be between 0 and 1")
        logger.debug(
            f"create_event: stimulus={stimulus}, new_pad={new_pad}, intensity={intensity}, importance={importance}"
        )
        self._apply_decay()

        event = EmotionalEvent(
            stimulus=stimulus,
            pad_values=new_pad,
            timestamp=datetime.now(),
            intensity=intensity,
            importance=importance,
        )

        self.emotional_events.append(event)

        # Update current PAD values
        for dimension in self.current_pad:
            change = (new_pad[dimension] - self.current_pad[dimension]) * intensity
            self.current_pad[dimension] += change * (1 - self.emotional_stability)

        # Create or update emotional episode
        self._update_emotional_episodes(event)

        # Update emotional memory
        if stimulus not in self.emotional_memory:
            self.emotional_memory[stimulus] = []
        self.emotional_memory[stimulus].append(event)

        logger.info(f"Emotion updated. Current PAD: {self.current_pad}")

    def _update_emotional_episodes(self, event: EmotionalEvent) -> None:
        with self.lock:
            current_time = datetime.now()
            # Close any episodes that have exceeded the maximum duration
            to_remove = []
            for key, episode in self.active_episodes.items():
                if (current_time - episode.start_time) > self.max_episode_duration:
                    to_remove.append(key)
                    logger.info(f"Closed episode: {episode} at {current_time}")
            for key in to_remove:
                del self.active_episodes[key]
            # Check if the new event belongs to an existing active episode
            stimulus = event.stimulus
            if stimulus in self.active_episodes:
                episode = self.active_episodes[stimulus]
                episode.end_time = current_time
                episode.duration = current_time - episode.start_time
                episode.severity = max(
                    episode.severity, event.intensity * event.importance
                )
                logger.info(f"Updated existing episode: {episode} with event {event}")
                return

            # Check if important event
            if event.importance >= 0.65:
                new_episode = self._create_episode(event, current_time)
                self.active_episodes[stimulus] = new_episode
                self.emotional_episodes.append(new_episode)
                logger.info(f"Created new episode: {new_episode} at {current_time}")

    def _create_episode(
        self, event: EmotionalEvent, current_time: datetime
    ) -> EmotionalEpisode:
        logger.info(f"Creating new episode for important event: {event}")

        # Calculate duration based on emotional stability and decay rate
        duration_seconds = (
            self.max_episode_duration.total_seconds()
            * (1 - self.emotional_stability)
            * math.exp(-self.decay_rate)
        )
        duration = timedelta(seconds=duration_seconds)
        end_time = current_time + duration

        return EmotionalEpisode(
            event=event,
            start_time=current_time,
            end_time=end_time,
            duration=duration,
            severity=event.intensity * event.importance,
        )

    def _apply_decay(self) -> None:
        current_time = datetime.now()
        if self.emotional_events:
            time_since_last_event = (
                current_time - self.emotional_events[-1].timestamp
            ).total_seconds()
            if time_since_last_event > 0:
                decay = math.exp(-self.decay_rate * time_since_last_event)
                for dimension in self.current_pad:
                    self.current_pad[dimension] *= decay
        logger.debug(f"Applied decay. Current PAD: {self.current_pad}")

    def _get_current_episode(self) -> EmotionalEpisode | None:
        if not self.active_episodes:
            return None
        return max(self.active_episodes.values(), key=lambda episode: episode.severity)

    def _llm_emotional_analysis(self, input_text: str) -> dict[str, Any]:
        logger.info(f"Performing LLM emotional analysis on: {input_text}")

        # Use emotion classifier to get initial PAD values
        classifier_result = self.emotion_classifier(input_text)
        if isinstance(classifier_result, list) and classifier_result:
            emo_values = classifier_result[0]
        else:
            raise ValueError("Unexpected classifier result format")
        pad_values = self._ekman_to_pad(emo_values)

        # Define a prompt for the LLM to provide a more detailed analysis
        prompt = f"""
        You are tasked with analyzing the emotional content of the following text:
        "{input_text}"

        This analysis is based on the PAD emotional model (Pleasure, Arousal, Dominance), but these values should not be shown to the user directly. However, they should influence the final emotional description.

        - Pleasure: {pad_values['pleasure']}
        - Arousal: {pad_values['arousal']}
        - Dominance: {pad_values['dominance']}

        Instructions:
        1. Provide a brief emotional description using 1-3 words that best capture the emotional tone of the text.
        2. Use the PAD values to guide your assessment, but do not mention them explicitly to the user.
        3. Return your response **strictly in JSON format without any additional text**.
        4. The JSON should have the following structure:

        {{
            "intensity": <float between 0 and 1>,
            "importance": <float between 0 and 1>,
            "emotional_description": "<your description here, max 3 words>"
        }}
        """
        # Invoke the LLM with the prompt
        try:
            response = self.llm.invoke(prompt)
            if response is None:
                raise InitializationError("LLM","LLM response is None")
            response_content = str(response.content).strip()
            logger.debug(f"LLM response: {response_content}")

            # Preprocess the response to remove extraneous text
            match = re.search(r'\{.*\}', response_content, re.DOTALL)
            if match:
                response_content = match.group(0)
            else:
                raise ValueError("No valid JSON object found in response")

            try:
                analysis = json.loads(response_content)
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON response from LLM: {response_content}")
                raise ValueError("JSON problem, invalid response format")

            return analysis
        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            return {
                "intensity": 0.2,
                "importance": 0.2,
                "emotional_description": "Neutral",
            }

    def _ekman_to_pad(self,emotions: list[dict[str, float]]) -> PadValues:
        emo_mapping = {
            "anger": [-0.51, 0.59, 0.25],
            "disgust": [-0.40, 0.20, 0.10],
            "fear": [-0.64, 0.60, -0.42],
            "joy": [0.46, 0.20, 0.15],
            "sadness": [-0.4, -0.2, -0.5],
            "surprise": [0.30, 0.67, 0.25],
        }

        pad = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        for emotion in emotions:
            label = emotion["label"]
            score = emotion["score"]
            if label in emo_mapping:
                pad["pleasure"] += emo_mapping[label][0] * score
                pad["arousal"] += emo_mapping[label][1] * score
                pad["dominance"] += emo_mapping[label][2] * score
        return pad

    def appraise(self, input_text: str) -> None:
        logger.info("Starting emotional appraisal")
        if not input_text.strip():
            logger.warning("Input text is empty or whitespace.")
            return
        # Perform emotional analysis
        llm_analysis = self._llm_emotional_analysis(input_text)

        # Update the emotional state
        new_pad = llm_analysis["pad_values"]
        intensity = llm_analysis["intensity"]
        importance = llm_analysis["importance"]

        self._create_event(
            stimulus=input_text,
            new_pad=new_pad,
            intensity=intensity,
            importance=importance,
        )

    def serialize_emotional_state(self) -> str:
        """Serializes the emotional state to a JSON string."""
        with self.lock:
            state = {
                "current_pad": self.current_pad,
                "emotional_events": [event.__dict__ for event in self.emotional_events],
                "emotional_episodes": [episode.__dict__ for episode in self.emotional_episodes],
                # ...additional state...
            }
        return json.dumps(state)

    def deserialize_emotional_state(self, state_str: str) -> None:
        """Restores the emotional state from a JSON string."""
        with self.lock:
            state = json.loads(state_str)
            self.current_pad = state["current_pad"]
            self.emotional_events = [EmotionalEvent(**event) for event in state["emotional_events"]]
            self.emotional_episodes = [EmotionalEpisode(**episode) for episode in state["emotional_episodes"]]
            # ...restore additional state...
        logger.info("Emotional state has been restored from serialized data.")

    def get_episodes(self) -> list[EmotionalEpisode]:
        return self.emotional_episodes

    def get_highest_severity_pad(self) -> PadValues:
        current_episode = self._get_current_episode()
        if current_episode is None:
            logger.info("No active episodes found, returning current pad")
            return self.current_pad
        else:
            return current_episode.event.pad_values

    def get_episode_description(self, episode: EmotionalEpisode) -> str:
        if episode.event.stimulus:
            return episode.event.stimulus
        return "Neutral"

    def get_emotional_memory(self) -> dict[str, list[EmotionalEvent]]:
        return self.emotional_memory

    def get_pad(self) -> PadValues:
        return self.current_pad

    def get_focused_emotional_state(self) -> dict[str, Any]:
        current_episode = self._get_current_episode()
        latest_event = self.emotional_events[-1] if self.emotional_events else None

        return {
            "current_pad": self.current_pad,
            "current_episode": {
                "stimulus": current_episode.event.stimulus,
                "severity": current_episode.severity,
                "duration": (
                    datetime.now() - current_episode.start_time
                ).total_seconds()
                / 60,  # in minutes
            }
            if current_episode
            else None,
            "latest_event": {
                "stimulus": latest_event.stimulus,
                "pad_values": latest_event.pad_values,
                "intensity": latest_event.intensity,
                "importance": latest_event.importance,
                "timestamp": latest_event.timestamp.isoformat(),
            }
            if latest_event
            else None,
            
        }