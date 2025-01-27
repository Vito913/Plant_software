"""Utility functions for managing emotional state and episodes."""

import json
import logging
import math
import re
from datetime import datetime, timedelta
from typing import Any

from langchain_openai import ChatOpenAI
from transformers import Pipeline

from errors import InitializationError
from .agent_helpers import ekman_to_pad, pad_to_text
from used_types import PadValues, EmotionalEpisode, EmotionalEvent


class EmotionalResponse:
    """
    The EmotionalResponse class models the emotional state of an entity over time using the PAD (Pleasure, Arousal, Dominance) emotional model.
    It processes emotional stimuli, updates the emotional state, and manages emotional episodes.
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        classifier: Pipeline, 
        initial_pad: PadValues = PadValues(pleasure=0.0,arousal=0.0,dominance=0.0),
        decay_rate: float = 0.05,
        emotional_stability: float = 0.6,
        max_event: int = 5,
        max_episode_duration: timedelta = timedelta(hours=12),
    ):
        
        self.logger = logging.getLogger(__name__) # logging
        self.current_pad = initial_pad # used to store the current emotional state
        self.decay_rate = decay_rate # decay rate used to help updating the emotional state
        self.emotional_stability = emotional_stability # used to determine how quickly the emotional state changes
        self.max_episode_duration = max_episode_duration # maximum duration of an emotional episode
        self.emotional_episodes: list[EmotionalEpisode] = [] # used to current emotional episodes
        self.max_event = max_event # used to store the maximum number of episodes

        self.emotional_events: list[EmotionalEvent] = [] # used to store the emotional events
        self.latest_event: EmotionalEvent | None = None # used to store the latest emotional event
        self.llm = llm # used to store the language model
        self.emotion_classifier = classifier # used to store initialized emotion classifier
        self.last_update = datetime.now() # used to store the last update time

        self.logger.info("EmotionalResponse initialized")


    def appraise(self, input_text: str) -> None:
        """Appraises the emotional content of the input text and updates the emotional state."""
        self.logger.info("Starting emotional appraisal")
        if not input_text.strip():
            self.logger.warning("Input text is empty or whitespace.")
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


    def get_current_episode_description(self) -> str | None:
        """Returns the most severe emotional episode."""
        episode =  self._get_most_severe_episode()
        if not episode:
            return None
        else:
            return episode.event.stimulus
        
    def get_last_event(self) -> EmotionalEvent | None:
        """Returns the last emotional event."""
        return self.latest_event

    def get_events(self) -> list[EmotionalEvent]:
        """Returns the most recent emotional events."""
        return self.emotional_events
    
    def get_highest_severity_pad_episode(self) -> PadValues:
        """Returns the PAD values of the current most severe emotional episode."""
        current_episode = self._get_most_severe_episode()
        if current_episode is None:
            self.logger.info("No active episodes found, returning current pad")
            return self.current_pad
        else:
            return current_episode.event.pad_values

    def get_highest_severity_pad_event(self) -> PadValues:
        """Returns the PAD values of the current most severe emotional event."""
        highest_pad_values = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        if self.latest_event is None:
            self.logger.info("No active events found, returning current pad")
            return self.current_pad
        for event in self.emotional_events:
            if abs(event.pad_values["pleasure"]) + abs(event.pad_values["arousal"]) + abs(event.pad_values["dominance"]) > abs(highest_pad_values["pleasure"]) + abs(highest_pad_values["arousal"]) + abs(highest_pad_values["dominance"]):
                highest_pad_values = event.pad_values
        return highest_pad_values
    
    def get_pad_text(self) -> str:
        """Returns a text description of the current emotional state."""
        return pad_to_text(self.current_pad)

    def get_episode_description(self, episode: EmotionalEpisode) -> str:
        """Returns a description of the given emotional episode."""
        if episode.event.stimulus:
            return episode.event.stimulus
        return "Neutral"


    def get_pad(self) -> PadValues:
        """Get the current PAD values"""
        return self.current_pad


    def get_focused_emotional_state(self) -> dict[str, Any]:
        """Gets a focused view of the current emotional state."""
        current_episode = self._get_most_severe_episode()
        latest_event = self.latest_event

        return {
            "current_pad": {
                "pleasure": self.current_pad["pleasure"],
                "arousal": self.current_pad["arousal"],
                "dominance": self.current_pad["dominance"],
            },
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
                "pad_values": {
                    "pleasure": latest_event.pad_values["pleasure"],
                    "arousal": latest_event.pad_values["arousal"],
                    "dominance": latest_event.pad_values["dominance"],
                },
                "intensity": latest_event.intensity,
                "importance": latest_event.importance,
                "timestamp": latest_event.timestamp.isoformat(),
            }
            if latest_event
            else None,
        }


    def _create_event(
        self,
        stimulus: str,
        new_pad: PadValues,
        intensity: float,
        importance: float,
    ) -> None:
        if not stimulus:
            raise ValueError("Stimulus cannot be empty")
        if not 0 <= intensity <= 1:
            raise ValueError("Intensity must be between 0 and 1")
        if not 0 <= importance <= 1:
            raise ValueError("Importance must be between 0 and 1")
        self.logger.debug(
            "create_event: stimulus=%s, new_pad=%s, intensity=%s, importance=%s",
            stimulus, new_pad, intensity, importance
        )
        self._apply_decay()

        event = EmotionalEvent(
            stimulus=stimulus,
            pad_values=new_pad,
            timestamp=datetime.now(),
            intensity=intensity,
            importance=importance,
        )

        self.latest_event = event
        self.emotional_events.append(self.latest_event)
        if len(self.emotional_events) > self.max_event:
            self.emotional_events.pop()
        
        # Update current PAD values
        self.current_pad["pleasure"] += (new_pad["pleasure"] - self.current_pad["pleasure"]) * intensity * (1 - self.emotional_stability)
        self.current_pad["arousal"] += (new_pad["arousal"] - self.current_pad["arousal"]) * intensity * (1 - self.emotional_stability)
        self.current_pad["dominance"] += (new_pad["dominance"] - self.current_pad["dominance"]) * intensity * (1 - self.emotional_stability)
        # Create or update emotional episode
        self._update_emotional_episodes(event)

        self.logger.info("Emotion updated. Current PAD: %s", self.current_pad)

    def _update_emotional_episodes(self, event: EmotionalEvent) -> None:

        current_time = datetime.now()
        # Close any episodes that have exceeded the maximum duration
        self.emotional_episodes = [
            episode
            for episode in self.emotional_episodes
            if (current_time - episode.start_time) <= self.max_episode_duration
        ]
        # Check if the new event belongs to an existing active episode
        stimulus = event.stimulus
        for episode in self.emotional_episodes:
            if episode.event.stimulus == stimulus:
                episode.end_time = current_time
                episode.duration = current_time - episode.start_time
                episode.severity = max(
                    episode.severity, event.intensity * event.importance
                )
                self.logger.info("Updated episode: %s with event %s", episode, event)
                return

        # Check if important event
        if event.importance >= 0.65:
            new_episode = self._create_episode(event, current_time)
            self.emotional_episodes.append(new_episode)

    def _create_episode(
        self, event: EmotionalEvent, current_time: datetime
    ) -> EmotionalEpisode:
        self.logger.info("Creating new episode for important event: %s", event)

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

        # Calculate time since last update
        time_delta = (current_time - self.last_update).total_seconds()

        # Apply decay if any time has passed
        if time_delta > 0:
            decay_factor = math.exp(-self.decay_rate * time_delta / 3600)
            self.current_pad["pleasure"] *= decay_factor
            self.current_pad["arousal"] *= decay_factor
            self.current_pad["dominance"] *= decay_factor
        # Update timestamp
        self.last_update = current_time
        
        self.logger.debug("Applied decay. Current PAD: %s", self.current_pad)

    def _get_most_severe_episode(self) -> EmotionalEpisode | None:
        return max(self.emotional_episodes, key=lambda episode: episode.severity)




    def _llm_emotional_analysis(self, input_text: str) -> dict[str, Any]:
        self.logger.info("Performing LLM emotional analysis on: %s", input_text)

        # Use emotion classifier to get initial PAD values
        classifier_result = self.emotion_classifier(input_text)
        self.logger.debug("Classifier result: %s", classifier_result)
        if classifier_result is None:
            raise InitializationError("LLM","Classifier result is None")
        if isinstance(classifier_result, list) and len(classifier_result) == 1:
            pad_values: PadValues = ekman_to_pad(classifier_result[0])
        else:
            raise ValueError("Unexpected classifier result format")
        # Define a prompt for the LLM to provide a more detailed analysis
        prompt = f"""
        You are tasked with analyzing the emotional content of the following text:
        "{input_text}"

        This analysis uses the PAD emotional model. The current PAD values are:
        - Pleasure: {pad_values['pleasure']}
        - Arousal: {pad_values['arousal']}
        - Dominance: {pad_values['dominance']}

        Analyze the text and return a JSON response that includes:
        1. A brief emotional description (1-3 words)
        2. An intensity value between 0 and 1
        3. An importance value between 0 and 1

        Return strictly in this JSON format:
        {{
            "intensity": <float>,
            "importance": <float>,
            "emotional_description": "Max 3 words",

        }}
        """

        try:
            response = self.llm.invoke(prompt)

            response_content = str(response.content).strip()
            match = re.search(r'\{.*\}', response_content, re.DOTALL)
            if not match:
                raise ValueError("No valid JSON object found in response")

            analysis:dict[str,Any] = json.loads(match.group(0))

            # Ensure pad_values are present
            if "pad_values" not in analysis:
                analysis["pad_values"] = pad_values

            return analysis

        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            self.logger.error("Failed to parse LLM response: %s", e)
            return {
                "intensity": 0.2,
                "importance": 0.2,
                "emotional_description": "Neutral",
                "pad_values": pad_values
            }

