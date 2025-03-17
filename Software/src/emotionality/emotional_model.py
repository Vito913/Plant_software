"""Utility functions for managing emotional state and episodes."""

import json
import math
import re
from datetime import datetime, timedelta
from typing import cast

from langchain_openai import ChatOpenAI
from transformers.pipelines import Pipeline  # type: ignore

from src.errors import AgentRuntimeError
from src.helpers import ekman_to_pad, get_time, pad_to_text
from src.used_types import (
    EmotionalEpisode,
    EmotionalEvent,
    EmotionalResponseProtocol,
    PadValues,
)
from src.utils.logging_config import get_component_logger

type FocusedState = dict[str, object]
type LLMOutputDict = dict[str, str | float | PadValues]


class EmotionalResponse(EmotionalResponseProtocol):
    """Models emotional state over time using PAD (Pleasure, Arousal, Dominance) model.

    Implements EmotionalResponseProtocol to provide emotional analysis and state tracking.

    Attributes:
        current_pad: Current emotional state as PAD values
        decay_rate: Rate at which emotions decay over time
        emotional_stability: How quickly emotional state changes (0-1)
        max_episode_duration: Maximum duration of an emotional episode
        emotional_episodes: List of current emotional episodes
        max_event: Maximum number of emotional events to track
        emotional_events: List of emotional events
        latest_event: Most recent emotional event
        llm: Language model for emotional analysis
        emotion_classifier: Classifier pipeline for emotions
        last_update: Timestamp of last emotional update
        episode_importance_threshold: Minimum importance threshold for creating episodes (0-1)
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        classifier: Pipeline,
        initial_pad: PadValues | None = None,
        decay_rate: float = 0.02,
        emotional_stability: float = 0.7,
        max_event: int = 5,
        max_episode_duration: timedelta = timedelta(hours=12),
        episode_importance_threshold: float = 0.65,
    ) -> None:
        """Initialize EmotionalResponse.

        Args:
            llm: Language model for emotional analysis
            classifier: Emotion classifier pipeline
            initial_pad: Starting PAD values
            decay_rate: Rate of emotional decay
            emotional_stability: Resistance to emotional change (0-1)
            max_event: Maximum events to track
            max_episode_duration: Maximum episode duration
            episode_importance_threshold: Minimum importance threshold for creating episodes (0-1)
        """
        self.start_time = get_time()
        self.logger = get_component_logger("emotional_model")
        self.logger.debug(
            "Initializing EmotionalResponse with decay_rate=%f, stability=%f, max_events=%d, episode_threshold=%f",
            decay_rate,
            emotional_stability,
            max_event,
            episode_importance_threshold,
        )

        if initial_pad is None:
            self.current_pad = self._get_initial_pad()
            self.logger.debug("Using default initial PAD values: %s", self.current_pad)
        else:
            self.current_pad = initial_pad
            self.logger.debug("Using provided initial PAD values: %s", self.current_pad)

        self.decay_rate: float = decay_rate
        self.emotional_stability: float = emotional_stability
        self.max_episode_duration: timedelta = max_episode_duration
        self.emotional_episodes: list[EmotionalEpisode] = []
        self.max_event: int = max_event
        self.emotional_events: list[EmotionalEvent] = []
        self.latest_event: EmotionalEvent | None = None
        self.llm: ChatOpenAI = llm
        self.emotion_classifier: Pipeline = classifier
        self.last_update: datetime = get_time()
        self.episode_importance_threshold: float = max(0.0, min(1.0, episode_importance_threshold))
        self.logger.info("EmotionalResponse initialized with model_name=%s", getattr(llm, "model_name", "unknown"))

    def appraise(self, input_text: str) -> None:
        """Appraises emotional content of input text and updates emotional state.

        Args:
            input_text: Text to analyze for emotional content
        """
        self.logger.info("Starting emotional appraisal")
        self.logger.debug("Appraising text of length %d: %s...", len(input_text), input_text[:50])

        if not input_text.strip():
            self.logger.error("Attempted to appraise empty text")
            msg = "appraisal"
            raise AgentRuntimeError(msg, Exception("Input text is empty"))

        self.logger.debug("Requesting LLM emotional analysis")
        llm_analysis = self._llm_emotional_analysis(input_text)

        new_pad: PadValues = cast("PadValues", llm_analysis["pad_values"])
        self.logger.debug("New PAD values from analysis: P=%f, A=%f, D=%f", new_pad["pleasure"], new_pad["arousal"], new_pad["dominance"])

        intensity: float = cast("float", llm_analysis["intensity"])
        importance: float = cast("float", llm_analysis["importance"])

        self._create_event(
            stimulus=input_text,
            new_pad=new_pad,
            intensity=intensity,
            importance=importance,
        )

        self.logger.debug(
            "Appraisal complete",
            extra={
                "new_pad": new_pad,
                "intensity": intensity,
                "importance": importance,
            },
        )

    def get_most_severe_episode_description(self) -> str | None:
        """Returns description of most severe emotional episode."""
        self.logger.debug("Getting most severe episode description")
        episode = self._get_most_severe_episode()
        if not episode:
            self.logger.debug("No active episodes found")
            return None
        self.logger.debug("Found severe episode: %s (severity: %f)", episode.event.stimulus[:30], episode.severity)
        return episode.event.stimulus

    def get_events(self) -> list[EmotionalEvent]:
        """Returns list of recent emotional events."""
        self.logger.debug("Returning %d emotional events", len(self.emotional_events))
        return self.emotional_events

    def get_highest_severity_pad_episode(self) -> PadValues:
        """Returns PAD values of current most severe emotional episode."""
        current_episode = self._get_most_severe_episode()
        if current_episode is None:
            self.logger.info("No active episodes found, returning current pad")
            return self.current_pad
        self.logger.debug(
            "Returning PAD values from most severe episode: P=%f, A=%f, D=%f",
            current_episode.event.pad_values["pleasure"],
            current_episode.event.pad_values["arousal"],
            current_episode.event.pad_values["dominance"],
        )
        return current_episode.event.pad_values

    def get_highest_severity_event_pad(self) -> PadValues:
        """Returns PAD values of most severe emotional event."""
        highest_pad_values = self._get_initial_pad()
        if self.latest_event is None:
            self.logger.info("No active events found, returning current pad")
            return self.current_pad

        self.logger.debug("Searching for highest severity event among %d events", len(self.emotional_events))
        highest_sum = 0.0
        highest_event = None

        for event in self.emotional_events:
            current_sum = abs(event.pad_values["pleasure"]) + abs(event.pad_values["arousal"]) + abs(event.pad_values["dominance"])

            if current_sum > highest_sum:
                highest_sum = current_sum
                highest_pad_values = event.pad_values
                highest_event = event

        if highest_event:
            self.logger.debug("Highest severity event found: %s, emotional sum: %f", highest_event.stimulus[:30], highest_sum)

        return highest_pad_values

    def get_pad_text(self) -> str:
        """Returns text description of current emotional state."""
        text = pad_to_text(self.current_pad)
        self.logger.debug("Current PAD text description: %s", text)
        return text

    def get_pad(self) -> PadValues:
        """Returns current PAD values."""
        self.logger.debug(
            "Getting current PAD values: P=%f, A=%f, D=%f",
            self.current_pad["pleasure"],
            self.current_pad["arousal"],
            self.current_pad["dominance"],
        )
        return self.current_pad

    def get_focused_emotional_state(self) -> FocusedState:
        """Returns focused view of current emotional state."""
        self.logger.debug("Building focused emotional state")
        current_episode = self._get_most_severe_episode()
        latest_event = self.latest_event

        state: FocusedState = {
            "current_pad": {
                "pleasure": self.current_pad["pleasure"],
                "arousal": self.current_pad["arousal"],
                "dominance": self.current_pad["dominance"],
            },
            "current_episode": None,
            "latest_event": None,
        }

        if current_episode:
            episode_duration = (get_time() - current_episode.start_time).total_seconds() / 60
            self.logger.debug(
                "Including current episode in state: severity=%f, duration=%f minutes",
                current_episode.severity,
                episode_duration,
            )
            state["current_episode"] = {
                "stimulus": current_episode.event.stimulus,
                "severity": current_episode.severity,
                "duration": episode_duration,
            }

        if latest_event:
            self.logger.debug("Including latest event in state from %s", latest_event.timestamp.isoformat())
            state["latest_event"] = {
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

        return state

    def get_highest_severity_event(self) -> EmotionalEvent | None:
        """Returns the most severe emotional event."""
        if not self.emotional_events:
            self.logger.debug("No emotional events to evaluate")
            return None

        highest_event = max(self.emotional_events, key=lambda event: event.intensity * event.importance)
        self.logger.debug(
            "Highest severity event: intensity=%f, importance=%f, combined=%f",
            highest_event.intensity,
            highest_event.importance,
            highest_event.intensity * highest_event.importance,
        )
        return highest_event

    def _create_event(
        self,
        stimulus: str,
        new_pad: PadValues,
        intensity: float,
        importance: float,
    ) -> None:
        """Creates and processes a new emotional event.

        Args:
            stimulus: Event trigger text
            new_pad: New PAD values
            intensity: Event intensity (0-1)
            importance: Event importance (0-1)

        Raises:
            ValueError: If parameters are invalid
        """
        if not 0.0 <= intensity <= 1.0:
            self.logger.error("Invalid intensity value: %f (must be 0-1)", intensity)
            msg = "Intensity must be between 0 and 1"
            raise ValueError(msg)
        if not 0.0 <= importance <= 1.0:
            self.logger.error("Invalid importance value: %f (must be 0-1)", importance)
            msg = "Importance must be between 0 and 1"
            raise ValueError(msg)

        event_start = get_time()

        self.logger.debug(
            "Creating new emotional event",
            extra={
                "stimulus_length": len(stimulus),
                "pad_values": dict(new_pad),
                "intensity": intensity,
                "importance": importance,
            },
        )

        self._apply_decay()

        event = EmotionalEvent(
            stimulus=stimulus,
            pad_values=new_pad,
            timestamp=get_time(),
            intensity=intensity,
            importance=importance,
        )

        self.latest_event = event
        self.emotional_events.append(self.latest_event)
        if len(self.emotional_events) > self.max_event:
            removed_event = self.emotional_events.pop(0)
            self.logger.debug(
                "Removed oldest event from history",
                extra={
                    "event_age": (get_time() - removed_event.timestamp).total_seconds(),
                    "remaining_events": len(self.emotional_events),
                },
            )

        pad_changes = {}

        for dimension in ["pleasure", "arousal", "dominance"]:
            if dimension == "pleasure":
                old_value = self.current_pad["pleasure"]
                change = (new_pad["pleasure"] - old_value) * intensity * (1 - self.emotional_stability)
                self.current_pad["pleasure"] += change
                pad_changes[dimension] = {
                    "old": old_value,
                    "new": self.current_pad["pleasure"],
                    "change": change,
                }
            elif dimension == "arousal":
                old_value = self.current_pad["arousal"]
                change = (new_pad["arousal"] - old_value) * intensity * (1 - self.emotional_stability)
                self.current_pad["arousal"] += change
                pad_changes[dimension] = {
                    "old": old_value,
                    "new": self.current_pad["arousal"],
                    "change": change,
                }
            elif dimension == "dominance":
                old_value = self.current_pad["dominance"]
                change = (new_pad["dominance"] - old_value) * intensity * (1 - self.emotional_stability)
                self.current_pad["dominance"] += change
                pad_changes[dimension] = {
                    "old": old_value,
                    "new": self.current_pad["dominance"],
                    "change": change,
                }

        self.logger.debug(
            "PAD values updated: P=%f, A=%f, D=%f",
            self.current_pad["pleasure"],
            self.current_pad["arousal"],
            self.current_pad["dominance"],
        )

        self._update_emotional_episodes(event)

        self.logger.info(
            "Emotional state updated",
            extra={
                "processing_time": (get_time() - event_start).total_seconds(),
                "pad_changes": pad_changes,
                "change_factors": {
                    "intensity": intensity,
                    "emotional_stability": self.emotional_stability,
                },
            },
        )

    def _update_emotional_episodes(self, event: EmotionalEvent) -> None:
        """Updates emotional episodes based on new event.

        Args:
            event: New emotional event
        """
        update_start = get_time()
        current_time = get_time()

        # Remove expired episodes with logging
        expired_episodes = []
        active_episodes = []

        for episode in self.emotional_episodes:
            episode_age = current_time - episode.start_time
            if episode_age <= self.max_episode_duration:
                active_episodes.append(episode)
                self.logger.debug("Episode still active: age=%s, severity=%f", episode_age, episode.severity)
            else:
                expired_episodes.append(episode)
                self.logger.debug("Episode expired: age=%s, severity=%f", episode_age, episode.severity)

        self.emotional_episodes = active_episodes

        if expired_episodes:
            self.logger.info(
                "Removed expired episodes",
                extra={
                    "removed_count": len(expired_episodes),
                    "remaining_count": len(active_episodes),
                    "expired_durations": [str(current_time - ep.start_time) for ep in expired_episodes],
                },
            )

        # Update matching episode if exists
        matching_episode = None
        for episode in self.emotional_episodes:
            if episode.event.stimulus == event.stimulus:
                matching_episode = episode
                break

        if matching_episode:
            old_severity = matching_episode.severity
            matching_episode.end_time = current_time
            matching_episode.duration = current_time - matching_episode.start_time
            matching_episode.severity = max(matching_episode.severity, event.intensity * event.importance)
            self.logger.info(
                "Updated existing episode",
                extra={
                    "stimulus": matching_episode.event.stimulus[:50],
                    "old_severity": old_severity,
                    "new_severity": matching_episode.severity,
                    "duration": str(matching_episode.duration),
                    "update_time": (get_time() - update_start).total_seconds(),
                },
            )
            return

        # Create new episode if important enough
        if event.importance >= self.episode_importance_threshold:
            self.logger.debug(
                "Event importance %f meets threshold %f, creating new episode",
                event.importance,
                self.episode_importance_threshold,
            )
            new_episode = self._create_episode(event, current_time)
            self.emotional_episodes.append(new_episode)

            self.logger.info(
                "Created new emotional episode",
                extra={
                    "stimulus": event.stimulus[:50],
                    "importance": event.importance,
                    "severity": new_episode.severity,
                    "duration": str(new_episode.duration),
                    "active_episodes": len(self.emotional_episodes),
                },
            )
        else:
            self.logger.debug(
                "Event importance %f below threshold %f, no new episode created",
                event.importance,
                self.episode_importance_threshold,
            )

    def _create_episode(self, event: EmotionalEvent, current_time: datetime) -> EmotionalEpisode:
        """Creates new emotional episode.

        Args:
            event: Triggering emotional event
            current_time: Episode start time

        Returns:
            New emotional episode
        """
        self.logger.info("Creating new episode for important event with importance=%f, intensity=%f", event.importance, event.intensity)

        # Calculate episode duration - ensure minimum duration and apply modifiers
        base_duration = self.max_episode_duration.total_seconds()
        stability_factor = 1 - self.emotional_stability  # Higher stability = shorter duration
        intensity_factor = event.intensity * event.importance  # Higher intensity = longer duration
        decay_factor = math.exp(-self.decay_rate)  # Higher decay = shorter duration

        # Ensure minimum duration of 1 hour regardless of factors
        min_duration = 3600  # 1 hour in seconds
        duration_seconds = max(
            min_duration,
            base_duration * stability_factor * intensity_factor * decay_factor,
        )

        duration = timedelta(seconds=duration_seconds)
        end_time = current_time + duration

        self.logger.debug(
            "Episode duration calculation: %d seconds",
            duration_seconds,
            extra={
                "base_duration": base_duration,
                "stability_factor": stability_factor,
                "intensity_factor": intensity_factor,
                "decay_factor": decay_factor,
                "final_duration": duration_seconds,
            },
        )

        return EmotionalEpisode(
            event=event,
            start_time=current_time,
            end_time=end_time,
            duration=duration,
            severity=event.intensity * event.importance,
        )

    def _apply_decay(self) -> None:
        """Applies emotional decay based on time elapsed."""
        current_time = get_time()
        time_delta = (current_time - self.last_update).total_seconds()
        decay_factor = math.exp(-self.decay_rate * time_delta / 3600)

        # Store old values for logging
        old_pad = {
            "pleasure": self.current_pad["pleasure"],
            "arousal": self.current_pad["arousal"],
            "dominance": self.current_pad["dominance"],
        }

        # Apply decay to current PAD values
        self.current_pad["pleasure"] *= decay_factor
        self.current_pad["arousal"] *= decay_factor
        self.current_pad["dominance"] *= decay_factor

        self.last_update = current_time
        self.logger.debug(
            "Applied emotional decay after %f seconds",
            time_delta,
            extra={
                "decay_factor": decay_factor,
                "old_pad": old_pad,
                "new_pad": dict(self.current_pad),
                "changes": {
                    "pleasure": self.current_pad["pleasure"] - old_pad["pleasure"],
                    "arousal": self.current_pad["arousal"] - old_pad["arousal"],
                    "dominance": self.current_pad["dominance"] - old_pad["dominance"],
                },
            },
        )

    def _get_most_severe_episode(self) -> EmotionalEpisode | None:
        """Returns most severe active emotional episode."""
        if not self.emotional_episodes:
            self.logger.debug("No active emotional episodes")
            return None

        most_severe = max(self.emotional_episodes, key=lambda episode: episode.severity)
        self.logger.debug("Most severe episode: severity=%f, age=%s", most_severe.severity, get_time() - most_severe.start_time)
        return most_severe

    def _llm_emotional_analysis(self, input_text: str) -> dict[str, float | str | PadValues]:
        """Analyzes emotional content using LLM and classifier.

        Args:
            input_text: Text to analyze

        Returns:
            Dictionary with emotional analysis results

        Raises:
            InitializationError: If classifier fails
            ValueError: If response format is invalid
        """
        self.logger.info("Starting emotional analysis")
        self.logger.debug("Input text length: %d characters", len(input_text))

        # Time the classifier execution
        classifier_start = get_time()
        classifier_result = self.emotion_classifier(input_text)
        classifier_time = (get_time() - classifier_start).total_seconds()

        if not classifier_result:
            self.logger.error("Classifier returned no results")
            msg = "Classifier returned no results"
            raise ValueError(msg)

        self.logger.debug("Classifier completed in %f seconds", classifier_time)

        if isinstance(classifier_result, list):
            emo_values = classifier_result[0]
            self.logger.debug("Classifier results: %s", emo_values)
            pad_values: PadValues = ekman_to_pad(emo_values)
            self.logger.debug(
                "Converted to PAD values: P=%f, A=%f, D=%f",
                pad_values["pleasure"],
                pad_values["arousal"],
                pad_values["dominance"],
            )
        else:
            self.logger.error("Unexpected classifier result format: %s", type(classifier_result))
            msg = "Unexpected classifier result format"
            raise TypeError(msg)

        # Create prompt with truncated input if very long
        max_input_len = 1000
        truncated_input = input_text[:max_input_len]
        if len(input_text) > max_input_len:
            self.logger.debug("Input text truncated from %d to %d characters for LLM analysis", len(input_text), len(truncated_input))
            truncated_input += "... (text truncated)"

        prompt = f"""
        You are tasked with analyzing the emotional content of the following text:
        "{truncated_input}"

        For the emotionality you will be given PAD values that come from the text of the current event.
        The current PAD values are:

        - Pleasure: {pad_values["pleasure"]}
        - Arousal: {pad_values["arousal"]}
        - Dominance: {pad_values["dominance"]}

        Analyze the text and return a JSON response that includes:
        1. An intensity value between 0 and 1 - based on how intense the emotions are
        2. An importance value between 0 and 1 - based on how important the event is to you
        3. A brief emotional description (1-3 words)

        Return strictly in this JSON format:
        {{
            "intensity": <float>,
            "importance": <float>,
            "emotional_description": "Max 3 words",
        }}
        """

        llm_start = get_time()
        self.logger.debug("Sending prompt to LLM, length: %d characters", len(prompt))

        try:
            response = self.llm.invoke(prompt)
            llm_time = (get_time() - llm_start).total_seconds()
            self.logger.debug("LLM response received in %f seconds", llm_time)

            response_content = str(response.content).strip()
            self.logger.debug("Raw LLM response: %s", response_content[:200])

            match = re.search(r"\{.*\}", response_content, re.DOTALL)

            if not match:
                self.logger.error("No valid JSON object found in LLM response")
                msg = "No valid JSON object found in response"
                raise ValueError(msg)

            json_str = match.group(0)
            self.logger.debug("Extracted JSON: %s", json_str)

            analysis: LLMOutputDict = json.loads(json_str)
            analysis["pad_values"] = pad_values

            self.logger.info(
                "Emotional analysis complete in %f seconds",
                (get_time() - classifier_start).total_seconds(),
                extra={
                    "intensity": analysis.get("intensity"),
                    "importance": analysis.get("importance"),
                    "description": analysis.get("emotional_description"),
                },
            )

        except (json.JSONDecodeError, AttributeError, ValueError):
            self.logger.exception("Failed to parse LLM response")
            self.logger.warning("Using fallback emotional values due to parsing error")
            return {
                "intensity": 0.2,
                "importance": 0.2,
                "emotional_description": "Neutral",
                "pad_values": pad_values,
            }
        else:
            return analysis

    def _get_initial_pad(self) -> PadValues:
        """Returns initial PAD values."""
        initial = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        self.logger.debug("Using neutral initial PAD values: P=0, A=0, D=0")
        return initial
