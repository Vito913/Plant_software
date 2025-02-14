"""Utility functions for managing emotional state and episodes."""

import json
import math
import re
from datetime import datetime, timedelta
from typing import Any

from langchain_openai import ChatOpenAI
from transformers import Pipeline

from helpers import get_component_logger, get_time
from used_types import (
    EmotionalEpisode,
    EmotionalEvent,
    EmotionalResponseProtocol,
    PadValues,
)

from .emo_helpers import ekman_to_pad, pad_to_text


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
        initial_pad: PadValues = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
        decay_rate: float = 0.05,
        emotional_stability: float = 0.6,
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
        self.logger = get_component_logger("emotional", "model")
        self.current_pad: PadValues = initial_pad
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
        self.episode_importance_threshold: float = max(
            0.0, min(1.0, episode_importance_threshold)
        )

        # Performance metrics
        self.total_appraisals: int = 0
        self.total_episodes: int = 0
        self.last_metrics_log: datetime = self.start_time

        self.logger.info(
            "EmotionalResponse initialized",
            extra={
                "initial_pad": dict(initial_pad),
                "decay_rate": decay_rate,
                "emotional_stability": emotional_stability,
                "max_event": max_event,
                "max_episode_duration": str(max_episode_duration),
                "episode_importance_threshold": episode_importance_threshold,
                "initialization_time": (get_time() - self.start_time).total_seconds(),
            },
        )

    def appraise(self, input_text: str) -> None:
        """Appraises emotional content of input text and updates emotional state.

        Args:
            input_text: Text to analyze for emotional content
        """

        """Appraises emotional content of input text and updates emotional state.
        
        Args:
            input_text: Text to analyze for emotional content
        """

        llm_analysis = self._llm_emotional_analysis(input_text)

        new_pad = llm_analysis["pad_values"]
        intensity = llm_analysis["intensity"]
        importance = llm_analysis["importance"]

        self._create_event(
            stimulus=input_text,
            new_pad=new_pad,
            intensity=intensity,
            importance=importance,
        )

        appraisal_start = get_time()
        self.logger.info(
            "Starting emotional appraisal", extra={"input_length": len(input_text)}
        )

        if not input_text.strip():
            self.logger.warning("Input text is empty or whitespace.")
            return

        llm_analysis = self._llm_emotional_analysis(input_text)
        analysis_time = (get_time() - appraisal_start).total_seconds()

        new_pad = llm_analysis["pad_values"]
        intensity = llm_analysis["intensity"]
        importance = llm_analysis["importance"]

        self._create_event(
            stimulus=input_text,
            new_pad=new_pad,
            intensity=intensity,
            importance=importance,
        )

        self.total_appraisals += 1

        # Log performance metrics every 5 minutes
        current_time = get_time()
        if (current_time - self.last_metrics_log).total_seconds() >= 300:
            uptime = (current_time - self.start_time).total_seconds()
            self.logger.info(
                "Emotional system metrics",
                extra={
                    "uptime_hours": uptime / 3600,
                    "total_appraisals": self.total_appraisals,
                    "appraisals_per_hour": (self.total_appraisals * 3600) / uptime
                    if uptime > 0
                    else 0,
                    "total_episodes": self.total_episodes,
                    "current_episodes": len(self.emotional_episodes),
                    "current_events": len(self.emotional_events),
                    "avg_analysis_time": analysis_time,
                },
            )
            self.last_metrics_log = current_time

        self.logger.debug(
            "Appraisal complete",
            extra={
                "analysis_time": analysis_time,
                "new_pad": dict(new_pad),
                "intensity": intensity,
                "importance": importance,
            },
        )

    def get_current_episode_description(self) -> str | None:
        """Returns description of most severe emotional episode."""
        episode = self._get_most_severe_episode()
        if not episode:
            return None
        return episode.event.stimulus

    def get_last_event(self) -> EmotionalEvent | None:
        """Returns most recent emotional event."""
        return self.latest_event

    def get_events(self) -> list[EmotionalEvent]:
        """Returns list of recent emotional events."""
        return self.emotional_events

    def get_highest_severity_pad_episode(self) -> PadValues:
        """Returns PAD values of current most severe emotional episode."""
        current_episode = self._get_most_severe_episode()
        if current_episode is None:
            self.logger.info("No active episodes found, returning current pad")
            return self.current_pad
        return current_episode.event.pad_values

    def get_highest_severity_pad_event(self) -> PadValues:
        """Returns PAD values of most severe emotional event."""
        highest_pad_values = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        if self.latest_event is None:
            self.logger.info("No active events found, returning current pad")
            return self.current_pad

        for event in self.emotional_events:
            current_sum = (
                abs(event.pad_values["pleasure"])
                + abs(event.pad_values["arousal"])
                + abs(event.pad_values["dominance"])
            )
            highest_sum = (
                abs(highest_pad_values["pleasure"])
                + abs(highest_pad_values["arousal"])
                + abs(highest_pad_values["dominance"])
            )

            if current_sum > highest_sum:
                highest_pad_values = event.pad_values

        return highest_pad_values

    def get_pad_text(self) -> str:
        """Returns text description of current emotional state."""
        return pad_to_text(self.current_pad)

    def get_episode_description(self, episode: EmotionalEpisode) -> str:
        """Returns description of given emotional episode.

        Args:
            episode: Episode to describe
        """
        if episode.event.stimulus:
            return episode.event.stimulus
        return "Neutral"

    def get_pad(self) -> PadValues:
        """Returns current PAD values."""
        return self.current_pad

    def get_focused_emotional_state(self) -> dict[str, Any]:
        """Returns focused view of current emotional state."""
        current_episode = self._get_most_severe_episode()
        latest_event = self.latest_event

        state: dict[str, Any] = {
            "current_pad": {
                "pleasure": self.current_pad["pleasure"],
                "arousal": self.current_pad["arousal"],
                "dominance": self.current_pad["dominance"],
            },
            "current_episode": None,
            "latest_event": None,
        }

        if current_episode:
            state["current_episode"] = {
                "stimulus": current_episode.event.stimulus,
                "severity": current_episode.severity,
                "duration": (get_time() - current_episode.start_time).total_seconds()
                / 60,
            }

        if latest_event:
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
        event_start = get_time()

        if not stimulus:
            self.logger.error("Attempted to create event with empty stimulus")
            raise ValueError("Stimulus cannot be empty")
        if not 0 <= intensity <= 1:
            self.logger.error("Invalid intensity value: %f", intensity)
            raise ValueError("Intensity must be between 0 and 1")
        if not 0 <= importance <= 1:
            self.logger.error("Invalid importance value: %f", importance)
            raise ValueError("Importance must be between 0 and 1")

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

        # Update current PAD values with detailed logging
        pad_changes = {}

        for dimension in ["pleasure", "arousal", "dominance"]:
            old_value = self.current_pad[dimension]
            change = (
                (new_pad[dimension] - old_value)
                * intensity
                * (1 - self.emotional_stability)
            )
            self.current_pad[dimension] += change
            pad_changes[dimension] = {
                "old": old_value,
                "new": self.current_pad[dimension],
                "change": change,
            }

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
            if (current_time - episode.start_time) <= self.max_episode_duration:
                active_episodes.append(episode)
            else:
                expired_episodes.append(episode)

        self.emotional_episodes = active_episodes

        if expired_episodes:
            self.logger.info(
                "Removed expired episodes",
                extra={
                    "removed_count": len(expired_episodes),
                    "remaining_count": len(active_episodes),
                    "expired_durations": [
                        str(current_time - ep.start_time) for ep in expired_episodes
                    ],
                },
            )

        # Update matching episode if exists
        for episode in self.emotional_episodes:
            if episode.event.stimulus == event.stimulus:
                old_severity = episode.severity
                episode.end_time = current_time
                episode.duration = current_time - episode.start_time
                episode.severity = max(
                    episode.severity, event.intensity * event.importance
                )
                self.logger.info(
                    "Updated existing episode",
                    extra={
                        "stimulus": episode.event.stimulus,
                        "old_severity": old_severity,
                        "new_severity": episode.severity,
                        "duration": str(episode.duration),
                        "update_time": (get_time() - update_start).total_seconds(),
                    },
                )
                return

        # Create new episode if important enough
        if event.importance >= self.episode_importance_threshold:
            new_episode = self._create_episode(event, current_time)
            self.emotional_episodes.append(new_episode)
            self.total_episodes += 1

            self.logger.info(
                "Created new emotional episode",
                extra={
                    "stimulus": event.stimulus,
                    "importance": event.importance,
                    "severity": new_episode.severity,
                    "duration": str(new_episode.duration),
                    "total_episodes": self.total_episodes,
                    "active_episodes": len(self.emotional_episodes),
                    "creation_time": (get_time() - update_start).total_seconds(),
                },
            )

    def _create_episode(
        self, event: EmotionalEvent, current_time: datetime
    ) -> EmotionalEpisode:
        """Creates new emotional episode.

        Args:
            event: Triggering emotional event
            current_time: Episode start time

        Returns:
            New emotional episode
        """
        self.logger.info("Creating new episode for important event: %s", event)

        # Calculate episode duration - ensure minimum duration and apply modifiers
        base_duration = self.max_episode_duration.total_seconds()
        stability_factor = (
            1 - self.emotional_stability
        )  # Higher stability = shorter duration
        intensity_factor = (
            event.intensity * event.importance
        )  # Higher intensity = longer duration
        decay_factor = math.exp(-self.decay_rate)  # Higher decay = shorter duration

        # Ensure minimum duration of 1 hour regardless of factors
        min_duration = 3600  # 1 hour in seconds
        duration_seconds = max(
            min_duration,
            base_duration * stability_factor * intensity_factor * decay_factor,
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
        """Applies emotional decay based on time elapsed."""
        current_time = get_time()
        time_delta = (current_time - self.last_update).total_seconds()

        if time_delta > 0:
            # Calculate decay factor based on time passed
            decay_factor = math.exp(-self.decay_rate * time_delta / 3600)

            # Apply decay while ensuring values stay in [-1, 1] range
            for dimension in ["pleasure", "arousal", "dominance"]:
                # Decay toward neutral (0) instead of just multiplying
                self.current_pad[dimension] = self.current_pad[dimension] * decay_factor
                # Ensure value stays in valid range
                self.current_pad[dimension] = max(
                    -1.0, min(1.0, self.current_pad[dimension])
                )

            self.last_update = current_time
            self.logger.debug(
                "Applied emotional decay",
                extra={
                    "time_delta": time_delta,
                    "decay_factor": decay_factor,
                    "new_pad": dict(self.current_pad),
                },
            )

    def _get_most_severe_episode(self) -> EmotionalEpisode | None:
        """Returns most severe active emotional episode."""
        if not self.emotional_episodes:
            return None
        return max(self.emotional_episodes, key=lambda episode: episode.severity)

    def _llm_emotional_analysis(self, input_text: str) -> dict[str, Any]:
        """Analyzes emotional content using LLM and classifier.

        Args:
            input_text: Text to analyze

        Returns:
            Dictionary with emotional analysis results

        Raises:
            InitializationError: If classifier fails
            ValueError: If response format is invalid
        """
        self.logger.info(
            "Starting emotional analysis", extra={"input_text": input_text}
        )
        classifier_result = self.emotion_classifier(input_text)
        if isinstance(classifier_result, list) and classifier_result:
            emo_values = classifier_result[0]
            self.logger.debug(
                f"Classifier results: {emo_values}", extra={"emo_values": emo_values}
            )

            pad_values: PadValues = ekman_to_pad(emo_values)
        else:
            raise ValueError("Unexpected classifier result format")
        self.logger.debug(
            "Classifier results", extra={"classifier_result": classifier_result}
        )

        prompt = f"""
        You are tasked with analyzing the emotional content of the following text:
        "{input_text}"

        This analysis uses the PAD emotional model. The current PAD values are:
        - Pleasure: {pad_values["pleasure"]}
        - Arousal: {pad_values["arousal"]}
        - Dominance: {pad_values["dominance"]}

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
            match = re.search(r"\{.*\}", response_content, re.DOTALL)

            if not match:
                self.logger.error("No valid JSON found in LLM response")
                raise ValueError("No valid JSON object found in response")

            analysis: dict[str, Any] = json.loads(match.group(0))
            analysis["pad_values"] = pad_values

            self.logger.info(
                "Emotional analysis complete", extra={"analysis": analysis}
            )
            return analysis

        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            self.logger.error("Failed to parse LLM response", extra={"error": str(e)})
            return {
                "intensity": 0.2,
                "importance": 0.2,
                "emotional_description": "Neutral",
                "pad_values": pad_values,
            }
