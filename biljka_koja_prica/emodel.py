from datetime import datetime, timedelta
import json
import math
import re
from typing import Any, Union, Optional, Dict, List
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
import logging

import requests

from agent_types import EmotionalEpisode, EmotionalEvent, PadValues


class EmotionalModel:
    def __init__(
        self,
        llm: ChatOpenAI,
        initial_pad: PadValues = PadValues(0.0, 0.0, 0.0),
        decay_rate: float = 0.05,
        emotional_stability: float = 0.6,
        max_episode_duration: timedelta = timedelta(hours=2),
        api_token: str = "",
        
    ) -> None:
        self.llm = llm

        self.current_pad = initial_pad
        self.decay_rate = decay_rate
        self.emotional_stability = emotional_stability
        self.max_episode_duration = max_episode_duration
        self.emotional_episodes: List[EmotionalEpisode] = []
        self.latest_event: Optional[EmotionalEvent] = None
        self.llm = llm
        self.api_token = api_token
        self.last_update = datetime.now()
        self.logger = logging.getLogger(__name__)
        self.logger.info("EmotionalResponse initialized")
        self.api_url = "https://api-inference.huggingface.co/models/j-hartmann/emotion-english-distilroberta-base"

    def appraise(self, last_two_messages: List[BaseMessage]) -> None:
        """Appraises the emotional content of the input text and updates the emotional state."""
        self.logger.info("Starting emotional appraisal")
        # Extract text

        ai_response = last_two_messages[-1]
        user_response = last_two_messages[-2]
        input_text = """AI: {ai_messages}
                        Human: {user_messages}""".format(
            ai_messages=ai_response.content, user_messages=user_response.content
        )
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

    def get_episodes(self) -> List[EmotionalEpisode]:
        return self.emotional_episodes

    def get_pad(self) -> PadValues:
        return self.current_pad

    def get_highest_severity_pad(self) -> PadValues:
        """Returns the PAD values of the current most severe emotional episode."""
        current_episode = self._get_current_episode()
        if current_episode is None:
            self.logger.info("No active episodes found, returning current pad")
            return self.current_pad
        else:
            return current_episode.event.pad_values

    def get_focused_emotional_state(self) -> Dict[str, Any]:
        """Gets a focused view of the current emotional state."""
        current_episode = self._get_current_episode()
        latest_event = self.latest_event

        return {
            "current_pad": {
                "pleasure": self.current_pad.pleasure,
                "arousal": self.current_pad.arousal,
                "dominance": self.current_pad.dominance,
            },
            "current_episode": (
                {
                    "stimulus": current_episode.event.stimulus,
                    "severity": current_episode.severity,
                    "duration": str(
                        (datetime.now() - current_episode.start_time).total_seconds()
                        / 60,
                    )
                    + " minutes",
                }
                if current_episode
                else None
            ),
            "latest_event": (
                {
                    "stimulus": latest_event.stimulus,
                    "pad_values": {
                        "pleasure": latest_event.pad_values.pleasure,
                        "arousal": latest_event.pad_values.arousal,
                        "dominance": latest_event.pad_values.dominance,
                    },
                    "intensity": latest_event.intensity,
                    "importance": latest_event.importance,
                    "timestamp": latest_event.timestamp.isoformat(),
                }
                if latest_event
                else None
            ),
        }

    def _get_current_episode(self) -> Optional[EmotionalEpisode]:
        if not self.emotional_episodes:
            return None
        return max(self.emotional_episodes, key=lambda episode: episode.severity)

    def _emotion_classifier(
        self, input_text: str
    ) -> List[List[Dict[str, Union[float, str]]]]:
        headers = {"Authorization": f"Bearer {self.api_token}"}
        payload = {"inputs": input_text}

        response = requests.post(self.api_url, headers=headers, json=payload)
        if response.status_code == 200:
            return response.json()
        else:
            self.logger.error(
                f"API request failed with status code {response.status_code}"
            )
            return []

    def _llm_emotional_analysis(self, input_text: str) -> Dict[str, Any]:
        self.logger.info("Performing LLM emotional analysis on: %s", input_text)
        classifier_result = self._emotion_classifier(input_text)
        if not classifier_result:
            raise ValueError("Failed to classify emotions using the API")

        pad_values: PadValues = self._ekman_to_pad(classifier_result)
        # Define a prompt for the LLM to provide a more detailed analysis
        prompt = f"""
        You are tasked with analyzing the emotional content of the following text:
        "{input_text}"

        You also need to take in account your feelings.
        Currently you are feeling this much of each one of these :
        - Pleasure: {pad_values.pleasure}
        - Arousal: {pad_values.arousal}
        - Dominance: {pad_values.dominance}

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

            if response is None:
                raise ValueError("LLM response is None")

            response_content = str(response.content).strip()
            match = re.search(r"\{.*\}", response_content, re.DOTALL)
            if not match:
                raise ValueError("No valid JSON object found in response")

            analysis: Dict[str, Any] = json.loads(match.group(0))

            # Validate required fields and their types
            required_fields = {
                "intensity": float,
                "importance": float,
                "emotional_description": str,
            }

            for field, expected_type in required_fields.items():
                if field not in analysis:
                    raise ValueError(f"Missing required field: {field}")
                if not isinstance(analysis[field], expected_type):
                    analysis[field] = expected_type(analysis[field])

            # Ensure values are within valid ranges
            analysis["intensity"] = max(0.0, min(1.0, float(analysis["intensity"])))
            analysis["importance"] = max(0.0, min(1.0, float(analysis["importance"])))
            analysis["emotional_description"] = str(analysis["emotional_description"])[:50]
            analysis["pad_values"] = pad_values

            return analysis

        except Exception as e:
            self.logger.error("Failed to process LLM response: %s", e)
            return {
                "intensity": 0.2,
                "importance": 0.2,
                "emotional_description": "Neutral",
                "pad_values": pad_values,
            }

    def perform_emotional_analysis(self, text):
        """Perform emotional analysis on text using HuggingFace API"""
        self.logger.info(f"Performing LLM emotional analysis on: {text}")
        try:
            response = requests.post(
                self.api_url,
                headers={"Authorization": f"Bearer {self.api_token}"},
                json={"inputs": text},
                timeout=10  # Add timeout
            )
            
            if response.status_code == 503:
                self.logger.warning("API temporarily unavailable, using neutral fallback emotions")
                return self.get_fallback_emotions()
            
            response.raise_for_status()
            emotions = response.json()
            return emotions[0]  # Return first result
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"API request failed: {str(e)}")
            return self.get_fallback_emotions()
    
    def get_fallback_emotions(self):
        """Return neutral fallback emotions when API fails"""
        return [
            {'label': 'neutral', 'score': 0.8},
            {'label': 'joy', 'score': 0.1},
            {'label': 'sadness', 'score': 0.1}
        ]

    def _apply_decay(self) -> None:
        current_time = datetime.now()

        # Calculate time since last update
        time_delta = (current_time - self.last_update).total_seconds()

        # Apply decay if any time has passed
        if time_delta > 0:
            decay_factor = math.exp(-self.decay_rate * time_delta / 3600)
            self.current_pad.pleasure *= decay_factor
            self.current_pad.arousal *= decay_factor
            self.current_pad.dominance *= decay_factor
        # Update timestamp
        self.last_update = current_time

        self.logger.debug("Applied decay. Current PAD: %s", self.current_pad)

    def _ekman_to_pad(self, emotions: List[List[Dict[str, Union[float, str]]]]) -> PadValues:
        emo_mapping = {
            "anger": (-0.51, 0.59, 0.25),
            "disgust": (-0.40, 0.20, 0.10),
            "fear": (-0.64, 0.60, -0.42),
            "joy": (0.46, 0.20, 0.15),
            "sadness": (-0.4, -0.2, -0.5),
            "surprise": (0.30, 0.67, 0.25),
        }

        pad = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        for emotion in emotions[0]:
            label = emotion["label"]
            score = float(emotion["score"])
            if label in emo_mapping:
                pad.pleasure += emo_mapping[label][0] * score
                pad.arousal += emo_mapping[label][1] * score
                pad.dominance += emo_mapping[label][2] * score
        return pad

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

    def _create_event(
        self,
        stimulus: str,
        new_pad: PadValues,
        intensity: float,
        importance: float,
    ) -> None:

        self.logger.debug(
            "create_event: stimulus=%s, new_pad=%s, intensity=%s, importance=%s",
            stimulus,
            new_pad,
            intensity,
            importance,
        )
        self._apply_decay()

        event = EmotionalEvent(
            stimulus=stimulus,
            pad_values=new_pad,
            timestamp=datetime.now(),
            intensity=intensity,
            importance=importance,
        )

        # Update current PAD values
        self.current_pad.pleasure += (
            (new_pad.pleasure - self.current_pad.pleasure)
            * intensity
            * (1 - self.emotional_stability)
        )
        self.current_pad.arousal += (
            (new_pad.arousal - self.current_pad.arousal)
            * intensity
            * (1 - self.emotional_stability)
        )
        self.current_pad.dominance += (
            (new_pad.dominance - self.current_pad.dominance)
            * intensity
            * (1 - self.emotional_stability)
        )

        self.logger.debug("Emotion updated. Current PAD: %s", self.current_pad)

        # Update latest event
        self.latest_event = event

        # Create or update emotional episode
        self._update_emotional_episodes(event)
