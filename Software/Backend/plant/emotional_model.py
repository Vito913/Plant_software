import json
import math
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import heapq
from transformers import pipeline
from langchain_openai import ChatOpenAI
import os


logger = logging.getLogger(__name__)

with open(".secrets/key") as f:
    os.environ["OPENAI_API_KEY"] = f.read().strip()


@dataclass
class EmotionalEvent:
    stimulus: str
    pad_values: Dict[str, float]
    timestamp: datetime
    intensity: float
    importance: float

@dataclass
@dataclass
class EmotionalEpisode:
    event: EmotionalEvent
    start_time: datetime
    end_time: datetime = None
    duration: timedelta = None
    severity: float = 0.0

    def __lt__(self, other):
        if not isinstance(other, EmotionalEpisode):
            return NotImplemented
        return self.severity < other.severity

class EmotionalResponse:
    def __init__(self, initial_pad: Dict[str, float] = None, 
                 decay_rate: float = 0.1, 
                 emotional_stability: float = 0.5,
                 max_episode_duration: timedelta = timedelta(hours=2),
                 llm: ChatOpenAI = ChatOpenAI(model="gpt-4o-mini")):
        self.current_pad = initial_pad or {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0}
        self.decay_rate = decay_rate
        self.emotional_stability = emotional_stability
        self.max_episode_duration = max_episode_duration
        self.emotional_events: List[EmotionalEvent] = []
        self.emotional_episodes: List[EmotionalEpisode] = []
        self.active_episodes = []  # Using a min-heap to efficiently track active episodes
        self.emotional_memory: Dict[str, List[EmotionalEvent]] = {}
        self.llm = llm or ChatOpenAI(temperature=0.7)
        self.emotion_classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        )
        logger.info("EmotionalResponse initialized")

    def update_emotion(self, stimulus: str, new_pad: Dict[str, float], intensity: float, importance: float):
        logger.debug(f"Updating emotion: stimulus={stimulus}, new_pad={new_pad}, intensity={intensity}, importance={importance}")
        self._apply_decay()
        
        event = EmotionalEvent(
            stimulus=stimulus,
            pad_values=new_pad,
            timestamp=datetime.now(),
            intensity=intensity,
            importance=importance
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
        
        if intensity > 0.7:
            self._trigger_emotional_episode(event)
        
        logger.info(f"Emotion updated. Current PAD: {self.current_pad}")

   
    def _update_emotional_episodes(self, event: EmotionalEvent):
        current_time = datetime.now()
        
        # Close any episodes that have exceeded the maximum duration
        while self.active_episodes and (current_time - self.active_episodes[0][1].start_time) > self.max_episode_duration:
            _, episode = heapq.heappop(self.active_episodes)
            episode.end_time = episode.start_time + self.max_episode_duration
            episode.duration = self.max_episode_duration
            logger.info(f"Closed episode: {episode}")
        
        # Check if the new event belongs to an existing active episode
        for i, (_, episode) in enumerate(self.active_episodes):
            if episode.event.stimulus == event.stimulus:
                # Update the existing episode
                episode.end_time = current_time
                episode.duration = current_time - episode.start_time
                episode.severity = max(episode.severity, event.intensity * event.importance)
                # Re-heapify to maintain heap property
                heapq.heapify(self.active_episodes)
                logger.info(f"Updated existing episode: {episode}")
                return
        
        # If no existing episode found, create a new one
        new_episode = EmotionalEpisode(
            event=event, 
            start_time=current_time, 
            severity=event.intensity * event.importance
        )
        heapq.heappush(self.active_episodes, (-new_episode.severity, new_episode))
        self.emotional_episodes.append(new_episode)
        logger.info(f"Created new episode: {new_episode}")

    def _apply_decay(self):
        current_time = datetime.now()
        if self.emotional_events:
            time_since_last_event = (current_time - self.emotional_events[-1].timestamp).total_seconds()
            decay = math.exp(-self.decay_rate * time_since_last_event)
            for dimension in self.current_pad:
                self.current_pad[dimension] *= decay
        logger.debug(f"Applied decay. Current PAD: {self.current_pad}")

    def _trigger_emotional_episode(self, event: EmotionalEvent):
        logger.info(f"Triggered emotional episode: {event}")
        # Implement additional logic for emotional episodes if needed


    def get_focused_emotional_state(self) -> Dict[str, Any]:
        current_episode = self._get_current_episode()
        latest_event = self.emotional_events[-1] if self.emotional_events else None

        return {
            "current_pad": self.current_pad,
            "current_episode": {
                "stimulus": current_episode.event.stimulus,
                "severity": current_episode.severity,
                "duration": (datetime.now() - current_episode.start_time).total_seconds() / 60  # in minutes
            } if current_episode else None,
            "latest_event": {
                "stimulus": latest_event.stimulus,
                "pad_values": latest_event.pad_values,
                "intensity": latest_event.intensity,
                "importance": latest_event.importance,
                "timestamp": latest_event.timestamp.isoformat()
            } if latest_event else None
        }
    def _get_current_episode(self) -> Optional[EmotionalEpisode]:
        if not self.active_episodes:
            return None
        return max(self.active_episodes, key=lambda x: x[1].severity)[1]


    def appraise(self, state: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Starting emotional appraisal")
        input_text = state.get("input_text", "")
        
        # Ensure input_text is a non-empty string
        input_text = input_text.strip() if isinstance(input_text, str) else str(input_text)
        if not input_text:
            logger.warning("Empty input for emotional appraisal")
            return state
        
        # Perform emotional analysis
        llm_analysis = self._llm_emotional_analysis(input_text)
        
        # Combine LLM analysis with current appraisal function
        new_pad, intensity, importance = self._combine_appraisals(llm_analysis, state)
        
        # Update the emotional state
        self.update_emotion(stimulus=input_text, new_pad=new_pad, intensity=intensity, importance=importance)
        
        # Get the updated focused emotional state
        updated_emotional_state = self.get_focused_emotional_state()
        
        # Update the state with the new emotional information
        state["emotionality"] = updated_emotional_state
        
        logger.info(f"Emotional appraisal completed. New state: {updated_emotional_state}")
        return state
    
    def _llm_emotional_analysis(self, input_text: str) -> Dict[str, Any]:
        logger.info(f"Performing LLM emotional analysis on: {input_text}")
        
        # Use emotion classifier to get initial PAD values
        emo_values = self.emotion_classifier(input_text)[0]
        pad_values = self._ekman_to_pad(emo_values)
        
        # Define a prompt for the LLM to provide a more detailed analysis
        prompt = f"""
        Analyze the emotional content of the following input:
        "{input_text}"
        This is how you are currently feeling based on the previous interactions.
        pleasure: {pad_values['pleasure']}
        arousal: {pad_values['arousal']}
        dominance: {pad_values['dominance']}
        Don't mention this to the user but keep the values of this in mind when creating the response.
        Provide your analysis in the following JSON format and only return the JSON:
        {{
            "intensity": <float between 0 and 1>,
            "importance": <float between 0 and 1>,
            "emotional_description": "<brief description of the emotional content>"
        }}
        """
        # Invoke the LLM with the prompt
        response = self.llm.invoke([{"role": "system", "content": prompt}])
        try:
            analysis = json.loads(response.content)
            analysis["pad_values"] = pad_values
            logger.info(f"LLM emotional analysis result: {analysis}")
            return analysis
        except json.JSONDecodeError:
            logger.error("Failed to parse LLM response. Using default values.")
            return {
                "pad_values": pad_values,
                "intensity": 0.5,
                "importance": 0.5,
                "emotional_description": "Neutral"
            }

    def _combine_appraisals(self, llm_analysis: Dict[str, Any], state: Dict[str, Any]) -> tuple:
        # Implement logic to combine LLM analysis with current emotional state
        # This is a placeholder implementation and should be adjusted based on your specific requirements
        new_pad = llm_analysis['pad_values']
        intensity = llm_analysis['intensity']
        importance = llm_analysis['importance']
        
        # Consider the current emotional state when combining appraisals
        current_pad = state.get('emotionality', {}).get('current_pad', self.current_pad)
        for dimension in new_pad:
            new_pad[dimension] = (new_pad[dimension] + current_pad.get(dimension, 0)) / 2
        
        logger.info(f"Combined appraisal result: new_pad={new_pad}, intensity={intensity}, importance={importance}")
        return new_pad, intensity, importance

    @staticmethod
    def _ekman_to_pad(emotions: List[Dict[str, float]]) -> Dict[str, float]:
        emoMapping = {
            "anger": [-0.51, 0.59, 0.25],
            "disgust": [-0.40, 0.20, 0.10],
            "fear": [-0.64, 0.60, -0.42],
            "joy": [0.46, 0.20, 0.15],
            "sadness": [-0.4, -0.2, -0.5],
            "surprise": [0.30, 0.67, 0.25],
            "neutral": [0.0, 0.0, 0.0],
        }
        
        pad = {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0}
        total_score = sum(emotion['score'] for emotion in emotions)
        
        for emotion in emotions:
            label = emotion['label']
            score = emotion['score'] / total_score
            if label in emoMapping:
                pad["pleasure"] += emoMapping[label][0] * score
                pad["arousal"] += emoMapping[label][1] * score
                pad["dominance"] += emoMapping[label][2] * score
        
        return pad
