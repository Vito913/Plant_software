import json
import math
import logging
from typing import Dict, List, Any, Optional, TypedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
import heapq
from transformers import pipeline
from langchain_openai import ChatOpenAI
import os


logger = logging.getLogger(__name__)

with open(".secrets/key") as f:
    os.environ["OPENAI_API_KEY"] = f.read().strip()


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
    end_time: datetime = None
    duration: timedelta = None
    severity: float = 0.0

    def __lt__(self, other):
        if not isinstance(other, EmotionalEpisode):
            return NotImplemented
        return self.severity < other.severity

class EmotionalResponse:
    """
    The EmotionalResponse class models the emotional state of an entity over time using the PAD (Pleasure, Arousal, Dominance) emotional model.
    It processes emotional stimuli, updates the emotional state, and manages emotional episodes.

    Attributes:
        current_pad (PadValues): The current PAD values representing the emotional state.
        decay_rate (float): The rate at which emotions decay over time.
        emotional_stability (float): A factor that influences how resistant the emotional state is to change.
        max_episode_duration (timedelta): The maximum duration an emotional episode can last.
        emotional_events (List[EmotionalEvent]): A list of all emotional events that have occurred.
        emotional_episodes (List[EmotionalEpisode]): A list of all emotional episodes that have been created.
        active_episodes (List[Tuple[float, EmotionalEpisode]]): A heap of active emotional episodes, sorted by severity.
        emotional_memory (Dict[str, List[EmotionalEvent]]): A dictionary storing emotional events by stimulus.
        llm (ChatOpenAI): The language model used for emotional analysis.
        emotion_classifier (pipeline): The emotion classification pipeline.

    Methods:
        appraise(input_text: str) -> Dict[str, Any]:
            Appraises the emotional content of the input text and updates the emotional state.

        get_episodes() -> List[EmotionalEpisode]:
            Returns a list of all emotional episodes.

        get_highest_severity_pad() -> PadValues:
            Returns the PAD values of the current most severe emotional episode.

        get_episode_description(episode: EmotionalEpisode) -> str:
            Returns a description of the given emotional episode.

        get_emotional_memory() -> Dict[str, List[EmotionalEvent]]:
            Returns the emotional memory.

        get_pad() -> PadValues:
            Returns the current PAD values.

        get_focused_emotional_state() -> Dict[str, Any]:
            Returns a focused view of the current emotional state, including the current PAD values, the most severe episode, and the latest event.
    """
    def __init__(
        self,
        initial_pad: PadValues = {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0},
        decay_rate: float = 0.1,
        emotional_stability: float = 0.3,
        max_episode_duration: timedelta = timedelta(hours=12),
        llm: ChatOpenAI = ChatOpenAI(model="gpt-4o-mini"),
    ):
        self.current_pad = initial_pad 
        self.decay_rate = decay_rate
        self.emotional_stability = emotional_stability
        self.max_episode_duration = max_episode_duration
        self.emotional_events: List[EmotionalEvent] = []
        self.emotional_episodes: List[EmotionalEpisode] = []
        self.active_episodes = [] 
        self.emotional_memory: Dict[str, List[EmotionalEvent]] = {}
        self.llm = llm or ChatOpenAI(temperature=0.7)
        self.emotion_classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        )
        logger.info("EmotionalResponse initialized")

    def _create_event(
        self,
        stimulus: str,
        new_pad: PadValues,
        intensity: float,
        importance: float,
    ):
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


    def _update_emotional_episodes(self, event: EmotionalEvent):
        current_time = datetime.now()

        # Close any episodes that have exceeded the maximum duration
        while (
            self.active_episodes
            and (current_time - self.active_episodes[0][1].start_time)
            > self.max_episode_duration
        ):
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
                episode.severity = max(
                    episode.severity, event.intensity * event.importance
                )
                # Re-heapify to maintain heap property
                heapq.heapify(self.active_episodes)
                logger.info(f"Updated existing episode: {episode}")
                return
        # check if important event
        if event.importance >= 0.65:
            new_episode = self._create_episode(event, current_time)
            heapq.heappush(self.active_episodes, (-new_episode.severity, new_episode))
            self.emotional_episodes.append(new_episode)
            logger.info(f"Created new episode: {new_episode}")
        return
            
    def _create_episode(self, event: EmotionalEvent, current_time: datetime):
        logger.info(f"Creating new episode for important event: {event}")
        return EmotionalEpisode(
            event=event,
            start_time=current_time,
            severity=event.intensity * event.importance,
        )

    def _apply_decay(self):
        current_time = datetime.now()
        if self.emotional_events:
            time_since_last_event = (
                current_time - self.emotional_events[-1].timestamp
            ).total_seconds()
            decay = math.exp(-self.decay_rate * time_since_last_event)
            for dimension in self.current_pad:
                self.current_pad[dimension] *= decay
        logger.debug(f"Applied decay. Current PAD: {self.current_pad}")


    def _get_current_episode(self) -> Optional[EmotionalEpisode]:
        if not self.active_episodes:
            return None
        return max(self.active_episodes, key=lambda x: x[1].severity)[1]

    def _llm_emotional_analysis(self, input_text: str) -> Dict[str, Any]:
        logger.info(f"Performing LLM emotional analysis on: {input_text}")

        # Use emotion classifier to get initial PAD values
        emo_values = self.emotion_classifier(input_text)[0]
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
        3. Return the output as a string .
        4. Return your response strictly in the following JSON format:

        {{
            "intensity": <float between 0 and 1>,
            "importance": <float between 0 and 1>,
            "emotional_description": "<your description here>"
        }}
        """
        # Invoke the LLM with the prompt
        response = self.llm.invoke(prompt)
        # could add checking to see if output matches the expected format
        # otherwise ask for formatting based on output.
    
        
        try:
            analysis = json.loads(response.content)
            analysis["pad_values"] = pad_values
            logger.info(f"LLM emotional analysis result: {analysis}")
            return analysis
        except json.JSONDecodeError:
            logger.error("Failed to parse LLM response. Retrying with new prompt.")
            logger.debug(f"LLM response: {response.content}")
    
            new_prompt = f"""
            The previous response could not be parsed as JSON.
            This is the returned response: {response.content}
            return this only using a string:
            {{
            "intensity": <float between 0 and 1>,
            "importance": <float between 0 and 1>,
            "emotional_description": "<affective state in 3 words or less >"
        }}
        """
            response = self.llm.invoke(new_prompt)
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
                    "emotional_description": "Neutral",
                }
            
    @staticmethod
    def _ekman_to_pad(emotions: Dict[str, float]) -> PadValues:
        emoMapping = {
            "anger": [-0.51, 0.59, 0.25],
            "disgust": [-0.40, 0.20, 0.10],
            "fear": [-0.64, 0.60, -0.42],
            "joy": [0.46, 0.20, 0.15],
            "sadness": [-0.4, -0.2, -0.5],
            "surprise": [0.30, 0.67, 0.25],
            "neutral": [0.0, 0.0, 0.0], # for neutral can be skipped as they do nothing
        }

        pad = {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0}
        for emotion in emotions:
            label = emotion["label"]
            score = emotion["score"] 
            if label in emoMapping:
                if label == "neutral":
                    continue
                pad["pleasure"] += emoMapping[label][0] * score
                pad["arousal"] += emoMapping[label][1] * score
                pad["dominance"] += emoMapping[label][2] * score

        return pad
    
    
    def appraise(self, input_text: str) -> Dict[str, Any]:
        logger.info("Starting emotional appraisal")
        
        # Ensure input_text is a non-empty string
        input_text = input_text.strip() if isinstance(input_text, str) else str(input_text)
        if not input_text:
            logger.warning("Empty input for emotional appraisal")
            return {"current_pad": self.current_pad, "current_episode": None}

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

    def get_highest_severity_pad(self) -> PadValues:
        current_episode = self._get_current_episode()
        if current_episode:
            return current_episode.event.pad_values
        return self.current_pad
    
    def get_episode_description(self, episode: EmotionalEpisode) -> str:
        if episode.event.stimulus:
            return episode.event.stimulus
        return "Neutral"
    
    def get_emotional_memory(self) -> Dict[str, List[EmotionalEvent]]:
        return self.emotional_memory
    
    def get_pad(self) -> PadValues:
        return self.current_pad
    
    def get_focused_emotional_state(self) -> Dict[str, Any]:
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