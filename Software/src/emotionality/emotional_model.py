"""Emotional state over time: what the body feels, what the mind makes of it, and what it recalls."""

from datetime import datetime, timedelta
import logging
import math
from typing import TYPE_CHECKING, Final

from langchain_openai import ChatOpenAI
from transformers.pipelines import Pipeline  # type: ignore

from src.errors import AgentRuntimeError
from src.helpers import pad_to_text
from src.used_types import (
    EmotionalEpisode,
    EmotionalEvent,
    EmotionalResponseProtocol,
    PadValues,
)
from src.utils import get_time
from src.utils.logging_config import get_component_logger

from .appraiser import Appraisal, AppraisalContext, Appraiser, build_appraiser
from .needs import BodilyFeeling, ComfortLimits, Conditions, clamp, feel_body, known_readings, load_comfort_limits

if TYPE_CHECKING:
    from src.used_types import ProcessedInteraction

type FocusedState = dict[str, dict[str, str | dict[str, float] | float] | None]

# Most that recalled feelings can weigh against the present one. Below 1 the loop of
# bad mood, bad memories, worse mood always dies out; see MATH.md, section 4
MAX_RECALL_SHARE: Final = 0.25
# Used when a memory does not say how relevant or how strong it is
DEFAULT_RECALL_WEIGHT: Final = 0.5
SHORTEST_EPISODE: Final = timedelta(hours=1)


def mix(first: PadValues, second: PadValues, second_share: float) -> PadValues:
    """Return the weighted mean of two feelings, within -1 and 1."""
    keep = 1 - second_share
    return PadValues(
        pleasure=clamp(keep * first["pleasure"] + second_share * second["pleasure"]),
        arousal=clamp(keep * first["arousal"] + second_share * second["arousal"]),
        dominance=clamp(keep * first["dominance"] + second_share * second["dominance"]),
    )


class EmotionalResponse(EmotionalResponseProtocol):
    """Models emotional state over time using PAD (Pleasure, Arousal, Dominance) model.

    Implements EmotionalResponseProtocol to provide emotional analysis and state tracking.

    Attributes:
        current_pad: The one mood, as PAD values, already decayed to the present; get_pad() returns the same
        decay_rate: Rate at which emotions decay over time
        emotional_stability: How quickly emotional state changes (0-1)
        max_episode_duration: Maximum duration of an emotional episode
        emotional_episodes: List of current emotional episodes
        max_event: Maximum number of emotional events to track
        emotional_events: List of emotional events
        latest_event: Most recent emotional event
        appraiser: Judges what an event means
        last_appraisal: Latest judgement; its source says which appraiser made it
        last_feeling: Latest bodily feeling, None before the first readings
        last_update: Time from which the stored mood decays
        episode_importance_threshold: Minimum importance threshold for creating episodes (0-1)
    """

    def __init__(
        self,
        llm: ChatOpenAI | None,
        classifier: Pipeline | None,
        verbose: bool,
        initial_pad: PadValues | None = None,
        decay_rate: float = 0.1,
        emotional_stability: float = 0.5,
        max_event: int = 5,
        max_episode_duration: timedelta = timedelta(hours=24),
        episode_importance_threshold: float = 0.6,
        *,
        appraiser: Appraiser | None = None,
        limits: ComfortLimits | None = None,
    ) -> None:
        """Initialize EmotionalResponse.

        Args:
            llm: Language model for the classic appraiser
            classifier: Emotion classifier for the classic appraiser
            initial_pad: Starting PAD values
            decay_rate: Rate of emotional decay
            emotional_stability: Resistance to emotional change (0-1)
            max_event: Maximum events to track
            max_episode_duration: Maximum episode duration
            episode_importance_threshold: Minimum importance threshold for creating episodes (0-1)
            verbose: Enable verbose logging
            appraiser: Judge to use; by default Jev when there is a key, else the classic one
            limits: Comfortable range; by default read from configs/plant.json when first needed
        """
        self.start_time = get_time()
        self.logger = get_component_logger(
            component="emotional_model",
            name="class",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.logger.debug(
            "Initializing EmotionalResponse with decay_rate=%f, stability=%f, max_events=%d, episode_threshold=%f",
            decay_rate,
            emotional_stability,
            max_event,
            episode_importance_threshold,
        )

        self.last_update: datetime = get_time()
        self._mood: PadValues = self._get_initial_pad() if initial_pad is None else initial_pad.copy()

        self.decay_rate: float = decay_rate
        # Per-dimension decay rates (slightly shifted)
        self.decay_rate_P: float = decay_rate
        self.decay_rate_A: float = decay_rate * 0.95
        self.decay_rate_D: float = decay_rate * 1.05

        self.emotional_stability: float = 1 - emotional_stability
        self.max_episode_duration: timedelta = max_episode_duration
        self._episodes: list[EmotionalEpisode] = []
        self.max_event: int = max_event
        self.emotional_events: list[EmotionalEvent] = []
        self.latest_event: EmotionalEvent | None = None
        self.appraiser: Appraiser = appraiser or build_appraiser(llm, classifier)
        self.last_appraisal: Appraisal | None = None
        self.last_feeling: BodilyFeeling | None = None
        self._limits: ComfortLimits | None = limits
        self._last_conditions: dict[str, float] = {}
        self._last_conditions_time: datetime | None = None
        self.episode_importance_threshold: float = max(0.0, min(1.0, episode_importance_threshold))
        self.logger.info("EmotionalResponse initialized with %s", type(self.appraiser).__name__)

    @property
    def current_pad(self) -> PadValues:
        """The mood now. Assigning to it sets the mood from this moment on."""
        return self._decayed_pad_sum()

    @current_pad.setter
    def current_pad(self, pad: PadValues) -> None:
        self._mood = pad.copy()
        self.last_update = get_time()

    @property
    def emotional_episodes(self) -> list[EmotionalEpisode]:
        """The episodes that have not ended."""
        now = get_time()
        self._episodes = [episode for episode in self._episodes if episode.end_time > now]
        return self._episodes

    @emotional_episodes.setter
    def emotional_episodes(self, episodes: list[EmotionalEpisode]) -> None:
        self._episodes = episodes

    def appraise(
        self,
        input_text: str,
        recent_occurrence: str | None,
        *,
        conditions: Conditions | None = None,
        recalled: "list[ProcessedInteraction] | None" = None,
    ) -> None:
        """Feel an event: the body first, then the judgement of it, then what it brings back.

        Args:
            input_text: Description of the event
            recent_occurrence: What happened before, for the judgement
            conditions: Sensor readings at the event. Leave out for the agent's own words, which are
                judged alone; pass an empty dict for an event without readings
            recalled: Memories of similar occasions with their mood; ignored without conditions

        Raises:
            AgentRuntimeError: If the text is empty
        """
        if not input_text.strip():
            self.logger.error("Attempted to appraise empty text")
            raise AgentRuntimeError(operation="appraisal", message=Exception("Input text is empty"))

        feeling = None
        memories: list[ProcessedInteraction] = []
        familiarity = None
        if conditions is not None:
            feeling = self._feel_conditions(conditions)
            memories = recalled or []
            familiarity = "similar occasions are remembered" if memories else "no similar occasion is remembered"

        appraisal = self.appraiser.appraise(
            input_text,
            AppraisalContext(
                recent_occurrence=recent_occurrence,
                body=feeling.reason if feeling and feeling.intensity else None,
                familiarity=familiarity,
            ),
        )
        self.last_appraisal = appraisal
        self.logger.info("Event judged by %s", appraisal.source)

        pad, intensity, importance = appraisal.pad, appraisal.intensity, appraisal.importance
        if feeling:
            pad, intensity = self._join_body_and_mind(feeling, appraisal)
            importance = max(importance, feeling.discomfort)
        pad, intensity = self._add_recalled(pad, intensity, memories)

        self._create_event(stimulus=input_text, new_pad=pad, intensity=intensity, importance=importance)

    def _feel_conditions(self, conditions: Conditions) -> BodilyFeeling:
        """Return the bodily feeling and remember the readings for the next one."""
        now = get_time()
        if self._limits is None:
            self._limits = load_comfort_limits()
        elapsed = (now - self._last_conditions_time).total_seconds() / 3600 if self._last_conditions_time else 0.0
        feeling = feel_body(
            conditions,
            self._last_conditions,
            elapsed,
            limits=self._limits,
            hour=now.hour,
            unmet_hours=self.last_feeling.unmet_hours if self.last_feeling else None,
        )
        # Sensors that gave nothing keep their last known reading
        self._last_conditions |= known_readings(conditions)
        self._last_conditions_time = now
        self.last_feeling = feeling
        self.logger.debug("Bodily feeling: %s (%s)", feeling.pad, feeling.reason)
        return feeling

    @staticmethod
    def _join_body_and_mind(feeling: BodilyFeeling, appraisal: Appraisal) -> tuple[PadValues, float]:
        """Let the stronger of body and judgement lead, without silencing the other."""
        total = feeling.intensity + appraisal.intensity
        mind_share = appraisal.intensity / total if total else 0.0
        return mix(feeling.pad, appraisal.pad, mind_share), max(feeling.intensity, appraisal.intensity)

    def _add_recalled(
        self,
        pad: PadValues,
        intensity: float,
        recalled: "list[ProcessedInteraction]",
    ) -> tuple[PadValues, float]:
        """Pull a feeling towards how similar occasions felt, by at most MAX_RECALL_SHARE."""
        total = 0.0
        past = self._get_initial_pad()
        for memory in recalled:
            mood = memory.get("emotionality")
            if not mood:
                continue
            weight = 1.0
            for part in (memory.get("relevance"), memory.get("strength")):
                weight *= DEFAULT_RECALL_WEIGHT if part is None else clamp(float(part), 0.0)
            if weight > 0:
                total += weight
                past = mix(past, mood, weight / total)
        if not total:
            return pad, intensity
        share = MAX_RECALL_SHARE * min(1.0, total)
        strongest = max(abs(past["pleasure"]), abs(past["arousal"]), abs(past["dominance"]))
        self.logger.debug("Recalled mood %s with share %.2f", past, share)
        return mix(pad, past, share), max(intensity, share * strongest)

    def get_most_severe_episode_description(self) -> str | None:
        """Returns description of most severe emotional episode."""
        self.logger.debug("Getting most severe episode description")
        episode = self._get_most_severe_episode()
        if not episode:
            self.logger.debug("No active episodes found")
            return None
        self.logger.debug(
            "Found severe episode: %s (severity: %f)",
            episode.event.stimulus[:30],
            episode.severity,
        )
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
            return self.current_pad.copy()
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

    def _decayed_pad_sum(self, now: datetime | None = None) -> PadValues:
        """Return the mood at a time: what past events left, faded by the time since."""
        hours = max(((now or get_time()) - self.last_update).total_seconds() / 3600, 0.0)
        return PadValues(
            pleasure=self._mood["pleasure"] * math.exp(-self.decay_rate_P * hours),
            arousal=self._mood["arousal"] * math.exp(-self.decay_rate_A * hours),
            dominance=self._mood["dominance"] * math.exp(-self.decay_rate_D * hours),
        )

    def get_pad(self) -> PadValues:
        """Returns the mood now, the same as current_pad."""
        return self.current_pad

    def get_focused_emotional_state(self) -> FocusedState:
        """Returns focused view of current emotional state."""
        self.logger.debug("Building focused emotional state")
        current_episode = self._get_most_severe_episode()
        latest_event = self.latest_event

        state: FocusedState = {
            "current_pad": {**self.current_pad},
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
        # Validate input parameters
        for param_name, param_value in [("intensity", intensity), ("importance", importance)]:
            if not 0.0 <= param_value <= 1.0:
                msg = f"Invalid {param_name} value: {param_value:.2f} (must be 0-1)"
                self.logger.error(msg=msg)
                raise ValueError(msg)

        self.logger.debug("Creating new emotional event")
        self._apply_decay()

        # Create and store the event
        event = EmotionalEvent(
            stimulus=stimulus,
            pad_values=new_pad,
            timestamp=get_time(),
            intensity=intensity,
            importance=importance,
        )

        self.latest_event = event
        self.emotional_events.append(self.latest_event)

        # Manage event history
        if len(self.emotional_events) > self.max_event:
            self.emotional_events.pop(0)  # Remove oldest event
            self.logger.debug("Removed oldest event from history")

        # Moving part of the way keeps the mood within the range of the feelings that made it
        self._mood = mix(self._mood, new_pad, intensity * self.emotional_stability)

        self.logger.debug(
            "PAD values updated: P=%.3f, A=%.3f, D=%.3f",
            self._mood["pleasure"],
            self._mood["arousal"],
            self._mood["dominance"],
        )

        self._update_emotional_episodes(event)
        self.logger.info("Emotional state updated")

    def _update_emotional_episodes(self, event: EmotionalEvent) -> None:
        """Updates emotional episodes based on new event.

        Args:
            event: New emotional event
        """
        current_time = get_time()

        # Update matching episode if exists
        matching_episode = None
        for episode in self.emotional_episodes:
            if episode.event.stimulus == event.stimulus:
                matching_episode = episode
                break

        if matching_episode:
            renewed = self._create_episode(event, current_time)
            latest_end = matching_episode.start_time + self.max_episode_duration
            matching_episode.end_time = max(matching_episode.end_time, min(renewed.end_time, latest_end))
            matching_episode.duration = matching_episode.end_time - matching_episode.start_time
            matching_episode.severity = max(matching_episode.severity, event.intensity * event.importance)
            self.logger.info("Updated existing episode")
            return

        # Create new episode if important enough
        if event.importance >= self.episode_importance_threshold:
            self.logger.debug(
                "Event importance %f meets threshold %f, creating new episode",
                event.importance,
                self.episode_importance_threshold,
            )
            new_episode = self._create_episode(event, current_time)
            self._episodes.append(new_episode)

            self.logger.info("Created new emotional episode")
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
        self.logger.debug("Episode for event with importance=%f, intensity=%f", event.importance, event.intensity)

        # Calculate episode duration - ensure minimum duration and apply modifiers
        base_duration = self.max_episode_duration.total_seconds()
        stability_factor = 1 - self.emotional_stability  # Higher stability = shorter duration
        intensity_factor = event.intensity * event.importance  # Higher intensity = longer duration
        decay_factor = math.exp(-self.decay_rate)  # Higher decay = shorter duration

        duration_seconds = min(
            base_duration,
            max(SHORTEST_EPISODE.total_seconds(), base_duration * stability_factor * intensity_factor * decay_factor),
        )

        duration = timedelta(seconds=duration_seconds)
        end_time = current_time + duration

        self.logger.debug("Episode duration calculation: %d seconds", duration_seconds)

        return EmotionalEpisode(
            event=event,
            start_time=current_time,
            end_time=end_time,
            duration=duration,
            severity=event.intensity * event.importance,
        )

    def _apply_decay(self) -> None:
        """Bring the stored mood up to the present."""
        now = get_time()
        self._mood = self._decayed_pad_sum(now)
        self.last_update = now

    def _get_most_severe_episode(self) -> EmotionalEpisode | None:
        """Returns most severe active emotional episode."""
        if not self.emotional_episodes:
            self.logger.debug("No active emotional episodes")
            return None

        most_severe = max(self.emotional_episodes, key=lambda episode: episode.severity)
        self.logger.debug("Most severe episode: severity=%f, age=%s", most_severe.severity, get_time() - most_severe.start_time)
        return most_severe

    def _get_initial_pad(self) -> PadValues:
        """Returns initial PAD values."""
        initial = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        self.logger.debug("Using neutral initial PAD values: P=0, A=0, D=0")
        return initial
