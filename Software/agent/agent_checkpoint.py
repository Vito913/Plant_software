"""Checkpoint management for agent workflows."""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar, cast

from httpx import get
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from transformers import Pipeline

from errors import AgentRuntimeError
from used_types.agent_types import BasePlantState
from used_types import EmotionalEpisode, EmotionalEvent, EmotionalPlantState, PadValues
from used_types.emotion_types import EmotionalResponseProtocol
from emotionality import EmotionalResponse
from helpers.logging_config import get_component_logger
StateType = TypeVar("StateType", BasePlantState, EmotionalPlantState)

MESSAGE_TYPES = {
    "AIMessage": AIMessage,
    "HumanMessage": HumanMessage,
    "SystemMessage": SystemMessage,
    "ToolMessage": ToolMessage,
}



class AgentCheckpointManager:
    """Manages checkpointing for agent workflows."""

    def __init__(
        self,
        checkpoint_dir: str = ".checkpoints",
        llm: ChatOpenAI | None = None,
        classifier: Pipeline | None = None,
    ) -> None:
        """
        Initialize the checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoints.
            llm: Language model for emotional response reconstruction.
            classifier: Emotion classifier for reconstruction.
        """
        self.logger = get_component_logger("agent", "checkpoint", level=logging.INFO)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm
        self.classifier = classifier

    def save_checkpoint(self, agent_id: int, state: StateType) -> str:
        """
        Save a checkpoint of the current agent state.

        Args:
            agent_id: ID of the agent.
            state: Current agent state.

        Returns:
            Checkpoint ID.

        Raises:
            AgentRuntimeError: If checkpoint creation fails.
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            checkpoint_id = f"agent_{agent_id}_{timestamp}"

            # Convert state to serializable format
            serialized_state = self._serialize_state(state)

            # Save checkpoint
            checkpoint_path = self.checkpoint_dir / f"{checkpoint_id}.json"
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(serialized_state, f, indent=2)

            self.logger.info(
                "Created checkpoint",
                extra={
                    "agent_id": agent_id,
                    "checkpoint_id": checkpoint_id,
                    "path": str(checkpoint_path),
                },
            )

            return checkpoint_id

        except Exception as e:
            raise AgentRuntimeError(
                "checkpoint_save",
                str(e),
                {"agent_id": agent_id, "checkpoint_dir": str(self.checkpoint_dir)},
            )

    def load_checkpoint(self, checkpoint_id: str) -> StateType:
        """
        Load a checkpoint.

        Args:
            checkpoint_id: ID of the checkpoint to load.

        Returns:
            Restored agent state.

        Raises:
            AgentRuntimeError: If checkpoint loading fails.
        """
        try:
            checkpoint_path = self.checkpoint_dir / f"{checkpoint_id}.json"

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint {checkpoint_id} not found")

            with open(checkpoint_path, "r", encoding="utf-8") as f:
                serialized_state = json.load(f)

            # Deserialize state
            state = self._deserialize_state(serialized_state)

            self.logger.info(
                "Loaded checkpoint",
                extra={"checkpoint_id": checkpoint_id, "path": str(checkpoint_path)},
            )

            return state

        except Exception as e:
            raise AgentRuntimeError(
                "checkpoint_load", str(e), {"checkpoint_id": checkpoint_id}
            )

    def list_checkpoints(self, agent_id: int | None = None) -> list[str]:
        """
        List available checkpoints.

        Args:
            agent_id: Optional agent ID to filter checkpoints.

        Returns:
            List of checkpoint IDs.
        """
        checkpoints = []
        for path in self.checkpoint_dir.glob("*.json"):
            if agent_id is None or f"agent_{agent_id}_" in path.stem:
                checkpoints.append(path.stem)
        return sorted(checkpoints)

    def _serialize_state(self, state: StateType) -> dict[str, Any]:
        """Convert state to JSON-serializable format."""
        serialized = {}
        for key, value in state.items():
            if key == "messages":
                if not isinstance(value, list):
                    raise ValueError("Messages must be a list")

                serialized[key] = [
                    {
                        "content": msg.content,
                        "type": msg.__class__.__name__,
                        "additional_kwargs": getattr(msg, "additional_kwargs", {}),
                    }
                    for msg in value
                ]

            elif key == "emotional_model" and isinstance(
                value, EmotionalResponseProtocol
            ):
                if not isinstance(value, EmotionalResponse):
                    raise ValueError(
                        "Emotional model must be EmotionalResponse instance"
                    )

                serialized[key] = {
                    "current_pad": PadValues(value.get_pad()),
                    "decay_rate": value.decay_rate,
                    "emotional_stability": value.emotional_stability,
                    "max_event": value.max_event,
                    "max_episode_duration": value.max_episode_duration.total_seconds(),
                    "emotional_events": [
                        {
                            "stimulus": event.stimulus,
                            "pad_values": PadValues(event.pad_values),
                            "timestamp": event.timestamp.isoformat(),
                            "intensity": event.intensity,
                            "importance": event.importance,
                        }
                        for event in value.get_events()
                    ],
                    "emotional_episodes": [
                        {
                            "event": {
                                "stimulus": episode.event.stimulus,
                                "pad_values": PadValues(episode.event.pad_values),
                                "timestamp": episode.event.timestamp.isoformat(),
                                "intensity": episode.event.intensity,
                                "importance": episode.event.importance,
                            },
                            "start_time": episode.start_time.isoformat(),
                            "end_time": episode.end_time.isoformat(),
                            "duration": episode.duration.total_seconds(),
                            "severity": episode.severity,
                        }
                        for episode in value.emotional_episodes
                    ],
                }
            else:
                serialized[key] = value

        return serialized

    def _deserialize_state(self, serialized: dict[str, Any]) -> StateType:
        """Convert JSON-serializable format back to state."""
        if not (self.llm and self.classifier):
            raise AgentRuntimeError(
                "checkpoint_load",
                "LLM and classifier required for emotional model reconstruction",
            )

        state: dict[str, Any] = {}

        for key, value in serialized.items():
            if key == "messages":
                if not isinstance(value, list):
                    raise ValueError("Messages must be a list")

                messages: list[BaseMessage] = []
                for msg_data in value:
                    msg_type = msg_data.get("type")
                    if msg_type not in MESSAGE_TYPES:
                        raise ValueError(f"Unknown message type: {msg_type}")

                    msg_class = MESSAGE_TYPES[msg_type]
                    messages.append(
                        msg_class(
                            content=msg_data["content"],
                            additional_kwargs=msg_data.get("additional_kwargs", {}),
                        )
                    )
                state[key] = messages

            elif key == "emotional_model":
                if not isinstance(value, dict):
                    raise ValueError("Emotional model data must be a dictionary")

                # Create new emotional model instance with initial state
                model = EmotionalResponse(
                    llm=self.llm,
                    classifier=self.classifier,
                    initial_pad=PadValues(**value["current_pad"]),
                    decay_rate=value["decay_rate"],
                    emotional_stability=value["emotional_stability"],
                    max_event=value["max_event"],
                    max_episode_duration=timedelta(
                        seconds=value["max_episode_duration"]
                    ),
                )

                # Restore emotional events
                for event_data in value["emotional_events"]:
                    event = EmotionalEvent(
                        stimulus=event_data["stimulus"],
                        pad_values=PadValues(**event_data["pad_values"]),
                        timestamp=datetime.fromisoformat(event_data["timestamp"]),
                        intensity=event_data["intensity"],
                        importance=event_data["importance"],
                    )
                    model.emotional_events.append(event)
                    model.latest_event = event

                # Restore emotional episodes
                for episode_data in value["emotional_episodes"]:
                    event_data = episode_data["event"]
                    event = EmotionalEvent(
                        stimulus=event_data["stimulus"],
                        pad_values=PadValues(**event_data["pad_values"]),
                        timestamp=datetime.fromisoformat(event_data["timestamp"]),
                        intensity=event_data["intensity"],
                        importance=event_data["importance"],
                    )

                    episode = EmotionalEpisode(
                        event=event,
                        start_time=datetime.fromisoformat(episode_data["start_time"]),
                        end_time=datetime.fromisoformat(episode_data["end_time"]),
                        duration=timedelta(seconds=episode_data["duration"]),
                        severity=episode_data["severity"],
                    )
                    model.emotional_episodes.append(episode)

                state[key] = model

            else:
                state[key] = value

        # Determine state type
        if "emotional_model" in state:
            return cast(StateType, EmotionalPlantState(**state))
        return cast(StateType, BasePlantState(**state))
