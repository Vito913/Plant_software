"""The whole agent on the good and bad timelines: real events, feelings, memory and graph, fake models."""

from collections.abc import Iterator
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import threading
from typing import Any
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
import pytest

from src.agent import PlantAgent
from src.database import Database
from src.database.chroma_manager import ChromaManager
from src.emotionality import Appraisal, AppraisalContext, EmotionalResponse
from src.helpers import TimeNowTool
from src.plant_monitoring import Flagger, PlantMonitoringSystem
from src.used_types import AgentProfile, AgentType, FlagList, PadValues
from src.utils import ensure_timezone_aware, reset_time_override, set_current_time

from .memory_test import WordEmbeddings

type Entry = dict[str, Any]

FELT = "I felt parched and small."


class IndifferentAppraiser:
    """Judges nothing as mattering, so that only the body and memories can move the mood."""

    def __init__(self) -> None:
        self.contexts: list[AppraisalContext] = []

    def appraise(self, text: str, context: AppraisalContext) -> Appraisal:
        self.contexts.append(context)
        return Appraisal(
            novelty=0,
            pleasantness=0,
            goal_conduciveness=0,
            coping_potential=0.5,
            norm_compatibility=0,
            importance=0,
            intensity=0,
            pad=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
            source="fake",
        )


class World:
    """One agent with fake models. `prompts` holds the system prompt of every reply."""

    def __init__(self, agent_type: AgentType) -> None:
        self.prompts: list[str] = []
        self.appraiser = IndifferentAppraiser()
        self.failure: Exception | None = None
        self.collection = f"test_{uuid4().hex}"

        def reply(prompt: Any) -> AIMessage:
            if self.failure:
                raise self.failure
            self.prompts.append(prompt.to_messages()[0].content)
            return AIMessage(content="I notice it.")

        def summarise(messages: list) -> AIMessage:
            transcript = messages[0].content.split("Experiences:")[1].split("Answer with JSON")[0].strip()
            return AIMessage(content=json.dumps({"summary": transcript, "felt": FELT}))

        llm = Mock(spec=ChatOpenAI)
        llm.bind_tools.return_value = RunnableLambda(reply)
        llm.invoke.side_effect = summarise
        profile = AgentProfile(
            agent_type=agent_type,
            plant_id=3,
            agent_id=7,
            plant_type="Basil",
            llm=llm,
            tools=[TimeNowTool(logger=logging.getLogger("test"))],
        )
        if profile.emodel:
            profile.emotional_model = EmotionalResponse(llm=None, classifier=None, verbose=False, appraiser=self.appraiser)
        if profile.memory_enabled:
            profile.chroma = ChromaManager(
                verbose=False,
                collection_name=self.collection,
                client=chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)),
                embeddings=WordEmbeddings(),
            )
        self.db = MagicMock(spec=Database, logger=MagicMock())
        self.system = PlantMonitoringSystem(
            db=self.db,
            agent=PlantAgent(profile=profile, verbose=False),
            verbose=False,
            simulation_mode=True,
        )
        self.system.running = True

    @property
    def model(self) -> EmotionalResponse:
        model = self.system.agent.emotional_model
        assert isinstance(model, EmotionalResponse)
        return model

    def event(self, *flags: str, message: str | None = None) -> None:
        self.system.process_agent(FlagList(list(flags), message=message), save_to_file=True, run_id=self.collection)

    def saved(self) -> list[Entry]:
        return json.loads(Path(f"output/data_{self.collection}.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run in a temporary folder with the real configs, so nothing is written to the thesis results."""
    (tmp_path / "configs").symlink_to(Path("configs").resolve())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", "")
    yield
    reset_time_override()


def live_through(flags_file: str, agent_type: AgentType) -> tuple[World, list[Entry]]:
    """Give a new agent every event of a timeline and return what was saved."""
    timeline = json.loads(Path("configs", flags_file).read_text(encoding="utf-8"))
    set_current_time(ensure_timezone_aware(datetime.fromisoformat(timeline[0]["flag_time"])))
    world = World(agent_type)
    for entry in timeline:
        set_current_time(ensure_timezone_aware(datetime.fromisoformat(entry["flag_time"])))
        world.event(*entry["flags"])
    entries = world.saved()
    assert len(entries) == len(timeline)
    return world, entries


def mean_pleasure(entries: list[Entry]) -> float:
    return sum(entry["pad_before"]["pleasure"] for entry in entries) / len(entries)


def test_bad_days_feel_worse_than_good_days_and_are_remembered() -> None:
    _, good = live_through("finalized_flags.json", AgentType.COMPLEX)
    world, bad = live_through("finalized_flags_bad.json", AgentType.COMPLEX)

    # Not below zero: between two flags the simulated readings return to normal, which is felt as relief
    assert mean_pleasure(good) - mean_pleasure(bad) > 0.05
    for entries in (good, bad):
        assert any(entry["recalled"] for entry in entries)
        assert any("summary" in entry for entry in entries)
    assert any(FELT in prompt for prompt in world.prompts)


def test_only_agents_with_memory_remember() -> None:
    for agent_type in (AgentType.BASIC_AGENT, AgentType.ADVANCE_EMOTIONAL, AgentType.ADVANCE_EMOTIONAL_TEXT):
        world, entries = live_through("finalized_flags_bad.json", agent_type)
        assert world.system.chroma_manager is None
        assert not any("recalled" in entry or "summary" in entry for entry in entries)
        assert not any("came back to you" in prompt for prompt in world.prompts)


def test_a_similar_event_brings_back_a_memory_which_colours_the_mood() -> None:
    noon = ensure_timezone_aware(datetime(2025, 4, 5, 12))
    pleasures = []
    for past in (-0.9, 0.9):
        set_current_time(noon)
        world = World(AgentType.COMPLEX)
        assert world.system.chroma_manager
        world.system.chroma_manager.add_interaction(
            PadValues(pleasure=past, arousal=0.5, dominance=past / 2),
            "It is early afternoon. The soil is dry.",
            felt=FELT,
        )
        set_current_time(noon + timedelta(days=2))
        world.event("wl")
        pleasures.append(world.saved()[0]["pad_before"]["pleasure"])
        assert FELT in world.prompts[0]
        assert "similar occasions" in str(world.appraiser.contexts[0].familiarity)
        # The reply is judged alone, without body or memories
        assert world.appraiser.contexts[1].body is None
        assert world.appraiser.contexts[1].familiarity is None

    assert pleasures[0] < pleasures[1]


def test_prompt_and_saved_mood_agree() -> None:
    world = World(AgentType.ADVANCE_EMOTIONAL)
    world.event("wl")
    assert f"Pleasure: {world.saved()[0]['pad_before']['pleasure']:.4f}" in world.prompts[0]


def test_a_failed_event_leaves_no_trace_in_the_history() -> None:
    world = World(AgentType.BASIC_AGENT)
    world.failure = ConnectionError("model unreachable")
    with pytest.raises(Exception, match="model unreachable"):
        world.event("wl")
    assert world.system.chat_history == []

    world.failure = None
    world.event("wl")
    assert [message.type for message in world.system.chat_history] == ["system", "ai"]


def test_each_event_keeps_how_it_felt() -> None:
    world = World(AgentType.COMPLEX)
    world.event("wl")
    feeling = world.system.chat_history[0].additional_kwargs["feeling"]
    events = world.model.get_events()
    assert feeling["mood"] == pytest.approx(world.model.get_pad(), abs=1e-3)
    assert feeling["strongest"] == events[0].pad_values

    world.event("wat")
    assert world.system.chat_history[0].additional_kwargs["feeling"] == feeling
    assert world.system.chat_history[2].additional_kwargs["feeling"]["strongest"] in [event.pad_values for event in events[2:]]


def test_live_plant_survives_a_failed_event() -> None:
    world = World(AgentType.BASIC_AGENT)
    done = threading.Event()

    def process(flags: FlagList, **_: object) -> str:
        if flags.flags == ["wl"]:
            raise ConnectionError
        done.set()
        return "ok"

    world.system.process_agent = process  # type: ignore[method-assign]
    world.system.shared_queue.put(FlagList(["wl"]))
    world.system.shared_queue.put(FlagList(["th"]))
    thread = threading.Thread(target=world.system.process_messages, args=(False, False, "x"), daemon=True)
    thread.start()
    assert done.wait(5)
    world.system.running = False
    thread.join(5)
    assert not thread.is_alive()


def test_live_plant_checks_its_sensors() -> None:
    world = World(AgentType.BASIC_AGENT)
    live = PlantMonitoringSystem(db=world.db, agent=world.system.agent, verbose=False)
    assert isinstance(live.flagger, Flagger)
    checked = threading.Event()
    live.flagger = Mock(spec=Flagger)
    live.flagger.check_all.side_effect = lambda: checked.set() or FlagList()
    thread = threading.Thread(target=live.run, daemon=True)
    thread.start()
    assert checked.wait(5)
    live.running = False
    thread.join(5)
    assert not thread.is_alive()


def test_chat_and_sensor_events_do_not_overlap() -> None:
    world = World(AgentType.COMPLEX)
    threads = [
        threading.Thread(
            target=world.system.answer,
            args=(FlagList(["hi"], message=f"hello {number}"),),
            kwargs={"save_to_file": True, "run_id": world.collection},
        )
        for number in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert [message.type for message in world.system.chat_history] == ["human", "ai"] * 6
    assert len(world.saved()) == 6


def test_no_answer_when_stopped() -> None:
    world = World(AgentType.BASIC_AGENT)
    world.system.running = False
    assert world.system.answer(FlagList(["hi"], message="hello"), save_to_file=False, run_id="x") is None
