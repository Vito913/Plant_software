from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4
import zlib

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
import pytest
import yaml

from src.database.chroma_manager import ChromaManager
from src.helpers.emotion_helpers import pad_to_text
from src.helpers.memory_helper import manage_chat_history, summarize_chat_history
from src.helpers.tool_helper import (
    EmotionalSearchTool,
    FullSearchTool,
    MemorizeTool,
    RecentInteractionsTool,
    RememberSomethingSpecific,
    RememberTool,
    format_interactions,
)
from src.used_types import PadValues
from src.utils.time_utils import reset_time_override, set_current_time

START = datetime(2025, 3, 1, 12, 0, tzinfo=UTC)
CALM = PadValues(pleasure=0.05, arousal=0.0, dominance=0.05)
AFRAID = PadValues(pleasure=-0.64, arousal=0.6, dominance=-0.42)
HAPPY = PadValues(pleasure=0.76, arousal=0.5, dominance=0.35)
LEGACY_TEXT_DIM = 1536
logger = logging.getLogger("memory_test")


class WordEmbeddings(Embeddings):
    """Bag of words: texts sharing words are similar, others are orthogonal."""

    dimension = LEGACY_TEXT_DIM

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in text.lower().split():
            vector[zlib.crc32(word.encode()) % self.dimension] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


@pytest.fixture(autouse=True)
def clock() -> Iterator[None]:
    set_current_time(START)
    yield
    reset_time_override()


@pytest.fixture(scope="module")
def client() -> ClientAPI:
    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))


@pytest.fixture
def name() -> str:
    return f"test_{uuid4().hex}"


@pytest.fixture
def manager(client: ClientAPI, name: str) -> ChromaManager:
    return ChromaManager(verbose=False, collection_name=name, client=client, embeddings=WordEmbeddings())


def summaries(results: list) -> list[str]:
    return [item["summary"] for item in results]


def later(**delta: float) -> None:
    set_current_time(START + timedelta(**delta))


# --- storing and listing


def test_same_second_on_other_days_and_same_day_are_all_kept(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "first")
    manager.add_interaction(CALM, "second")
    later(days=1)
    manager.add_interaction(CALM, "third")

    recent = manager.get_recent_interactions(5)

    assert sorted(summaries(recent)) == ["first", "second", "third"]
    assert recent[0]["time"].startswith("2025-03-02")


def test_recent_interactions_are_the_newest_first(manager: ChromaManager) -> None:
    for day in range(5):
        later(days=day)
        manager.add_interaction(CALM, f"day {day}")

    assert summaries(manager.get_recent_interactions(2)) == ["day 4", "day 3"]


def test_recent_interactions_after_the_clock_is_set_back(manager: ChromaManager) -> None:
    later(days=30)
    manager.add_interaction(CALM, "earlier run")
    later(days=0)
    manager.add_interaction(CALM, "this run")

    assert summaries(manager.get_recent_interactions(1)) == ["this run"]


def test_extras_round_trip(manager: ChromaManager) -> None:
    manager.add_memory("hot day", AFRAID, felt="I hated it.", conditions={"temperature": 35.0})

    memory = manager.get_memories("hot day")[0]

    assert memory["felt"] == "I hated it."
    assert memory["conditions"] == {"temperature": 35.0}
    assert memory["emotionality"] == AFRAID
    assert memory["time"] is not None


# --- recall


def test_recall_on_an_empty_store_is_empty_and_free(client: ClientAPI, name: str) -> None:
    embeddings = Mock(spec=Embeddings)
    manager = ChromaManager(verbose=False, collection_name=name, client=client, embeddings=embeddings)

    assert manager.recall("anything", AFRAID) == []
    embeddings.embed_query.assert_not_called()


def test_recall_searches_both_collections(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "dry soil today")
    manager.add_memory("dry soil again", CALM)

    assert sorted(summaries(manager.recall("dry soil", CALM))) == ["dry soil again", "dry soil today"]


def test_recall_drops_irrelevant(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "someone sang a song", conditions={"temperature": 15.0})

    assert manager.recall("dry soil", CALM, conditions={"temperature": 30.0}) == []


def test_mood_decides_between_equal_texts(manager: ChromaManager) -> None:
    manager.add_interaction(HAPPY, "watered by hand gently")
    manager.add_interaction(AFRAID, "watered by hand roughly")

    assert manager.recall("watered by hand", AFRAID, n=1)[0]["summary"] == "watered by hand roughly"
    assert manager.recall("watered by hand", HAPPY, n=1)[0]["summary"] == "watered by hand gently"


def test_similar_strong_mood_surfaces_a_memory_without_shared_words(manager: ChromaManager) -> None:
    manager.add_interaction(AFRAID, "pot fell over")

    assert summaries(manager.recall("bright light", AFRAID)) == ["pot fell over"]
    assert manager.recall("bright light", CALM) == []


def test_moods_as_strong_as_in_real_runs_bring_back_their_own_kind(manager: ChromaManager) -> None:
    manager.add_interaction(PadValues(pleasure=-0.4, arousal=0.2, dominance=-0.25), "pot fell over")
    manager.add_interaction(CALM, "quiet evening")
    manager.add_interaction(PadValues(pleasure=0.4, arousal=0.2, dominance=0.15), "sun came out")

    assert summaries(manager.recall("hello there", PadValues(pleasure=-0.3, arousal=0.15, dominance=-0.15))) == ["pot fell over"]


def test_similar_conditions_surface_a_memory_without_shared_words(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "leaves drooped", conditions={"temperature": 35.0, "humidity": 20.0})
    manager.add_interaction(CALM, "quiet evening", conditions={"temperature": 15.0, "humidity": 80.0})

    assert summaries(manager.recall("hello there", CALM, conditions={"temperature": 35.2, "humidity": 21.0})) == ["leaves drooped"]


def test_text_search_does_not_rank_emotional_memories_below_calm_ones(manager: ChromaManager) -> None:
    manager.add_interaction(PadValues(pleasure=-0.9, arousal=0.9, dominance=-0.9), "dry soil hurts")
    manager.add_interaction(CALM, "dry soil and also many other unrelated words here")

    found = manager.search_by_text("dry soil hurts", n=2)

    assert found[0]["summary"] == "dry soil hurts"
    assert found[0]["distance"] == pytest.approx(0.0, abs=1e-5)


def test_recall_reports_scores_and_respects_n(manager: ChromaManager) -> None:
    for number in range(4):
        manager.add_interaction(CALM, f"dry soil {number}")

    found = manager.recall("dry soil", CALM, n=2)

    assert len(found) == 2
    assert found[0]["relevance"] >= found[1]["relevance"] > 0
    assert found[0]["strength"] == pytest.approx(1.0, abs=0.01)
    assert manager.recall("dry soil", CALM, n=0) == []


# --- strength


def test_ordinary_memories_fade_before_intense_ones_and_are_not_deleted(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "dry soil ordinary")
    manager.add_interaction(AFRAID, "dry soil terrifying")
    later(weeks=2)
    assert len(manager.get_recent_interactions(5)) == 2
    later(days=120)

    assert summaries(manager.recall("dry soil", CALM)) == ["dry soil terrifying"]
    assert len(manager.get_recent_interactions(5)) == 2


def test_ordinary_memory_still_surfaces_after_weeks(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "dry soil")
    later(weeks=3)

    strength = manager.recall("dry soil", CALM)[0]["strength"]

    assert 0.1 < strength < 0.9


def test_recall_refreshes_and_slows_the_fading(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "dry soil")
    later(days=20)
    first = manager.recall("dry soil", CALM)[0]["strength"]
    later(days=40)
    second = manager.recall("dry soil", CALM)[0]["strength"]

    assert second > first  # same 20 day gap, but one recall more


def test_only_returned_memories_are_refreshed(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "dry soil")
    manager.add_interaction(CALM, "windy noise")
    later(days=30)
    manager.recall("dry soil", CALM)
    later(days=60)

    assert summaries(manager.recall("dry soil", CALM)) == ["dry soil"]
    assert manager.recall("windy noise", CALM) == []


def test_clock_set_back_does_not_break_strength(manager: ChromaManager) -> None:
    later(days=30)
    manager.add_interaction(CALM, "dry soil")
    later(days=0)

    assert manager.recall("dry soil", CALM)[0]["strength"] == pytest.approx(1.0)
    later(days=1)
    assert manager.recall("dry soil", CALM)[0]["strength"] < 1.0


def test_faded_memories_do_not_crowd_out_a_live_one(manager: ChromaManager, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.database.chroma_manager.TEXT_CANDIDATES", 2)
    for _ in range(3):
        manager.add_interaction(CALM, "dry soil")
    later(days=200)
    manager.add_interaction(CALM, "dry soil today")

    assert summaries(manager.search_by_text("dry soil")) == ["dry soil today"]


# --- old records


def test_old_records_are_readable_and_left_in_place(client: ClientAPI, name: str) -> None:
    old = client.create_collection(name, metadata={"dimension": LEGACY_TEXT_DIM + 3})
    old.add(
        ids=["interaction_12:00:00", "interaction_12:00:01"],
        documents=["dry soil", "no metadata extras"],
        metadatas=[
            {"time": "12:00:00", "emotionality": json.dumps(AFRAID), "summary": "dry soil"},
            {"time": "12:00:01", "emotionality": "not json", "summary": "no metadata extras"},
        ],
        embeddings=[[*AFRAID.values(), *WordEmbeddings().embed_query(text)] for text in ("dry soil", "no metadata extras")],
    )

    for _ in range(2):  # opening twice must not duplicate
        manager = ChromaManager(verbose=False, collection_name=name, client=client, embeddings=WordEmbeddings())
    found = manager.recall("dry soil", CALM)

    assert summaries(found) == ["dry soil"]
    assert found[0]["time"] == "12:00:00"
    assert found[0]["emotionality"] == AFRAID
    assert len(manager.get_recent_interactions(10)) == 2
    manager.add_interaction(CALM, "new")
    assert summaries(manager.get_recent_interactions(1)) == ["new"]
    assert client.get_collection(name).count() == 2


def test_record_without_any_metadata_is_readable(manager: ChromaManager) -> None:
    manager.collection.add(ids=["bare"], documents=["dry soil"], embeddings=[WordEmbeddings().embed_query("dry soil")])

    assert summaries(manager.recall("dry soil", CALM)) == ["dry soil"]
    assert summaries(manager.get_recent_interactions(1)) == ["dry soil"]


# --- tools


@pytest.fixture
def emodel() -> Mock:
    mock = Mock(spec=["get_pad", "get_highest_severity_event_pad", "get_most_severe_episode_description"])
    mock.get_pad.return_value = AFRAID.copy()
    mock.get_highest_severity_event_pad.return_value = AFRAID.copy()
    mock.get_most_severe_episode_description.return_value = "the pot was knocked over"
    return mock


def test_commit_to_memory_stores_and_can_be_found(manager: ChromaManager, emodel: Mock) -> None:
    tool = MemorizeTool(chroma_manager=manager, logger=logger, emotional_model=emodel)

    tool.invoke({"text": "Vito likes jazz"})

    assert tool.name == "commit_to_memory"
    assert "Vito likes jazz" in RememberTool(chroma_manager=manager, logger=logger).invoke({"query": "jazz"})
    assert "Vito likes jazz" in RememberSomethingSpecific(chroma_manager=manager, logger=logger).invoke({"query": "jazz"})
    assert "Vito likes jazz" in FullSearchTool(emotional_model=emodel, chroma_manager=manager, logger=logger).invoke({
        "occurrence": "jazz",
    })
    assert "Vito likes jazz" in EmotionalSearchTool(emotional_model=emodel, chroma_manager=manager, logger=logger).invoke({})


def test_recent_tool_lists_newest(manager: ChromaManager) -> None:
    manager.add_interaction(CALM, "old one")
    later(days=1)
    manager.add_interaction(CALM, "new one", felt="It was dull.")

    text = RecentInteractionsTool(chroma_manager=manager, logger=logger).invoke({"n": 1})

    assert "new one" in text
    assert "It was dull." in text
    assert "old one" not in text


def test_format_interactions_empty() -> None:
    assert format_interactions([]) == "No interactions to display."


# --- summaries


def reply(content: object) -> Mock:
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=content)  # type: ignore[arg-type]
    return llm


HISTORY: list[BaseMessage] = [SystemMessage(content="soil is dry"), AIMessage(content="I need water")]


def test_summary_has_two_parts_and_uses_the_mood(emodel: Mock) -> None:
    llm = reply('```json\n{"summary": "The soil was dry.", "felt": "I was scared."}\n```')

    result = summarize_chat_history(HISTORY, llm, emodel)

    assert result == {"summary": "The soil was dry.", "felt": "I was scared."}
    prompt = llm.invoke.call_args.args[0][0]
    prompt = prompt if isinstance(prompt, str) else prompt.content
    assert "frightened" in prompt
    assert "the pot was knocked over" in prompt
    assert "soil is dry" in prompt
    assert llm.invoke.call_count == 1


@pytest.mark.parametrize(
    ("content", "summary", "felt"),
    [
        ('Sure! {"summary": "Dry soil.", "felt": "Bad."} Done.', "Dry soil.", "Bad."),
        ("Summary: Dry soil.\nFelt: Bad.", "Dry soil.", "Bad."),
        ("**summary**: Dry soil.\n**felt**: Bad.", "Dry soil.", "Bad."),
        ([{"type": "text", "text": '{"summary": "Dry soil.", "felt": "Bad."}'}], "Dry soil.", "Bad."),
    ],
)
def test_summary_parsing(emodel: Mock, content: object, summary: str, felt: str) -> None:
    assert summarize_chat_history(HISTORY, reply(content), emodel) == {"summary": summary, "felt": felt}


@pytest.mark.parametrize(
    "content",
    ["Dry soil all day.", '{"summary": "Dry soil all day."}', '{"summary": "Dry soil all day.", "felt": 3}'],
)
def test_missing_felt_falls_back_to_the_mood(emodel: Mock, content: str) -> None:
    result = summarize_chat_history(HISTORY, reply(content), emodel)

    assert result["summary"] == "Dry soil all day."
    assert "frightened" in str(result["felt"])


@pytest.mark.parametrize("content", ["", "{}", '{"summary": ""'])
def test_unusable_reply_keeps_the_events(emodel: Mock, content: str) -> None:
    assert "soil is dry" in summarize_chat_history(HISTORY, reply(content), emodel)["summary"]


def test_no_felt_without_emotional_model() -> None:
    llm = reply('{"summary": "Dry soil.", "felt": "Bad."}')

    assert summarize_chat_history(HISTORY, llm, None) == {"summary": "Dry soil.", "felt": None}


def system(chroma: object, emodel: object, llm: object, count: int, keep: int = 4) -> SimpleNamespace:
    history = [HumanMessage(content=f"m{i}") if i % 2 == 0 else AIMessage(content=f"m{i}") for i in range(count)]
    return SimpleNamespace(
        chat_history=history,
        summarized_history=SystemMessage(content="start"),
        max_history=8,
        max_keep=keep,
        chroma_manager=chroma,
        agent=SimpleNamespace(profile=SimpleNamespace(llm=llm, emotional_model=emodel)),
        logger=logger,
        current_conditions={"temperature": 99.0},
    )


@pytest.mark.parametrize("keep", [4, 5, 0])
def test_each_message_is_summarised_exactly_once(emodel: Mock, keep: int) -> None:
    llm = reply('{"summary": "s", "felt": "f"}')
    monitoring = system(Mock(), emodel, llm, 0, keep)
    sent: list[BaseMessage] = []
    for i in range(0, 40, 2):
        turn = [HumanMessage(content=f"<{i}>"), AIMessage(content=f"<{i + 1}>")]
        sent += turn
        monitoring.chat_history += turn
        monitoring.chat_history, monitoring.summarized_history = manage_chat_history(monitoring)
        assert not monitoring.chat_history or isinstance(monitoring.chat_history[0], HumanMessage)

    prompts = "".join(str(call.args[0][0]) for call in llm.invoke.call_args_list)
    kept = [message.content for message in monitoring.chat_history]
    assert llm.invoke.call_count > 1
    for message in sent:
        assert prompts.count(message.content) == (0 if message.content in kept else 1)


def test_manage_stores_both_parts_with_mood_and_conditions(emodel: Mock) -> None:
    chroma = Mock()
    monitoring = system(chroma, emodel, reply('{"summary": "Facts.", "felt": "Awful."}'), 8)
    # m0 and m2 leave the history, m4 and m6 stay
    for index, conditions in {0: {"temperature": 30.0}, 2: {"temperature": 32.0, "humidity": 40.0}, 4: {"temperature": 5.0}}.items():
        monitoring.chat_history[index].additional_kwargs["conditions"] = conditions
    history, summary = manage_chat_history(monitoring)

    assert [message.content for message in history] == ["m4", "m5", "m6", "m7"]
    assert isinstance(summary, SystemMessage)
    assert "Facts." in str(summary.content)
    assert "Awful." in str(summary.content)
    chroma.add_interaction.assert_called_once_with(
        emotionality=AFRAID,
        summary="Facts.",
        felt="Awful.",
        conditions={"temperature": 31.0, "humidity": 40.0},
    )


def test_memory_feels_like_the_exchanges_that_leave_not_like_later_ones(emodel: Mock) -> None:
    """The mood is happy by now, but the exchanges that leave the history were frightening."""
    emodel.get_pad.return_value = HAPPY.copy()
    emodel.get_highest_severity_event_pad.return_value = HAPPY.copy()
    emodel.get_most_severe_episode_description.return_value = "watered at last"
    llm = reply('{"summary": "Facts."}')
    monitoring = system(Mock(), emodel, llm, 8)
    for index, mood, weighs in ((0, AFRAID, "the soil was dry"), (2, CALM, None), (4, HAPPY, "watered at last")):
        feeling = {"mood": mood, "strongest": mood, "weighs": weighs}
        monitoring.chat_history[index].additional_kwargs["feeling"] = feeling

    manage_chat_history(monitoring)

    stored = monitoring.chroma_manager.add_interaction.call_args.kwargs
    assert stored["emotionality"] == AFRAID
    assert stored["felt"] == f"I felt {pad_to_text(CALM).lower()}."
    prompt = str(llm.invoke.call_args.args[0][0].content)
    assert "the soil was dry" in prompt
    assert "watered at last" not in prompt


def test_manage_without_known_conditions(emodel: Mock) -> None:
    monitoring = system(Mock(), emodel, reply('{"summary": "Facts.", "felt": "Awful."}'), 8)
    manage_chat_history(monitoring)
    assert monitoring.chroma_manager.add_interaction.call_args.kwargs["conditions"] is None


def test_short_history_is_untouched(emodel: Mock) -> None:
    llm = reply("x")
    monitoring = system(Mock(), emodel, llm, 6)
    assert manage_chat_history(monitoring) == (monitoring.chat_history, monitoring.summarized_history)
    llm.invoke.assert_not_called()


def test_agent_without_memory_only_trims(emodel: Mock) -> None:
    llm = reply("x")
    monitoring = system(None, emodel, llm, 8)
    history, summary = manage_chat_history(monitoring)
    assert len(history) == 4
    assert summary.content == "start"
    llm.invoke.assert_not_called()


def test_memory_without_emotional_model_is_stored_as_neutral(manager: ChromaManager) -> None:
    manage_chat_history(system(manager, None, reply('{"summary": "Facts.", "felt": "x"}'), 8))
    stored = manager.get_recent_interactions(1)[0]
    assert stored["summary"] == "Facts."
    assert "felt" not in stored


# --- containers


def test_databases_keep_their_data_in_named_volumes() -> None:
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert services["chroma"]["image"] == f"ghcr.io/chroma-core/chroma:{chromadb.__version__}"
    for service, path in (("chroma", "/data"), ("db", "/var/lib/mysql")):
        volumes = dict(volume.split(":")[:2][::-1] for volume in services[service]["volumes"])
        assert volumes[path] in compose["volumes"]
