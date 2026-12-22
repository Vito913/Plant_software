"""Long-term memory of an agent, stored in ChromaDB.

Two collections are kept: summaries of past interactions, and memories the agent chose to keep.
Only the text is embedded. Mood, conditions and strength live in the metadata and are compared
separately, so none of them can distort the text similarity.

A memory works roughly like a human one:
- it surfaces through `recall` when the topic, the conditions or a strong mood resemble the present;
- it fades with the time since it was last recalled, more slowly when it was intense or recalled often;
- once faded below a floor it stops surfacing, but it is never deleted.
"""

from dataclasses import dataclass
import json
import logging
import math
from typing import TYPE_CHECKING, Any, Final
from uuid import uuid4

from chromadb import HttpClient
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_openai import OpenAIEmbeddings

from src.used_types import Embedding, PadValues, ProcessedInteraction, ProcessedResults
from src.utils.logging_config import get_component_logger
from src.utils.time_utils import get_time

if TYPE_CHECKING:
    from chromadb import Collection
    from chromadb.api import ClientAPI
    from langchain_core.embeddings import Embeddings

SECONDS_PER_DAY: Final[float] = 86_400.0

# Fading
BASE_HALF_LIFE_DAYS: Final[float] = 14.0  # a neutral memory that was never recalled
INTENSITY_HALF_LIFE_FACTOR: Final[float] = 8.0  # half-life multiplier at full emotional intensity
RECALL_HALF_LIFE_GAIN: Final[float] = 0.5  # added to the half-life multiplier per counted recall
MAX_COUNTED_RECALLS: Final[int] = 8
RECALL_SPACING_DAYS: Final[float] = 1.0  # recalls closer together refresh, but count once
STRENGTH_FLOOR: Final[float] = 0.1  # weaker memories do not surface

# Relevance: the weights of the three kinds of similarity
TEXT_WEIGHT: Final[float] = 0.45
MOOD_WEIGHT: Final[float] = 0.30
CONDITIONS_WEIGHT: Final[float] = 0.25
# One of these has to be reached for a memory to surface at all
TEXT_CUE: Final[float] = 0.3
MOOD_CUE: Final[float] = 0.6
CONDITIONS_CUE: Final[float] = 0.9
# How far a completely faded memory is ranked down
FADED_RANK_FACTOR: Final[float] = 0.5

# Moods in the saved runs have a PAD length of about 0.3, and rarely above 0.5
MAX_MOOD_DISTANCE: Final[float] = 1.0  # PAD distance at which two moods have nothing in common
STRONG_MOOD: Final[float] = 0.5  # PAD length from which the present mood pulls on memories with full force
# Difference at which two readings have nothing in common; other readings are compared relative to their size
CONDITION_RANGES: Final[dict[str, float]] = {"temperature": 10.0, "humidity": 30.0, "soil_moisture": 30.0}

TEXT_CANDIDATES: Final[int] = 100
COPY_BATCH_SIZE: Final[int] = 200
LEGACY_EMOTION_DIM: Final[int] = 3  # old vectors started with the PAD values


@dataclass
class _StoredMemory:
    """One record of a collection together with what fading needs."""

    collection: "Collection"
    entry: ProcessedInteraction
    timestamp: float | None
    last_recalled: float | None
    recall_count: int


def emotional_intensity(emotionality: PadValues | None) -> float:
    """Return how strong a mood is, from 0 (neutral) to 1, whichever direction it points."""
    if not emotionality:
        return 0.0
    return min(1.0, math.hypot(emotionality["pleasure"], emotionality["arousal"], emotionality["dominance"]))


def mood_similarity(first: PadValues, second: PadValues) -> float:
    """Return how alike two moods are, from 0 to 1."""
    distance = math.dist(
        (first["pleasure"], first["arousal"], first["dominance"]),
        (second["pleasure"], second["arousal"], second["dominance"]),
    )
    return max(0.0, 1.0 - distance / MAX_MOOD_DISTANCE)


def conditions_similarity(first: dict[str, float] | None, second: dict[str, float] | None) -> float | None:
    """Return how alike two sets of readings are, from 0 to 1, or None when they share no reading."""
    shared = (first or {}).keys() & (second or {}).keys()
    if not first or not second or not shared:
        return None
    total = 0.0
    for key in shared:
        span = CONDITION_RANGES.get(key) or max(abs(first[key]), abs(second[key]), 1.0)
        total += max(0.0, 1.0 - abs(first[key] - second[key]) / span)
    return total / len(shared)


def half_life_days(emotionality: PadValues | None, recall_count: int) -> float:
    """Return after how many days without recall a memory has lost half its strength."""
    intensity_factor = INTENSITY_HALF_LIFE_FACTOR ** emotional_intensity(emotionality)
    recall_factor = 1.0 + RECALL_HALF_LIFE_GAIN * min(recall_count, MAX_COUNTED_RECALLS)
    return BASE_HALF_LIFE_DAYS * intensity_factor * recall_factor


def _parse_json_dict(value: object) -> dict[str, float]:
    """Read a dictionary of numbers from metadata; anything unreadable counts as absent."""
    try:
        parsed = json.loads(str(value)) if value else {}
        return {str(key): float(number) for key, number in parsed.items()}
    except (AttributeError, TypeError, ValueError):
        return {}


class ChromaManager:
    """Stores an agent's memories and finds the ones that matter now."""

    def __init__(
        self,
        verbose: bool,
        collection_name: str,
        host: str = "chroma",
        port: int = 8000,
        *,
        client: "ClientAPI | None" = None,
        embeddings: "Embeddings | None" = None,
    ) -> None:
        """Open the agent's collections, creating them when needed.

        Args:
            verbose: Whether to enable verbose logging
            collection_name: Base name of the agent's collections
            host: Hostname of the ChromaDB server
            port: Port number of the ChromaDB server
            client: Chroma client to use instead of connecting to the server
            embeddings: Embedding model to use instead of OpenAI's
        """
        self.logger = get_component_logger(
            "chroma",
            name="manager",
            level=logging.DEBUG if verbose else logging.INFO,
        )
        self.client: ClientAPI = client or HttpClient(host=host, port=port, settings=Settings(allow_reset=True))
        self.embeddings: Embeddings = embeddings or OpenAIEmbeddings(model="text-embedding-3-small")

        # "_v2" holds text-only vectors. Collections without it mixed the mood into the vector.
        self.collection = self._open_collection(legacy_name=collection_name)
        self.memory_collection = self._open_collection(legacy_name=f"{collection_name}_memories")
        self.logger.debug("Opened collections for '%s'", collection_name)

    def _open_collection(self, legacy_name: str) -> "Collection":
        """Open the current version of a collection and bring over records of the old version."""
        collection = self.client.get_or_create_collection(name=f"{legacy_name}_v2", metadata={"hnsw:space": "cosine"})
        try:
            legacy = self.client.get_collection(name=legacy_name)
        except NotFoundError:
            return collection
        self._copy_legacy_records(legacy, collection)
        return collection

    def _copy_legacy_records(self, legacy: "Collection", collection: "Collection") -> None:
        """Copy old records that are not in the new collection yet. The old collection is only read."""
        present = set(collection.get(include=[])["ids"])
        missing = [record_id for record_id in legacy.get(include=[])["ids"] if record_id not in present]
        now = get_time().timestamp()
        for start in range(0, len(missing), COPY_BATCH_SIZE):
            records = legacy.get(ids=missing[start : start + COPY_BATCH_SIZE], include=["metadatas", "documents", "embeddings"])
            # Their date was never stored, so they start fading from the moment they are copied
            collection.add(
                ids=records["ids"],
                documents=records["documents"],
                metadatas=[{**(metadata or {}), "last_recalled": now} for metadata in records["metadatas"] or []],
                embeddings=[list(vector[LEGACY_EMOTION_DIM:]) for vector in records["embeddings"]],  # type: ignore[union-attr]
            )
        if missing:
            self.logger.info("Copied %d old records from '%s'", len(missing), legacy.name)

    # Storing

    def add_interaction(
        self,
        emotionality: PadValues,
        summary: str,
        *,
        felt: str | None = None,
        conditions: dict[str, float] | None = None,
    ) -> None:
        """Store the summary of an interaction.

        Args:
            emotionality: Mood that belongs to the interaction
            summary: Factual account of what happened
            felt: How it felt, in the agent's own words
            conditions: Sensor readings at the time
        """
        self._store(self.collection, "interaction", summary, emotionality, felt, conditions)

    def add_memory(
        self,
        summary: str,
        emotionality: PadValues,
        *,
        felt: str | None = None,
        conditions: dict[str, float] | None = None,
    ) -> None:
        """Store something the agent chose to remember. Same arguments as `add_interaction`."""
        self._store(self.memory_collection, "memory", summary, emotionality, felt, conditions)

    def _store(
        self,
        collection: "Collection",
        prefix: str,
        summary: str,
        emotionality: PadValues,
        felt: str | None,
        conditions: dict[str, float] | None,
    ) -> None:
        now = get_time()
        metadata: dict[str, Any] = {
            "time": now.isoformat(timespec="seconds"),
            "timestamp": now.timestamp(),
            "last_recalled": now.timestamp(),
            "recall_count": 0,
            "emotionality": json.dumps({key: float(value) for key, value in emotionality.items()}),  # type: ignore[arg-type]
            "summary": summary,
        }
        if felt:
            metadata["felt"] = felt
        if conditions:
            metadata["conditions"] = json.dumps({key: float(value) for key, value in conditions.items()})
        collection.add(
            ids=[f"{prefix}_{now.isoformat(timespec='seconds')}_{uuid4().hex}"],
            documents=[summary],
            metadatas=[metadata],
            embeddings=[self.embeddings.embed_query(summary)],
        )
        self.logger.info("Stored %s: %s", prefix, summary)

    # Finding

    def recall(
        self,
        query_text: str,
        emotionality: PadValues,
        n: int = 3,
        *,
        conditions: dict[str, float] | None = None,
    ) -> ProcessedResults:
        """Return the memories that the present situation or mood brings back, best first.

        A memory surfaces when its text or conditions resemble the present, or when the present
        mood is strong and it carries a similar one. What surfaces is refreshed. The reported
        `strength` is the one the memory had before that.

        Args:
            query_text: Description of what is happening now
            emotionality: Current mood
            n: Maximum number of memories to return
            conditions: Current sensor readings

        Returns:
            At most n memories from both collections, or an empty list
        """
        memories = self._load(self.collection) + self._load(self.memory_collection)
        self._score_text(memories, query_text)
        mood_pull = min(1.0, emotional_intensity(emotionality) / STRONG_MOOD)

        found: list[_StoredMemory] = []
        for memory in memories:
            entry = memory.entry
            text = max(0.0, 1.0 - entry.get("distance", 1.0))
            mood = mood_pull * mood_similarity(entry["emotionality"], emotionality) if "emotionality" in entry else 0.0
            surroundings = conditions_similarity(entry.get("conditions"), conditions)
            if text < TEXT_CUE and mood < MOOD_CUE and (surroundings or 0.0) < CONDITIONS_CUE:
                continue
            score = TEXT_WEIGHT * text + MOOD_WEIGHT * mood
            if surroundings is None:  # unknown conditions count neither for nor against a memory
                score /= TEXT_WEIGHT + MOOD_WEIGHT
            else:
                score += CONDITIONS_WEIGHT * surroundings
            entry["relevance"] = score * (FADED_RANK_FACTOR + (1.0 - FADED_RANK_FACTOR) * entry["strength"])
            found.append(memory)

        found.sort(key=lambda memory: memory.entry["relevance"], reverse=True)
        return self._refresh(found[: max(n, 0)])

    def search_by_text(self, query_text: str, n: int = 3, *, include_memories: bool = False) -> ProcessedResults:
        """Return the interactions closest in text, optionally together with explicitly kept memories."""
        collections = [self.collection, self.memory_collection] if include_memories else [self.collection]
        return self._closest_text(collections, query_text, n)

    def get_memories(self, query_text: str, n: int = 3) -> ProcessedResults:
        """Return the explicitly kept memories closest in text."""
        return self._closest_text([self.memory_collection], query_text, n)

    def search_by_emotionality(self, emotionality: PadValues, n: int = 3) -> ProcessedResults:
        """Return the interactions and memories whose mood is closest to the given one."""
        memories = [memory for memory in self._load(self.collection) + self._load(self.memory_collection) if "emotionality" in memory.entry]
        memories.sort(key=lambda memory: mood_similarity(memory.entry["emotionality"], emotionality), reverse=True)
        return self._refresh(memories[: max(n, 0)])

    def get_recent_interactions(self, n: int = 5) -> ProcessedResults:
        """Return the n most recent interactions, newest first, however faded they are.

        Interactions dated after the current time (a simulation that was restarted) come after those,
        and old records without a date come last.
        """
        now = get_time().timestamp()

        def recency(memory: _StoredMemory) -> tuple[bool, bool, float]:
            timestamp = memory.timestamp
            return (timestamp is not None and timestamp <= now, timestamp is not None, timestamp or 0.0)

        # Insertion order decides between equal times
        memories = sorted(self._load(self.collection, faded=True), key=recency)
        return [memory.entry for memory in reversed(memories)][: max(n, 0)]

    def _closest_text(self, collections: "list[Collection]", query_text: str, n: int) -> ProcessedResults:
        memories = [memory for collection in collections for memory in self._load(collection)]
        self._score_text(memories, query_text)
        memories = [memory for memory in memories if "distance" in memory.entry]
        memories.sort(key=lambda memory: memory.entry["distance"])
        return self._refresh(memories[: max(n, 0)])

    def _load(self, collection: "Collection", *, faded: bool = False) -> list[_StoredMemory]:
        """Read a collection without its vectors, leaving out faded memories unless asked for."""
        records = collection.get(include=["metadatas", "documents"])
        documents = records["documents"] or []
        metadatas = records["metadatas"] or []
        now = get_time().timestamp()
        memories: list[_StoredMemory] = []
        for record_id, document, metadata in zip(records["ids"], documents, metadatas, strict=True):
            memory = self._read_record(collection, record_id, document, dict(metadata or {}))
            memory.entry["strength"] = self._strength(memory, now)
            if faded or memory.entry["strength"] >= STRENGTH_FLOOR:
                memories.append(memory)
        return memories

    @staticmethod
    def _read_record(collection: "Collection", record_id: str, document: str | None, metadata: dict[str, Any]) -> _StoredMemory:
        """Build a memory from a record; everything except the id may be missing."""
        time = metadata.get("time")
        entry: ProcessedInteraction = {
            "id": record_id,
            "summary": document,
            "time": str(time) if time else None,
        }
        mood = _parse_json_dict(metadata.get("emotionality"))
        if mood.keys() >= {"pleasure", "arousal", "dominance"}:
            entry["emotionality"] = PadValues(pleasure=mood["pleasure"], arousal=mood["arousal"], dominance=mood["dominance"])
        if felt := metadata.get("felt"):
            entry["felt"] = str(felt)
        if conditions := _parse_json_dict(metadata.get("conditions")):
            entry["conditions"] = conditions
        return _StoredMemory(
            collection=collection,
            entry=entry,
            timestamp=metadata.get("timestamp"),
            last_recalled=metadata.get("last_recalled", metadata.get("timestamp")),
            recall_count=int(metadata.get("recall_count", 0)),
        )

    @staticmethod
    def _strength(memory: _StoredMemory, now: float) -> float:
        """Return what is left of a memory, from 1 to 0. A clock that was set back does not strengthen it."""
        if memory.last_recalled is None:
            return 1.0
        days = max(0.0, now - memory.last_recalled) / SECONDS_PER_DAY
        return float(0.5 ** (days / half_life_days(memory.entry.get("emotionality"), memory.recall_count)))

    def _score_text(self, memories: list[_StoredMemory], query_text: str) -> None:
        """Set the cosine distance to the query on the memories that are among the closest."""
        if not memories or not query_text.strip():
            return
        query: Embedding = self.embeddings.embed_query(query_text)
        by_id = {memory.entry["id"]: memory for memory in memories}
        for collection in {memory.collection.name: memory.collection for memory in memories}.values():
            results = collection.query(
                query_embeddings=[query],
                n_results=TEXT_CANDIDATES,
                ids=[memory.entry["id"] for memory in memories if memory.collection.name == collection.name],
                include=["distances"],
            )
            for record_id, distance in zip(results["ids"][0], (results["distances"] or [[]])[0], strict=True):
                if record_id in by_id:
                    by_id[record_id].entry["distance"] = float(distance)

    def _refresh(self, memories: list[_StoredMemory]) -> ProcessedResults:
        """Restore the strength of memories that were just recalled and return their contents."""
        now = get_time().timestamp()
        for memory in memories:
            spaced = memory.last_recalled is None or now - memory.last_recalled >= RECALL_SPACING_DAYS * SECONDS_PER_DAY
            memory.collection.update(
                ids=[memory.entry["id"]],
                metadatas=[{"last_recalled": now, "recall_count": memory.recall_count + int(spaced)}],
            )
        self.logger.debug("Recalled %d memories", len(memories))
        return [memory.entry for memory in memories]
