"""ChromaManager for handling interactions storage and retrieval with ChromaDB.

This module provides a way to store and query interaction records with combined
text and emotion embeddings. It uses ChromaDB as the vector store backend and
OpenAI embeddings to convert text to vector representations.

Each interaction includes:
- Text content (summary)
- Emotional context (PAD: Pleasure, Arousal, Dominance values)
- Timestamp

The module supports various query methods:
- Retrieving recent interactions by time
- Finding similar interactions by emotional content
- Searching by text content
- Combined text and emotion similarity search
"""

import json
import logging
from typing import TYPE_CHECKING, Final, cast

from chromadb import HttpClient
from chromadb.api.types import GetResult, IncludeEnum, QueryResult
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings

from src.helpers.time_helpers import get_formatted_time
from src.used_types import Embedding, PadValues, ProcessedInteraction, ProcessedResults
from src.utils.logging_config import get_component_logger

if TYPE_CHECKING:
    from chromadb.api import ClientAPI


class ChromaManager:
    """Manages embedding storage and retrieval for agent interactions.

    Combines text embeddings with emotional state data (PAD values) in a Chroma database.
    Provides methods to add and search for interactions by text, emotion, or both.
    """

    def __init__(
        self,
        verbose: bool,
        collection_name: str,
        host: str = "chroma",
        port: int = 8000,
    ) -> None:
        """Initialize the ChromaManager with the specified collection and settings.

        Args:
            collection_name: Name of the collection to use (default: "agent_interactions")
            host: Hostname for the ChromaDB server (default: "chroma")
            port: Port number for the ChromaDB server (default: 8000)
            verbose: Whether to enable verbose logging (default: False)
        """
        # Initialize logger and ChromaDB client
        self.logger = get_component_logger(
            "chroma",
            name="manager",
            level=logging.DEBUG if verbose else logging.INFO,
        )

        self.logger.debug(
            "Initializing ChromaManager with collection '%s' at %s:%d",
            collection_name,
            host,
            port,
        )

        self.client: ClientAPI = HttpClient(host=host, port=port, settings=Settings(allow_reset=True))

        # Get the embedding dimension from OpenAI model
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.text_embedding_dim: Final[int] = 1536  # OpenAI's embedding dimension
        self.emotion_dim: Final[int] = 3  # PAD values dimension
        self.total_dim: Final[int] = self.text_embedding_dim + self.emotion_dim

        # Create collection with combined dimension size
        self.logger.debug(
            "Creating or retrieving collection '%s' with dimension %d",
            collection_name,
            self.total_dim,
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"dimension": self.total_dim},
        )
        # Add a separate collection for explicit agent memories
        self.memory_collection = self.client.get_or_create_collection(
            name=f"{collection_name}_memories",
            metadata={"dimension": self.total_dim},
        )
        self.logger.debug("ChromaManager initialization complete")

    @staticmethod
    def emotionality_to_embedding(emotionality: PadValues) -> Embedding:
        """Convert PAD values to a normalized embedding."""
        return [
            emotionality["pleasure"],
            emotionality["arousal"],
            emotionality["dominance"],
        ]

    def combine_embeddings(self, emotion_embedding: Embedding, text_embedding: Embedding) -> Embedding:
        """Combine emotion and text embeddings into a single vector.

        Args:
            emotion_embedding: PAD values converted to a normalized embedding
            text_embedding: Text content converted to a vector embedding
        """
        if len(emotion_embedding) != self.emotion_dim:
            msg = f"Invalid emotion embedding dimension: {len(emotion_embedding)} (expected {self.emotion_dim})"
            self.logger.error(msg)
            raise ValueError(msg)
        if len(text_embedding) != self.text_embedding_dim:
            msg = f"Invalid text embedding dimension: {len(text_embedding)} (expected {self.text_embedding_dim})"
            self.logger.error(msg)
            raise ValueError(msg)
        final_embedding = emotion_embedding + text_embedding
        if len(final_embedding) != self.total_dim:
            msg = f"Invalid combined embedding dimension: {len(final_embedding)} (expected {self.total_dim})"
            self.logger.error(msg=msg)
            raise ValueError(msg)

        return final_embedding

    def add_interaction(self, emotionality: PadValues, summary: str) -> None:
        """Add an interaction with combined emotion and text embeddings.

        Args:
            time: Timestamp for the interaction
            emotionality: Emotional state values (PAD: Pleasure, Arousal, Dominance)
            summary: Text summary of the interaction
        """
        time = get_formatted_time()
        self.logger.debug("Adding interaction at time %s with summary: %s", time, summary)

        # Generate embeddings
        text_embedding = self.embeddings.embed_query(text=summary)
        emotion_embedding = self.emotionality_to_embedding(emotionality=emotionality)

        combined_embedding = self.combine_embeddings(
            emotion_embedding=emotion_embedding,
            text_embedding=text_embedding,
        )
        try:
            # Add to collection
            self.collection.add(
                metadatas=[
                    {
                        "time": time,
                        "emotionality": json.dumps(emotionality),
                        "summary": summary,
                    },
                ],
                documents=[summary],
                embeddings=combined_embedding,
                ids=[f"interaction_{time}"],
            )
            self.logger.info("Successfully added interaction: %s", summary)
        except ValueError:
            self.logger.exception("Failed to add interaction: %s", summary)

    def get_recent_interactions(self, n: int = 5) -> ProcessedResults:
        """Get the n most recent interactions."""
        results: GetResult = self.collection.get(limit=n)

        interactions: ProcessedResults = []
        for i in range(len(results["ids"])):
            metadata = results["metadatas"][i] if results["metadatas"] else {}  # type: ignore
            emotionality = metadata.get("emotionality", "{}")
            time_value = metadata.get("time")
            self.logger.debug(
                "Processing interaction %d with ID: %s, time: %s",
                i,
                results["ids"][i],
                time_value,
            )

            interaction: ProcessedInteraction = {
                "id": results["ids"][i],
                "summary": results["documents"][i] if results["documents"] else None,  # type: ignore
                "time": str(time_value),
            }
            if emotionality != "{}":
                interaction["emotionality"] = cast("PadValues", json.loads(str(emotionality)))
                self.logger.debug("Added emotionality data to interaction: %s", emotionality)
            interactions.append(interaction)

        return interactions

    def search_by_emotionality(self, emotionality: PadValues, n: int = 3) -> ProcessedResults:
        """Search for similar interactions by emotional state."""
        self.logger.debug("Searching for %d interactions by emotionality: %s", n, emotionality)

        # Create query vector with emotion values and zero-padded text embedding
        emotion_embedding = self.emotionality_to_embedding(emotionality=emotionality)
        text_padding = [0.0] * self.text_embedding_dim
        query_embedding = self.combine_embeddings(emotion_embedding=emotion_embedding, text_embedding=text_padding)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
        )
        self.logger.debug("Query returned %d results", len(results["ids"][0]) if results["ids"] else 0)

        return self._process_query_results(results)

    def search_by_text(self, query_text: str, n: int = 3) -> ProcessedResults:
        """Search for similar interactions by text content."""
        self.logger.debug("Searching for %d interactions by text: %s", n, query_text)

        # Create query vector with zero emotion values and text embedding
        emotion_padding = [0.0] * self.emotion_dim
        text_embedding = self.embeddings.embed_query(query_text)
        query_embedding = self.combine_embeddings(emotion_embedding=emotion_padding, text_embedding=text_embedding)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
        )
        self.logger.debug("Query returned %d results", len(results["ids"][0]) if results["ids"] else 0)

        return self._process_query_results(results)

    def search_by_text_and_emotion(self, query_text: str, emotionality: PadValues, n: int = 3) -> ProcessedResults:
        """Search for similar interactions by both text and emotional state."""
        self.logger.debug(
            "Searching for %d interactions by text and emotion: %s, %s",
            n,
            query_text,
            emotionality,
        )

        emotion_embedding = self.emotionality_to_embedding(emotionality)

        text_embedding = self.embeddings.embed_query(query_text)

        query_embedding = self.combine_embeddings(emotion_embedding, text_embedding)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=[IncludeEnum.metadatas, IncludeEnum.documents],
        )
        self.logger.debug("Query returned %d results", len(results["ids"][0]) if results["ids"] else 0)

        return self._process_query_results(results)

    def _process_query_results(self, results: QueryResult) -> ProcessedResults:
        """Process query results into a standardized format.

        Args:
            results (QueryResult): Results from a Chroma query operation

        Returns:
            list[dict[str, Any]]: List of processed interaction dictionaries
        """
        self.logger.debug("Processing query results")
        interactions: ProcessedResults = []
        if not results or not results["ids"]:
            self.logger.debug("No results to process")
            return interactions

        results_count = len(results["ids"][0])

        for i in range(results_count):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            emotionality = metadata.get("emotionality")
            time_value = metadata.get("time")
            doc_id = results["ids"][0][i]

            interaction: ProcessedInteraction = {
                "id": doc_id,
                "summary": results["documents"][0][i] if results["documents"] else None,
                "time": cast("str | None", time_value),
            }

            # Add distance if it was included in the query results
            if results["distances"]:
                distance = results["distances"][0][i]
                interaction["distance"] = distance
                self.logger.debug("Added distance %f to result", distance)

            # Parse emotionality JSON if present
            if emotionality:
                try:
                    interaction["emotionality"] = cast("PadValues", json.loads(str(emotionality)))
                except json.JSONDecodeError:
                    self.logger.exception("Error decoding emotionality metadata: %s", emotionality)
            else:
                self.logger.warning("Emotionality metadata not found in query results")

            interactions.append(interaction)

        self.logger.debug("Processed %d interactions from query results", len(interactions))
        return interactions

    def add_memory(self, summary: str, emotionality: PadValues) -> None:
        """Add an explicit memory to the memory collection."""
        time = get_formatted_time()
        self.logger.debug("Adding memory at time %s with summary: %s", time, summary)
        text_embedding = self.embeddings.embed_query(text=summary)
        emotion_embedding = self.emotionality_to_embedding(emotionality=emotionality)
        combined_embedding = self.combine_embeddings(
            emotion_embedding=emotion_embedding,
            text_embedding=text_embedding,
        )
        try:
            self.memory_collection.add(
                metadatas=[
                    {
                        "time": time,
                        "emotionality": json.dumps(emotionality),
                        "summary": summary,
                    },
                ],
                documents=[summary],
                embeddings=combined_embedding,
                ids=[f"memory_{time}"],
            )
            self.logger.info("Successfully added memory: %s", summary)
        except ValueError:
            self.logger.exception("Failed to add memory: %s", summary)

    def get_memories(self, query_text: str, n: int = 3) -> ProcessedResults:
        """Get memories related to a specific query."""
        self.logger.debug("Searching for %d memories by text: %s", n, query_text)
        emotion_padding = [0.0] * self.emotion_dim
        text_embedding = self.embeddings.embed_query(query_text)
        query_embedding = self.combine_embeddings(emotion_embedding=emotion_padding, text_embedding=text_embedding)

        results = self.memory_collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=[IncludeEnum.documents],
        )
        self.logger.debug("Query returned %d results", len(results["ids"][0]) if results["ids"] else 0)

        return self._process_query_results(results)
