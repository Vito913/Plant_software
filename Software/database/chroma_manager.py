from chromadb import Collection, HttpClient
from chromadb.config import Settings
import logging
import json
from typing import Any, Sequence
from langchain_openai import OpenAIEmbeddings
from chromadb.api.types import GetResult, QueryResult

from used_types import PadValues

logger = logging.getLogger(__name__)


class ChromaManager:
    def __init__(
        self,
        host: str = "chroma",
        port: int = 8000,
        collection_name: str = "agent_interactions",
    ) -> None:
        self.client = HttpClient(
            host=host, port=port, settings=Settings(allow_reset=True)
        )

        # Get the embedding dimension from OpenAI model
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.text_embedding_dim = 1536  # OpenAI's embedding dimension
        self.emotion_dim = 3  # PAD values dimension
        self.total_dim = self.text_embedding_dim + self.emotion_dim

        # Create collection with combined dimension size
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"dimension": self.total_dim}
        )
        logger.info(f"Initialized ChromaDB collection with dimension {self.total_dim}")

    def emotionality_to_embedding(self, emotionality: PadValues) -> list[float]:
        """Convert PAD values to a normalized embedding."""
        return [
            float(emotionality.get("pleasure", 0.0)),
            float(emotionality.get("arousal", 0.0)),
            float(emotionality.get("dominance", 0.0)),
        ]

    def combine_embeddings(
        self, emotion_embedding: list[float], text_embedding: list[float]
    ) -> list[float]:
        """Combine emotion and text embeddings into a single vector."""
        # Ensure emotion embedding is exactly 3 dimensions
        if len(emotion_embedding) != self.emotion_dim:
            raise ValueError(
                f"Emotion embedding must be exactly {self.emotion_dim} dimensions"
            )

        # Ensure text embedding is the correct dimension
        if len(text_embedding) != self.text_embedding_dim:
            raise ValueError(
                f"Text embedding must be exactly {self.text_embedding_dim} dimensions"
            )

        # Combine embeddings: emotion first, then text
        return emotion_embedding + text_embedding

    def add_interaction(self, time: str, emotionality: PadValues, summary: str) -> None:
        """Add an interaction with combined emotion and text embeddings."""

        # Generate embeddings
        emotion_embedding: list[float] = self.emotionality_to_embedding(emotionality)
        text_embedding: list[float] = self.embeddings.embed_query(summary)

        # Add dimension validation
        if len(text_embedding) != self.text_embedding_dim:
            raise ValueError(
                f"Text embedding dimension mismatch. Expected {self.text_embedding_dim}, got {len(text_embedding)}"
            )

        # Combine embeddings
        combined_embedding: Sequence[float] = self.combine_embeddings(
            emotion_embedding, text_embedding
        )

        # Verify final dimension
        if len(combined_embedding) != self.total_dim:
            raise ValueError(
                f"Combined embedding dimension mismatch. Expected {self.total_dim}, got {len(combined_embedding)}"
            )

        # Add to collection
        self.collection.add(
            metadatas=[
                {
                    "time": time,
                    "emotionality": json.dumps(emotionality),
                    "summary": summary,
                }
            ],
            documents=[summary],
            embeddings=combined_embedding,
            ids=[f"interaction_{time}"],
        )
        logger.info(f"Successfully added interaction: {time}")

    def get_recent_interactions(self, n: int = 5) -> list[dict[str, Any]]:
        """Get the n most recent interactions."""
        results = self.collection.get(limit=n, include=["metadatas", "documents"])

        return self._process_results_get_results(results)

    def search_by_emotionality(
        self, emotionality: PadValues, n: int = 3
    ) -> list[dict[str, Any]]:
        """Search for similar interactions by emotional state."""
        # Create query vector with emotion values and zero-padded text embedding
        emotion_embedding: list[float] = self.emotionality_to_embedding(
            emotionality=emotionality
        )
        text_padding: list[float] = [0.0] * self.text_embedding_dim
        query_embedding: Sequence[float] = self.combine_embeddings(
            emotion_embedding=emotion_embedding, text_embedding=text_padding
        )

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=["metadatas", "documents"],
        )
        return self._process_query_results(results)

    def search_by_text(self, query_text: str, n: int = 3) -> list[dict[str, Any]]:
        """Search for similar interactions by text content."""
        # Create query vector with zero emotion values and text embedding
        emotion_padding: list[float] = [0.0] * self.emotion_dim
        text_embedding: list[float] = self.embeddings.embed_query(text=query_text)
        query_embedding: Sequence[float] = self.combine_embeddings(
            emotion_embedding=emotion_padding, text_embedding=text_embedding
        )

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=["metadatas", "documents", "distances"],
        )
        return self._process_query_results(results)

    def search_by_text_and_emotion(
        self, query_text: str, emotionality: PadValues, n: int = 3
    ) -> list[dict[str, Any]]:
        """Search for similar interactions by both text and emotional state."""
        emotion_embedding: list[float] = self.emotionality_to_embedding(emotionality)
        text_embedding: list[float] = self.embeddings.embed_query(query_text)
        query_embedding: Sequence[float] = self.combine_embeddings(
            emotion_embedding, text_embedding
        )

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=["metadatas", "documents"],
        )
        return self._process_query_results(results)

    def _process_results_get_results(self, results: GetResult) -> list[dict[str, Any]]:
        """Process query results into a standardized format."""
        interactions = []

        for i in range(len(results["ids"])):
            metadata = results["metadatas"][i] if results["metadatas"] else {}
            emotionality = metadata.get("emotionality", "{}")
            interaction = {
                "id": results["ids"][i],
                "summary": results["documents"][i] if results["documents"] else None,
                "time": metadata.get("time"),
            }
            if emotionality != "{}":
                interaction["emotionality"] = json.loads(str(emotionality))
            interactions.append(interaction)
        return interactions

    def _process_query_results(self, results: QueryResult) -> list[dict[str, Any]]:
        """Process query results into a standardized format.

        Args:
            results (QueryResult): Results from a Chroma query operation

        Returns:
            list[dict[str, Any]]: List of processed interaction dictionaries
        """
        interactions: list[dict[str, Any]] = []
        if not results or not results["ids"]:
            return interactions

        # Query results come in a list of lists, so we need to process the first (and typically only) query result
        for i in range(len(results["ids"][0])):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            emotionality = metadata.get("emotionality", "{}")

            interaction = {
                "id": results["ids"][0][i],
                "summary": results["documents"][0][i] if results["documents"] else None,
                "time": metadata.get("time"),
            }

            # Add distance if it was included in the query results
            if "distances" in results and results["distances"]:
                interaction["distance"] = results["distances"][0][i]

            # Parse emotionality JSON if present
            if emotionality != "{}":
                try:
                    interaction["emotionality"] = json.loads(str(emotionality))
                except json.JSONDecodeError:
                    logger.warning(
                        f"Error decoding emotionality metadata: {emotionality}"
                    )
            else:
                logger.warning("Emotionality metadata not found in query results")
            interactions.append(interaction)

        return interactions

    def get_instance(self) -> Collection:
        return self.collection
