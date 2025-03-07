import json
import logging
from typing import Final, cast

from chromadb import HttpClient
from chromadb.api import ClientAPI
from chromadb.api.types import GetResult, IncludeEnum, QueryResult
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings

from src.used_types import PadValues, ProcessedInteraction, ProcessedResults
from src.utils.logging_config import get_component_logger

type Embedding = list[float]


class ChromaManager:
    def __init__(
        self,
        collection_name: str = "agent_interactions",
        host: str = "chroma",
        port: int = 8000,
    ) -> None:
        self.logger = get_component_logger("database", "chroma", level=logging.INFO)
        self.client: ClientAPI = HttpClient(host=host, port=port, settings=Settings(allow_reset=True))

        # Get the embedding dimension from OpenAI model
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.text_embedding_dim: Final[int] = 1536  # OpenAI's embedding dimension
        self.emotion_dim: Final[int] = 3  # PAD values dimension
        self.total_dim: Final[int] = self.text_embedding_dim + self.emotion_dim

        # Create collection with combined dimension size
        self.collection = self.client.get_or_create_collection(name=collection_name, metadata={"dimension": self.total_dim})

    def emotionality_to_embedding(self, emotionality: PadValues) -> Embedding:
        """Convert PAD values to a normalized embedding."""
        return [emotionality["pleasure"], emotionality["arousal"], emotionality["dominance"]]

    def combine_embeddings(self, emotion_embedding: Embedding, text_embedding: Embedding) -> Embedding:
        """Combine emotion and text embeddings into a single vector."""
        # Ensure emotion embedding is exactly 3 dimensions
        if len(emotion_embedding) != self.emotion_dim:
            raise ValueError(f"Emotion embedding must be exactly {self.emotion_dim} dimensions")

        # Ensure text embedding is the correct dimension
        if len(text_embedding) != self.text_embedding_dim:
            raise ValueError(f"Text embedding must be exactly {self.text_embedding_dim} dimensions")

        final_embedding = emotion_embedding + text_embedding
        if len(final_embedding) != self.total_dim:
            raise ValueError(f"Combined embedding must be exactly {self.total_dim} dimensions")
        # Combine embeddings: emotion first, then text
        return final_embedding

    def add_interaction(self, time: str, emotionality: PadValues, summary: str) -> None:
        """Add an interaction with combined emotion and text embeddings."""

        # Generate embeddings
        emotion_embedding = self.emotionality_to_embedding(emotionality)
        text_embedding = self.embeddings.embed_query(summary)

        # Combine embeddings
        combined_embedding = self.combine_embeddings(emotion_embedding, text_embedding)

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
        self.logger.info("Successfully added interaction: %s", summary)

    def get_recent_interactions(self, n: int = 5) -> ProcessedResults:
        """Get the n most recent interactions."""
        results: GetResult = self.collection.get(limit=n)

        interactions: ProcessedResults = []
        for i in range(len(results["ids"])):
            metadata = results["metadatas"][i] if results["metadatas"] else {}
            emotionality = metadata.get("emotionality", "{}")
            time_value = metadata.get("time")
            interaction: ProcessedInteraction = {
                "id": results["ids"][i],
                "summary": results["documents"][i] if results["documents"] else None,
                "time": cast(str | None, time_value),
            }
            if emotionality != "{}":
                interaction["emotionality"] = cast(PadValues, json.loads(str(emotionality)))
            interactions.append(interaction)
        return interactions

    def search_by_emotionality(self, emotionality: PadValues, n: int = 3) -> ProcessedResults:
        """Search for similar interactions by emotional state."""
        # Create query vector with emotion values and zero-padded text embedding

        emotion_embedding = self.emotionality_to_embedding(emotionality=emotionality)

        text_padding = [0.0] * self.text_embedding_dim
        query_embedding = self.combine_embeddings(emotion_embedding=emotion_embedding, text_embedding=text_padding)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
        )
        return self._process_query_results(results)

    def search_by_text(self, query_text: str, n: int = 3) -> ProcessedResults:
        """Search for similar interactions by text content."""
        # Create query vector with zero emotion values and text embedding
        emotion_padding = [0.0] * self.emotion_dim

        text_embedding = self.embeddings.embed_query(query_text)
        query_embedding = self.combine_embeddings(emotion_embedding=emotion_padding, text_embedding=text_embedding)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=[IncludeEnum.metadatas, IncludeEnum.documents, IncludeEnum.distances],
        )
        return self._process_query_results(results)

    def search_by_text_and_emotion(self, query_text: str, emotionality: PadValues, n: int = 3) -> ProcessedResults:
        """Search for similar interactions by both text and emotional state."""
        emotion_embedding = self.emotionality_to_embedding(emotionality)
        text_embedding = self.embeddings.embed_query(query_text)

        query_embedding = self.combine_embeddings(emotion_embedding, text_embedding)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=[IncludeEnum.metadatas, IncludeEnum.documents],
        )
        return self._process_query_results(results)

    def _process_query_results(self, results: QueryResult) -> ProcessedResults:
        """Process query results into a standardized format.

        Args:
            results (QueryResult): Results from a Chroma query operation

        Returns:
            list[dict[str, Any]]: List of processed interaction dictionaries
        """
        interactions: ProcessedResults = []
        if not results or not results["ids"]:
            return interactions

        for i in range(len(results["ids"][0])):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            emotionality = metadata.get("emotionality")
            time_value = metadata.get("time")

            interaction: ProcessedInteraction = {
                "id": results["ids"][0][i],
                "summary": results["documents"][0][i] if results["documents"] else None,
                "time": cast(str | None, time_value),
            }

            # Add distance if it was included in the query results
            if "distances" in results and results["distances"]:
                interaction["distance"] = results["distances"][0][i]

            # Parse emotionality JSON if present
            if emotionality:
                try:
                    interaction["emotionality"] = cast(PadValues, json.loads(str(emotionality)))
                except json.JSONDecodeError:
                    self.logger.warning("Error decoding emotionality metadata: %s", emotionality)
            else:
                self.logger.warning("Emotionality metadata not found in query results")
            interactions.append(interaction)

        return interactions
