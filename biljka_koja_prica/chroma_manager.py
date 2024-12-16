import json
import os
from typing import Any, Sequence
from chromadb import PersistentClient, GetResult, QueryResult
from langchain_openai import OpenAIEmbeddings
from agent_types import PadValues
from datetime import datetime
import logging


class ChromaManager:
    def __init__(
        self, collection_name="Plant_recollection", persist_directory="./chroma"
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

        self.text_embedding_dim = (
            1536  # This is the dimension of the text embeddings from OpenAI
        )
        self.emotion_dim = 3
        self.total_dim = self.text_embedding_dim + self.emotion_dim
        # Ensure persistence directory exists
        os.makedirs(persist_directory, exist_ok=True)
        self.vectorstore = PersistentClient(path=persist_directory)
        self.collection = self.vectorstore.get_or_create_collection(collection_name)

    def add_interaction(self, emotion: PadValues, text: str) -> None:
        emotion_embedding = emotion.return_list()
        text_embedding = self.embeddings.embed_query(text=text)
        time = datetime.now().isoformat()
        combined_embedding = self._combine_embeddings(
            emotion_vector=emotion_embedding, text_vector=text_embedding
        )
        self.collection.upsert(
            metadatas=[{"time": time, "emotion": json.dumps(emotion)}],
            embeddings=combined_embedding,
            documents=[text],
            ids=[f"interaction_at_{time}"],
        )
        self.logger.debug("Added interaction at %s with text: %s", time, text)

    def get_recent_interactions(self, n: int = 5) -> list[dict[str, str]]:
        """Get the n most recent interactions."""
        results = self.collection.get(limit=n, include=["metadatas", "documents"])

        return self._process_get_result(results)

    def search_by_text(
        self, query_text: str, num_results: int = 5
    ) -> list[dict[str, Any]]:
        emotion_padding = [0.0, 0.0, 0.0]

        text_embedding = self.embeddings.embed_query(text=query_text)

        query = self._combine_embeddings(
            emotion_vector=emotion_padding, text_vector=text_embedding
        )
        results = self.collection.query(
            query_embeddings=query,
            n_results=num_results,
            include=["documents", "metadatas"],
        )
        return self._process_query_results(results)

    def search_by_emotionality(
        self, emotionality: PadValues, n: int = 3
    ) -> list[dict[str, Any]]:
        """Search for similar interactions by emotional state."""

        emotion_embedding: list[float] = emotionality.return_list()
        text_padding: list[float] = [0.0] * self.text_embedding_dim
        query_embedding: Sequence[float] = self._combine_embeddings(
            emotion_vector=emotion_embedding, text_vector=text_padding
        )

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=["metadatas", "documents"],
        )
        return self._process_query_results(results)

    def search_by_text_and_emotion(
        self, query_text: str, emotionality: PadValues, n: int = 3
    ) -> list[dict[str, Any]]:
        """Search for similar interactions by both text and emotional state."""
        emotion_embedding: list[float] = emotionality.return_list()
        text_embedding: list[float] = self.embeddings.embed_query(query_text)
        query_embedding: list[float] = self._combine_embeddings(
            emotion_embedding, text_embedding
        )

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=["metadatas", "documents"],
        )
        return self._process_query_results(results)

    def add_context_chunks(self, chunks: list[dict[str, str]]) -> None:
        """Add multiple chunks of context information to the collection.
        
        Args:
            chunks: List of dictionaries containing text and metadata for each chunk
        """
        for chunk in chunks:
            text_embedding = self.embeddings.embed_query(text=chunk['text'])
            emotion_embedding = [0.0] * self.emotion_dim
            time = datetime.now().isoformat()
            
            combined_embedding = self._combine_embeddings(
                emotion_vector=emotion_embedding,
                text_vector=text_embedding
            )
            
            metadata = chunk['metadata']
            metadata['time'] = time
            metadata['type'] = 'context'
            
            self.collection.upsert(
                metadatas=[metadata],
                embeddings=combined_embedding,
                documents=[chunk['text']],
                ids=[f"context_chunk_{metadata['chunk_id']}_{time}"]
            )
        
        self.logger.info(f"Added {len(chunks)} context chunks to the collection")

    def get_relevant_context(self, query: str, num_results: int = 3) -> list[dict[str, Any]]:
        """Get context information relevant to a query.
        
        Args:
            query: The query to find relevant context for
            num_results: Number of context items to return
        """
        query_embedding = self.embeddings.embed_query(text=query)
        emotion_embedding = [0.0] * self.emotion_dim
        combined_query = self._combine_embeddings(
            emotion_vector=emotion_embedding,
            text_vector=query_embedding
        )
        
        results = self.collection.query(
            query_embeddings=[combined_query],  # Needs to be a list
            n_results=num_results,
            where={"type": "context"}
        )
        
        processed_results = self._process_query_result(results)
        
        # Sort by chunk_id if available to maintain context coherence
        processed_results.sort(key=lambda x: x.get('metadata', {}).get('chunk_id', 0))
        
        return processed_results

    def _process_get_result(self, results: GetResult) -> list[dict[str, Any]]:
        """Process query results into a standardized format."""
        interactions = []

        for i in range(len(results["ids"])):
            metadata = results["metadatas"][i] if results["metadatas"] else {}
            emotionality = metadata.get("emotionality", "{}")
            interaction = {
                "text": results["documents"][i] if results["documents"] else None,
                "time": metadata.get("time"),
            }
            try:
                interaction["emotionality"] = json.loads(str(emotionality))
            except json.JSONDecodeError:
                self.logger.warning(
                    f"Error decoding emotionality metadata: {emotionality}"
                )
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
                "text": results["documents"][0][i] if results["documents"] else None,
                "time": metadata.get("time"),
            }

            # Parse emotionality JSON if present
            if emotionality != "{}":
                try:
                    interaction["emotionality"] = json.loads(str(emotionality))
                except json.JSONDecodeError:
                    self.logger.warning(
                        f"Error decoding emotionality metadata: {emotionality}"
                    )
            else:
                self.logger.warning("Emotionality metadata not found in query results")
            interactions.append(interaction)

        return interactions

    def _process_query_result(self, results: QueryResult) -> list[dict[str, Any]]:
        """Process query results into a standardized format."""
        processed_results = []
        
        if not results or not results['documents']:
            return processed_results
            
        for i in range(len(results['documents'][0])):
            result = {
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i] if results['metadatas'] else {}
            }
            processed_results.append(result)
            
        return processed_results

    def _combine_embeddings(
        self, emotion_vector: list[float], text_vector: list[float]
    ) -> list[float]:
        if len(emotion_vector) != self.emotion_dim:
            raise ValueError(f"Emotion vector must have {self.emotion_dim} dimensions")
        elif len(text_vector) != self.text_embedding_dim:
            raise ValueError(
                f"Text vector must have {self.text_embedding_dim} dimensions"
            )
        else:
            return emotion_vector + text_vector
