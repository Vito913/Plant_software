import chromadb
from chromadb.config import Settings
import logging
from typing import List, Dict, Any
import json
from langchain_openai import OpenAIEmbeddings
from emotional_model import PadValues

logger = logging.getLogger(__name__)

class ChromaManager:
    def __init__(self, host="chroma", port=8000, collection_name="agent_interactions"):
        self.client = chromadb.HttpClient(host=host, port=port, settings=Settings(allow_reset=True))
        
        # Get the embedding dimension from OpenAI model
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.text_embedding_dim = 1536  # OpenAI's embedding dimension
        self.emotion_dim = 3  # PAD values dimension
        self.total_dim = self.text_embedding_dim + self.emotion_dim
        
        # Create collection with combined dimension size
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"dimension": self.total_dim}
        )
        logger.info(f"Initialized ChromaDB collection with dimension {self.total_dim}")
    
    def emotionality_to_embedding(self, emotionality: PadValues) -> List[float]:
        """Convert PAD values to a normalized embedding."""
        return [
            float(emotionality.get('pleasure', 0.0)),
            float(emotionality.get('arousal', 0.0)),
            float(emotionality.get('dominance', 0.0))
        ]

    def combine_embeddings(self, emotion_embedding: List[float], text_embedding: List[float]) -> List[float]:
        """Combine emotion and text embeddings into a single vector."""
        # Ensure emotion embedding is exactly 3 dimensions
        if len(emotion_embedding) != self.emotion_dim:
            raise ValueError(f"Emotion embedding must be exactly {self.emotion_dim} dimensions")
        
        # Ensure text embedding is the correct dimension
        if len(text_embedding) != self.text_embedding_dim:
            raise ValueError(f"Text embedding must be exactly {self.text_embedding_dim} dimensions")
        
        # Combine embeddings: emotion first, then text
        return emotion_embedding + text_embedding

    def add_interaction(self, time: str, emotionality: PadValues, summary: str):
        """Add an interaction with combined emotion and text embeddings."""
        try:
            # Generate embeddings
            emotion_embedding = self.emotionality_to_embedding(emotionality)
            text_embedding = self.embeddings.embed_query(summary)
            
            # Add dimension validation
            if len(text_embedding) != self.text_embedding_dim:
                raise ValueError(f"Text embedding dimension mismatch. Expected {self.text_embedding_dim}, got {len(text_embedding)}")
            
            # Combine embeddings
            combined_embedding = self.combine_embeddings(emotion_embedding, text_embedding)
            
            # Verify final dimension
            if len(combined_embedding) != self.total_dim:
                raise ValueError(f"Combined embedding dimension mismatch. Expected {self.total_dim}, got {len(combined_embedding)}")
            
            # Add to collection
            self.collection.add(
                metadatas=[{
                    "time": time,
                    "emotionality": json.dumps(emotionality),
                    "summary": summary
                }],
                documents=[summary],
                embeddings=[combined_embedding],
                ids=[f"interaction_{time}"]
            )
            logger.info(f"Successfully added interaction: {time}")
            
        except Exception as e:
            logger.error(f"Error adding interaction: {str(e)}")
            raise

    def get_recent_interactions(self, n: int = 5) -> List[Dict[str, Any]]:
        """Get the n most recent interactions."""
        results = self.collection.get(
            limit=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def search_by_emotionality(self, emotionality: Dict[str, float], n: int = 3) -> List[Dict[str, Any]]:
        """Search for similar interactions by emotional state."""
        # Create query vector with emotion values and zero-padded text embedding
        emotion_embedding = self.emotionality_to_embedding(emotionality)
        text_padding = [0.0] * self.text_embedding_dim
        query_embedding = self.combine_embeddings(emotion_embedding, text_padding)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def search_by_text(self, query_text: str, n: int = 3) -> List[Dict[str, Any]]:
        """Search for similar interactions by text content."""
        # Create query vector with zero emotion values and text embedding
        emotion_padding = [0.0] * self.emotion_dim
        text_embedding = self.embeddings.embed_query(query_text)
        query_embedding = self.combine_embeddings(emotion_padding, text_embedding)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def search_by_text_and_emotion(self, query_text: str, emotionality: Dict[str, float], n: int = 3) -> List[Dict[str, Any]]:
        """Search for similar interactions by both text and emotional state."""
        emotion_embedding = self.emotionality_to_embedding(emotionality)
        text_embedding = self.embeddings.embed_query(query_text)
        query_embedding = self.combine_embeddings(emotion_embedding, text_embedding)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def _process_results(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process query results into a standardized format."""
        interactions = []
        for i in range(len(results['ids'])):
            metadata = results['metadatas'][i]
            interaction = {
                'id': results['ids'][i],
                'summary': results['documents'][i],
                'time': metadata['time'],
                'emotionality': json.loads(metadata['emotionality'])
            }
            interactions.append(interaction)
        return interactions

chroma_manager = ChromaManager()
