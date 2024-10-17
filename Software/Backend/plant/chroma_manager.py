import chromadb
from chromadb.config import Settings
import logging
from typing import List, Dict, Any
import json
from langchain_openai import OpenAIEmbeddings
from sklearn.decomposition import PCA
from emotional_model import PadValues
logger = logging.getLogger(__name__)

class ChromaManager:
    def __init__(self, host="chroma", port=8000, collection_name="agent_interactions", pca_components=None):
        self.client = chromadb.HttpClient(host=host, port=port, settings=Settings(allow_reset=True))
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.pca = PCA(n_components=pca_components) if pca_components else None
    
    def emotionality_to_embedding(self, emotionality: PadValues) -> List[float]:
        return [
            emotionality.get('pleasure', 0.0),
            emotionality.get('arousal', 0.0),
            emotionality.get('dominance', 0.0)
        ]

    def combine_embeddings(self, text_embedding: List[float], emotion_embedding: List[float]) -> List[float]:
        combined = text_embedding + emotion_embedding
        if self.pca:
            combined = self.pca.fit_transform([combined])[0].tolist()
        return combined
    
    def add_interaction(self, time: str, emotionality: PadValues, summary: str):
        text_embedding = self.embeddings.embed_query(summary)
        emotion_embedding = self.emotionality_to_embedding(emotionality)
        combined_embedding = self.combine_embeddings(text_embedding, emotion_embedding)

        self.collection.add(
            metadatas=[{
                "time": time,
                "emotionality": json.dumps(emotionality),
                "text_embedding": json.dumps(text_embedding),
                "emotion_embedding": json.dumps(emotion_embedding)
            }],
            documents=[summary],
            embeddings=[combined_embedding],
            ids=[f"interaction_{time}"]
        )
        logger.info(f"Added interaction to Chroma: {time}")


    def get_recent_interactions(self, n: int = 5) -> List[Dict[str, Any]]:
        results = self.collection.get(
            limit=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)




    def search_by_emotionality(self, emotionality: Dict[str, float], n: int = 3) -> List[Dict[str, Any]]:
        emotion_embedding = self.emotionality_to_embedding(emotionality)
        padding = [0.0] * 1536  # OpenAI's text-embedding-ada-002 produces 1536-dimensional embeddings
        query_embedding = self.combine_embeddings(padding, emotion_embedding)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def search_by_text(self, query_text: str, n: int = 3) -> List[Dict[str, Any]]:
        text_embedding = self.embeddings.embed_query(query_text)
        emotion_padding = [0.0] * 3  # Padding for emotion embedding
        query_embedding = self.combine_embeddings(text_embedding, emotion_padding)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def search_by_text_and_emotion(self, query_text: str, emotionality: Dict[str, float], n: int = 3) -> List[Dict[str, Any]]:
        text_embedding = self.embeddings.embed_query(query_text)
        emotion_embedding = self.emotionality_to_embedding(emotionality)
        query_embedding = self.combine_embeddings(text_embedding, emotion_embedding)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def _process_results(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        interactions = []
        for i in range(len(results['ids'])):
            metadata = results['metadatas'][i]
            interaction = {
                'id': results['ids'][i],
                'summary': results['documents'][i],
                'time': metadata['time'],
                'emotionality': json.loads(metadata['emotionality']),
                'text_embedding': json.loads(metadata['text_embedding']),
                'emotion_embedding': json.loads(metadata['emotion_embedding'])
            }
            interactions.append(interaction)
        return interactions

    def reduce_dimensionality(self, n_components: int):
        self.pca = PCA(n_components=n_components)
        logger.info(f"Dimensionality reduction set to {n_components} components")

chroma_manager = ChromaManager()