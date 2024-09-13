import chromadb
from chromadb.config import Settings
import logging
from typing import List, Dict, Any
import json

logger = logging.getLogger(__name__)

class ChromaManager:
    def __init__(self, host="chroma", port=8000, collection_name="agent_interactions"):
        self.client = chromadb.HttpClient(host=host, port=port, settings=Settings(allow_reset=True))
        self.collection = self.client.get_or_create_collection(name=collection_name)
    
    def emotionality_to_embedding(self, emotionality: Dict[str, float]) -> List[float]:
        return [
            emotionality.get('pleasure', 0.0),
            emotionality.get('arousal', 0.0),
            emotionality.get('dominance', 0.0)
        ]

    def add_interaction(self, time: str, emotionality: Dict[str, float], summary: str):
        embedding = self.emotionality_to_embedding(emotionality)
        self.collection.add(
            metadatas=[{"time": time, "emotionality": json.dumps(emotionality)}],
            documents=[summary],
            embeddings=[embedding],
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
        embedding = self.emotionality_to_embedding(emotionality)
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=n,
            include=["metadatas", "documents"]
        )
        return self._process_results(results)

    def _process_results(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        interactions = []
        for i in range(len(results['ids'])):
            interaction = {
                'id': results['ids'][i],
                'summary': results['documents'][i],
                'time': results['metadatas'][i]['time'],
                'emotionality': json.loads(results['metadatas'][i]['emotionality'])
            }
            interactions.append(interaction)
        return interactions

chroma_manager = ChromaManager()