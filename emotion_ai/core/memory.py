# core/memory.py

import json
import time
import os
import threading
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np

from utils.logger import get_logger
from utils.config import config

logger = get_logger("VectorMemory")

# Lazy imports inside functions/methods to allow the rest of the application
# to boot even if FAISS/sentence-transformers are still loading/installing.
_faiss = None
_sentence_transformers = None

def _import_dependencies():
    global _faiss, _sentence_transformers
    if _faiss is None:
        import faiss
        _faiss = faiss
    if _sentence_transformers is None:
        from sentence_transformers import SentenceTransformer
        _sentence_transformers = SentenceTransformer


class VectorMemory:
    """
    Semantic memory store using FAISS vector database and sentence-transformers.
    Supports cosine similarity retrieval of emotion history and conversation context.
    """
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index_path = config.MEMORY_INDEX_PATH / "faiss.index"
        self.meta_path = config.MEMORY_INDEX_PATH / "metadata.json"
        
        self.model = None
        self.index = None
        self.metadata: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        
        # Lazy load to avoid slowing down API startups
        self._initialize_resources()

    def _initialize_resources(self):
        try:
            _import_dependencies()
            self.model = _sentence_transformers("all-MiniLM-L6-v2")
            
            if self.index_path.exists() and self.meta_path.exists():
                logger.info(f"Loading existing FAISS memory index from {self.index_path}")
                self.index = _faiss.read_index(str(self.index_path))
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
            else:
                logger.info("Initializing new FAISS IndexFlatIP index for cosine similarity.")
                self.index = _faiss.IndexFlatIP(self.dimension)
                self.metadata = []
        except Exception as e:
            logger.error(f"Failed to initialize VectorMemory: {e}. Semantic memory disabled.")

    def save(self):
        """Save FAISS index and metadata file to disk."""
        if self.index is None or not hasattr(self, "meta_path"):
            return
        try:
            config.MEMORY_INDEX_PATH.mkdir(parents=True, exist_ok=True)
            _faiss.write_index(self.index, str(self.index_path))
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
            logger.debug("Vector memory saved to disk.")
        except Exception as e:
            logger.error(f"Failed to save VectorMemory: {e}")

    def add_memory(self, text: str, emotion_context: Dict[str, Any]):
        """
        Embed and store context text along with its corresponding emotion data.
        
        Args:
            text: Text snippet or conversation turn to store semantically
            emotion_context: Associated emotion analysis dict (e.g. face ID, emotions, confidence)
        """
        if self.index is None or self.model is None:
            logger.warning("Vector memory not initialized. Skipping write.")
            return

        with self._lock:
            try:
                # Generate embedding
                embedding = self.model.encode([text])[0]
                
                # Normalize for Cosine Similarity (IndexFlatIP + L2 norm = Cosine Similarity)
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm

                embedding_arr = np.array([embedding], dtype=np.float32)
                
                # Add to FAISS Index
                self.index.add(embedding_arr)
                
                # Add metadata
                self.metadata.append({
                    "text": text,
                    "emotion_context": emotion_context,
                    "timestamp": time.time()
                })
                
                self.save()
                logger.info(f"Successfully added vector memory: '{text[:30]}...'")
            except Exception as e:
                logger.error(f"Error adding memory: {e}")

    def query_memory(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Perform semantic cosine similarity search against stored context memory.
        
        Returns:
            List of dictionaries containing matched text, score, and original emotion_context.
        """
        if self.index is None or self.model is None or self.index.ntotal == 0:
            return []

        with self._lock:
            try:
                # Generate and normalize embedding
                query_embedding = self.model.encode([query_text])[0]
                norm = np.linalg.norm(query_embedding)
                if norm > 0:
                    query_embedding = query_embedding / norm
                
                query_arr = np.array([query_embedding], dtype=np.float32)
                
                # Search FAISS index
                distances, indices = self.index.search(query_arr, top_k)
                
                results = []
                for i in range(len(indices[0])):
                    idx = int(indices[0][i])
                    score = float(distances[0][i])
                    
                    if idx != -1 and idx < len(self.metadata):
                        meta = self.metadata[idx]
                        results.append({
                            "text": meta["text"],
                            "emotion_context": meta["emotion_context"],
                            "timestamp": meta["timestamp"],
                            "score": round(score, 4)
                        })
                
                return results
            except Exception as e:
                logger.error(f"Error querying memory: {e}")
                return []
