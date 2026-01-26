import faiss
import numpy as np
import pickle
import os
from pathlib import Path
from typing import List, Dict, Any


class FAISSStorage:
    """FAISS-based vector storage for RAG system with metadata support."""
    
    def __init__(self, index_path: str = "faiss_index.pkl", dimension: int = 384):
        self.index_path = Path(index_path)
        self.dimension = dimension
        self.index = None
        self.metadata: List[Dict[str, Any]] = []  # Store source and text metadata
        
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Load existing FAISS index or create a new one."""
        if self.index_path.exists():
            print(f"Loading existing FAISS index from {self.index_path}")
            with open(self.index_path, 'rb') as f:
                data = pickle.load(f)
                self.index = data['index']
                self.metadata = data['metadata']
        else:
            print(f"Creating new FAISS index with dimension {self.dimension}")
            # Using L2 distance (Euclidean) - convert to cosine similarity via normalization
            self.index = faiss.IndexFlatL2(self.dimension)
            self.metadata = []
    
    def _save_index(self):
        """Save FAISS index and metadata to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, 'wb') as f:
            pickle.dump({
                'index': self.index,
                'metadata': self.metadata
            }, f)
    
    def upsert(self, ids: List[str], vectors: List[List[float]], payloads: List[Dict[str, Any]]):
        """
        Insert or update vectors in FAISS index.
        
        Args:
            ids: List of unique identifiers for each vector
            vectors: List of embedding vectors
            payloads: List of metadata dictionaries containing 'source' and 'text'
        """
        vectors_array = np.array(vectors, dtype=np.float32)
        
        # Normalize vectors for cosine similarity (using L2 normalization)
        faiss.normalize_L2(vectors_array)
        
        # Track existing IDs to avoid duplicates
        existing_ids = {m.get('id') for m in self.metadata if 'id' in m}
        
        # Filter out vectors that already exist (simple deduplication)
        new_vectors = []
        new_ids = []
        new_payloads = []
        
        for vec_id, vec, payload in zip(ids, vectors_array, payloads):
            if vec_id not in existing_ids:
                new_vectors.append(vec)
                new_ids.append(vec_id)
                payload_with_id = payload.copy()
                payload_with_id['id'] = vec_id
                new_payloads.append(payload_with_id)
        
        if new_vectors:
            new_vectors_array = np.array(new_vectors, dtype=np.float32)
            # Normalize again (should already be normalized, but ensure)
            faiss.normalize_L2(new_vectors_array)
            self.index.add(new_vectors_array)
            self.metadata.extend(new_payloads)
        
        self._save_index()
        print(f"Upserted {len(new_vectors)} new vectors (skipped {len(vectors) - len(new_vectors)} duplicates). Total vectors in index: {self.index.ntotal}")
    
    def search(self, query_vector: List[float], top_k: int = 5) -> Dict[str, List]:
        """
        Search for similar vectors in FAISS index.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of top results to return
            
        Returns:
            Dictionary with 'contexts' (text chunks) and 'sources' (source identifiers)
        """
        if self.index.ntotal == 0:
            return {"contexts": [], "sources": []}
        
        # Normalize query vector for cosine similarity
        query_array = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(query_array)
        
        # Search in FAISS
        distances, indices = self.index.search(query_array, min(top_k, self.index.ntotal))
        
        contexts = []
        sources = set()
        
        for idx in indices[0]:
            if idx < len(self.metadata):
                metadata = self.metadata[idx]
                text = metadata.get("text", "")
                source = metadata.get("source", "")
                
                if text:
                    contexts.append(text)
                    if source:
                        sources.add(source)
        
        return {
            "contexts": contexts,
            "sources": list(sources)
        }


# Keep QdrantStorage for backward compatibility if needed
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct


class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs", dim=384):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points)

    def search(self, query_vector, top_k: int = 5):
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            with_payload=True,
            limit=top_k
        )
        contexts = []
        sources = set()

        for r in results:
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")
            if text:
                contexts.append(text)
                sources.add(source)

        return {"contexts": contexts, "sources": list(sources)}
