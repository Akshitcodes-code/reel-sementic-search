"""
Vector indexing module using FAISS and sentence-transformers.
Handles document embedding and similarity search.
"""

import logging
import pickle
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorIndex:
    """Manages document embeddings and FAISS vector search."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the vector index.
        
        Args:
            model_name: Name of the sentence-transformers model to use
                       "all-MiniLM-L6-v2" is small, fast, and reliable
        """
        self.model_name = model_name
        self.model = None
        self.index = None
        self.video_ids = []  # Maps FAISS index position to video_id
        self.embedding_dim = None
        
        logger.info(f"Initializing VectorIndex with model: {model_name}")
    
    def load_model(self):
        """Load the sentence-transformers model (lazy loading)."""
        if self.model is None:
            try:
                logger.info(f"Loading sentence-transformers model: {self.model_name}")
                self.model = SentenceTransformer(self.model_name)
                self.embedding_dim = self.model.get_sentence_embedding_dimension()
                logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")
            except Exception as e:
                logger.error(f"Failed to load sentence-transformers model: {e}")
                raise
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single text string.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as numpy array
        """
        self.load_model()
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed multiple text strings (batch processing).
        
        Args:
            texts: List of texts to embed
            
        Returns:
            2D numpy array of embeddings (shape: [len(texts), embedding_dim])
        """
        self.load_model()
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings
    
    def build_index(self, documents: Dict[str, Dict]) -> None:
        """
        Build a FAISS index from documents.
        
        Args:
            documents: Dictionary mapping video_id -> document dict
                      Each document must have a "combined_text" field
        """
        if not documents:
            logger.warning("No documents provided for indexing")
            return
        
        self.load_model()
        
        # Extract video IDs and texts
        video_ids = list(documents.keys())
        texts = [documents[vid]["combined_text"] for vid in video_ids]
        
        logger.info(f"Building FAISS index for {len(texts)} documents...")
        
        # Generate embeddings
        embeddings = self.embed_texts(texts)
        
        # Normalize embeddings for cosine similarity
        # FAISS IndexFlatIP with L2-normalized vectors = cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create FAISS index
        # IndexFlatIP is a simple brute-force index that's exact and fast for small datasets
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)
        
        # Store video IDs in order
        self.video_ids = video_ids
        
        logger.info(f"FAISS index built successfully. Index size: {self.index.ntotal}")
    
    def search(self, query: str, k: int = 20) -> List[Dict]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            k: Number of results to return
            
        Returns:
            List of dictionaries with search results:
            [
                {
                    "video_id": "...",
                    "score": 0.95,  # Cosine similarity (0-1)
                    "rank": 0
                },
                ...
            ]
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")
        
        # Embed and normalize query
        query_embedding = self.embed_text(query)
        query_embedding = query_embedding.reshape(1, -1)
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        # Format results
        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < len(self.video_ids):  # Safety check
                video_id = self.video_ids[idx]
                results.append({
                    "video_id": video_id,
                    "score": float(score),  # Convert to Python float for JSON serialization
                    "rank": rank
                })
        
        logger.info(f"Search returned {len(results)} results for query: {query[:50]}...")
        return results
    
    def save(self, index_dir: str) -> None:
        """
        Save the index and metadata to disk.
        
        Args:
            index_dir: Directory to save index files
        """
        if self.index is None:
            logger.warning("No index to save")
            return
        
        index_path = Path(index_dir)
        index_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss_path = index_path / "faiss_index.bin"
        faiss.write_index(self.index, str(faiss_path))
        
        # Save metadata
        metadata = {
            "video_ids": self.video_ids,
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim
        }
        metadata_path = index_path / "vector_metadata.pkl"
        with open(metadata_path, "wb") as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Index saved to {index_dir}")
    
    def load(self, index_dir: str) -> None:
        """
        Load the index and metadata from disk.
        
        Args:
            index_dir: Directory containing index files
        """
        index_path = Path(index_dir)
        
        # Load FAISS index
        faiss_path = index_path / "faiss_index.bin"
        if not faiss_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {faiss_path}")
        
        self.index = faiss.read_index(str(faiss_path))
        
        # Load metadata
        metadata_path = index_path / "vector_metadata.pkl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        
        self.video_ids = metadata["video_ids"]
        self.model_name = metadata["model_name"]
        self.embedding_dim = metadata["embedding_dim"]
        
        # Load the model (needed for query embedding)
        self.load_model()
        
        logger.info(f"Index loaded from {index_dir}. Index size: {self.index.ntotal}")
    
    def is_loaded(self) -> bool:
        """Check if an index is currently loaded."""
        return self.index is not None
    
    def get_index_size(self) -> int:
        """Get the number of documents in the index."""
        if self.index is None:
            return 0
        return self.index.ntotal


# Singleton instance for reuse across the application
_vector_index_instance = None

def get_vector_index(model_name: str = "all-MiniLM-L6-v2") -> VectorIndex:
    """
    Get or create a singleton VectorIndex instance.
    
    Args:
        model_name: Name of the sentence-transformers model
        
    Returns:
        VectorIndex instance
    """
    global _vector_index_instance
    if _vector_index_instance is None:
        _vector_index_instance = VectorIndex(model_name=model_name)
    return _vector_index_instance
