"""
BM25 indexing module using rank_bm25.
Handles lexical (keyword-based) search to complement vector similarity.
"""

import logging
import pickle
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BM25Index:
    """Manages BM25 lexical search index."""
    
    def __init__(self):
        """Initialize the BM25 index."""
        self.bm25 = None
        self.video_ids = []  # Maps BM25 index position to video_id
        self.tokenized_docs = []  # Store tokenized documents for reference
        
        # Download NLTK data if needed
        self._ensure_nltk_data()
        
        logger.info("BM25Index initialized")
    
    def _ensure_nltk_data(self):
        """Ensure required NLTK data is downloaded."""
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            logger.info("Downloading NLTK punkt_tab tokenizer...")
            try:
                nltk.download('punkt_tab', quiet=True)
            except Exception as e:
                logger.warning(f"Failed to download punkt_tab: {e}")
                # Fallback to older punkt
                try:
                    nltk.data.find('tokenizers/punkt')
                except LookupError:
                    logger.info("Downloading NLTK punkt tokenizer (fallback)...")
                    nltk.download('punkt', quiet=True)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25 indexing.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        try:
            # Use NLTK tokenizer for better tokenization
            tokens = word_tokenize(text.lower())
            return tokens
        except Exception as e:
            logger.warning(f"NLTK tokenization failed: {e}, using fallback")
            # Fallback to simple tokenization
            import re
            tokens = re.findall(r'\w+', text.lower())
            return tokens
    
    def build_index(self, documents: Dict[str, Dict]) -> None:
        """
        Build a BM25 index from documents.
        
        Args:
            documents: Dictionary mapping video_id -> document dict
                      Each document must have a "combined_text" field
        """
        if not documents:
            logger.warning("No documents provided for BM25 indexing")
            return
        
        # Extract video IDs and texts
        video_ids = list(documents.keys())
        texts = [documents[vid]["combined_text"] for vid in video_ids]
        
        logger.info(f"Building BM25 index for {len(texts)} documents...")
        
        # Tokenize all documents
        self.tokenized_docs = [self._tokenize(text) for text in texts]
        
        # Create BM25 index
        # BM25Okapi is the standard BM25 implementation
        self.bm25 = BM25Okapi(self.tokenized_docs)
        
        # Store video IDs in order
        self.video_ids = video_ids
        
        logger.info(f"BM25 index built successfully. Index size: {len(self.video_ids)}")
    
    def search(self, query: str, k: int = 20) -> List[Dict]:
        """
        Search for similar documents using BM25.
        
        Args:
            query: Search query text
            k: Number of results to return
            
        Returns:
            List of dictionaries with search results:
            [
                {
                    "video_id": "...",
                    "score": 2.5,  # BM25 score (higher is better)
                    "rank": 0
                },
                ...
            ]
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call build_index() first.")
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Search
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k indices
        top_k_indices = np.argsort(scores)[::-1][:k]
        
        # Format results
        results = []
        for rank, idx in enumerate(top_k_indices):
            if idx < len(self.video_ids):  # Safety check
                video_id = self.video_ids[idx]
                results.append({
                    "video_id": video_id,
                    "score": float(scores[idx]),  # Convert to Python float
                    "rank": rank
                })
        
        logger.info(f"BM25 search returned {len(results)} results for query: {query[:50]}...")
        return results
    
    def get_scores(self, query: str) -> Dict[str, float]:
        """
        Get BM25 scores for all documents for a given query.
        Useful for hybrid ranking when you need scores for specific video IDs.
        
        Args:
            query: Search query text
            
        Returns:
            Dictionary mapping video_id -> BM25 score
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call build_index() first.")
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get scores for all documents
        scores = self.bm25.get_scores(tokenized_query)
        
        # Map to video IDs
        score_dict = {}
        for idx, video_id in enumerate(self.video_ids):
            score_dict[video_id] = float(scores[idx])
        
        return score_dict
    
    def save(self, index_dir: str) -> None:
        """
        Save the index and metadata to disk.
        
        Args:
            index_dir: Directory to save index files
        """
        if self.bm25 is None:
            logger.warning("No BM25 index to save")
            return
        
        index_path = Path(index_dir)
        index_path.mkdir(parents=True, exist_ok=True)
        
        # Save metadata (BM25Okapi can be pickled directly)
        metadata = {
            "video_ids": self.video_ids,
            "tokenized_docs": self.tokenized_docs,
            "bm25": self.bm25
        }
        metadata_path = index_path / "bm25_metadata.pkl"
        with open(metadata_path, "wb") as f:
            pickle.dump(metadata, f)
        
        logger.info(f"BM25 index saved to {index_dir}")
    
    def load(self, index_dir: str) -> None:
        """
        Load the index and metadata from disk.
        
        Args:
            index_dir: Directory containing index files
        """
        index_path = Path(index_dir)
        
        # Load metadata
        metadata_path = index_path / "bm25_metadata.pkl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"BM25 metadata not found: {metadata_path}")
        
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        
        self.video_ids = metadata["video_ids"]
        self.tokenized_docs = metadata["tokenized_docs"]
        self.bm25 = metadata["bm25"]
        
        logger.info(f"BM25 index loaded from {index_dir}. Index size: {len(self.video_ids)}")
    
    def is_loaded(self) -> bool:
        """Check if an index is currently loaded."""
        return self.bm25 is not None
    
    def get_index_size(self) -> int:
        """Get the number of documents in the index."""
        if self.bm25 is None:
            return 0
        return len(self.video_ids)


# Import numpy for score sorting
import numpy as np

# Singleton instance for reuse across the application
_bm25_index_instance = None

def get_bm25_index() -> BM25Index:
    """
    Get or create a singleton BM25Index instance.
    
    Returns:
        BM25Index instance
    """
    global _bm25_index_instance
    if _bm25_index_instance is None:
        _bm25_index_instance = BM25Index()
    return _bm25_index_instance
