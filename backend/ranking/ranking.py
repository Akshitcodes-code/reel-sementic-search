"""
Hybrid ranking module - combines vector similarity, BM25, and keyword overlap.
This is the core ranking logic for the semantic search system.
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from collections import Counter
import re
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RankedResult:
    """Data class for a ranked search result."""
    video_id: str
    final_score: float
    vector_score: float
    bm25_score: float
    keyword_bonus_score: float
    transcript: str
    ocr_text: str
    objects: List[str]
    duration: float


class HybridRanker:
    """
    Hybrid ranker that combines multiple signals for video search.
    
    Two-stage ranking pipeline:
    Stage 1: Vector retrieval (FAISS) - gets top 20 candidates
    Stage 2: Re-ranking with hybrid score combining:
        - Vector similarity (cosine similarity)
        - BM25 lexical score
        - Keyword overlap bonus (transcript > OCR > objects)
    """
    
    # Tunable weights for the hybrid scoring
    # Adjust these to change the relative importance of each signal
    WEIGHTS = {
        "vector": 0.6,          # Semantic similarity from embeddings
        "bm25": 0.25,           # Lexical keyword matching
        "keyword_bonus": 0.15   # Literal keyword overlap bonus
    }
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Initialize the hybrid ranker.
        
        Args:
            weights: Optional custom weights dictionary.
                     If None, uses default WEIGHTS.
        """
        if weights is not None:
            self.WEIGHTS = weights
            logger.info(f"Using custom weights: {self.WEIGHTS}")
        else:
            logger.info(f"Using default weights: {self.WEIGHTS}")
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to 0-1 range using min-max normalization.
        
        Args:
            scores: List of raw scores
            
        Returns:
            List of normalized scores (0-1)
        """
        if not scores:
            return []
        
        scores_array = np.array(scores)
        min_score = scores_array.min()
        max_score = scores_array.max()
        
        if max_score == min_score:
            # All scores are the same, return 0.5 for all
            return [0.5] * len(scores)
        
        # Min-max normalization to [0, 1]
        normalized = (scores_array - min_score) / (max_score - min_score)
        return normalized.tolist()
    
    def _calculate_keyword_bonus(
        self,
        query: str,
        transcript: str,
        ocr_text: str,
        objects: List[str]
    ) -> float:
        """
        Calculate keyword overlap bonus.
        Transcript matches are weighted higher than OCR or object matches.
        
        Args:
            query: Search query
            transcript: Video transcript
            ocr_text: OCR extracted text
            objects: List of detected objects
            
        Returns:
            Keyword bonus score (0-1)
        """
        # Tokenize query (lowercase, remove punctuation)
        query_tokens = set(re.findall(r'\w+', query.lower()))
        
        if not query_tokens:
            return 0.0
        
        # Calculate overlaps with different weights
        transcript_lower = transcript.lower()
        ocr_lower = ocr_text.lower()
        objects_lower = " ".join(objects).lower()
        
        # Count matches in each source
        transcript_matches = sum(1 for token in query_tokens if token in transcript_lower)
        ocr_matches = sum(1 for token in query_tokens if token in ocr_lower)
        object_matches = sum(1 for token in query_tokens if token in objects_lower)
        
        # Weight: transcript is most important, then OCR, then objects
        # Transcript matches get 2x weight, OCR 1x, objects 0.5x
        weighted_matches = (
            transcript_matches * 2.0 +
            ocr_matches * 1.0 +
            object_matches * 0.5
        )
        
        # Normalize by total possible weighted matches
        max_possible = len(query_tokens) * 2.0  # Max if all tokens match in transcript
        
        if max_possible == 0:
            return 0.0
        
        bonus = min(weighted_matches / max_possible, 1.0)
        return bonus
    
    def rank(
        self,
        query: str,
        candidates: List[Dict],
        vector_scores: Dict[str, float],
        bm25_scores: Dict[str, float]
    ) -> List[RankedResult]:
        """
        Rank candidates using hybrid scoring.
        
        Args:
            query: Search query text
            candidates: List of candidate document dictionaries.
                        Each must have: video_id, transcript, ocr_text, objects, duration
            vector_scores: Dictionary mapping video_id -> vector similarity score
            bm25_scores: Dictionary mapping video_id -> BM25 score
            
        Returns:
            List of RankedResult objects sorted by final_score (descending)
        """
        if not candidates:
            logger.warning("No candidates to rank")
            return []
        
        logger.info(f"Ranking {len(candidates)} candidates for query: {query[:50]}...")
        
        # Extract scores for candidates
        vector_score_list = []
        bm25_score_list = []
        keyword_bonus_list = []
        
        for candidate in candidates:
            video_id = candidate["video_id"]
            
            # Get vector score (default 0 if not found)
            vec_score = vector_scores.get(video_id, 0.0)
            vector_score_list.append(vec_score)
            
            # Get BM25 score (default 0 if not found)
            bm25_score = bm25_scores.get(video_id, 0.0)
            bm25_score_list.append(bm25_score)
            
            # Calculate keyword bonus
            keyword_bonus = self._calculate_keyword_bonus(
                query,
                candidate.get("transcript", ""),
                candidate.get("ocr_text", ""),
                candidate.get("objects", [])
            )
            keyword_bonus_list.append(keyword_bonus)
        
        # Normalize all scores to 0-1
        normalized_vector = self._normalize_scores(vector_score_list)
        normalized_bm25 = self._normalize_scores(bm25_score_list)
        # keyword_bonus is already 0-1
        
        # Calculate final hybrid scores
        final_scores = []
        for i in range(len(candidates)):
            final_score = (
                normalized_vector[i] * self.WEIGHTS["vector"] +
                normalized_bm25[i] * self.WEIGHTS["bm25"] +
                keyword_bonus_list[i] * self.WEIGHTS["keyword_bonus"]
            )
            final_scores.append(final_score)
        
        # Create ranked results
        ranked_results = []
        for i, candidate in enumerate(candidates):
            result = RankedResult(
                video_id=candidate["video_id"],
                final_score=final_scores[i],
                vector_score=normalized_vector[i],
                bm25_score=normalized_bm25[i],
                keyword_bonus_score=keyword_bonus_list[i],
                transcript=candidate.get("transcript", ""),
                ocr_text=candidate.get("ocr_text", ""),
                objects=candidate.get("objects", []),
                duration=candidate.get("duration", 0.0)
            )
            ranked_results.append(result)
        
        # Sort by final score (descending)
        ranked_results.sort(key=lambda x: x.final_score, reverse=True)
        
        logger.info(f"Ranking complete. Top score: {ranked_results[0].final_score:.3f}")
        return ranked_results


def explain_with_llm(query: str, document: Dict) -> str:
    """
    Generate a one-line explanation of why a document matched the query using an LLM.
    This is optional and requires an API key (OpenAI or compatible).
    
    Args:
        query: Search query
        document: Document dictionary with transcript, ocr_text, objects, etc.
        
    Returns:
        One-line explanation string, or fallback if no API key available
    """
    # Check for OpenAI API key
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        # Fallback rule-based explanation
        return _rule_based_explanation(query, document)
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        # Build a concise prompt
        transcript = document.get("transcript", "")[:200]
        ocr = document.get("ocr_text", "")[:100]
        objects = ", ".join(document.get("objects", []))[:100]
        
        prompt = f"""
        Query: "{query}"
        Video content:
        - Transcript: "{transcript}"
        - On-screen text: "{ocr}"
        - Visible objects: {objects}
        
        Explain in one line (max 20 words) why this video matches the query.
        """
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50,
            temperature=0.3
        )
        
        explanation = response.choices[0].message.content.strip()
        return explanation
        
    except Exception as e:
        logger.warning(f"LLM explanation failed: {e}, using fallback")
        return _rule_based_explanation(query, document)


def _rule_based_explanation(query: str, document: Dict) -> str:
    """
    Rule-based fallback explanation when LLM is not available.
    
    Args:
        query: Search query
        document: Document dictionary
        
    Returns:
        One-line explanation string
    """
    query_lower = query.lower()
    transcript_lower = document.get("transcript", "").lower()
    ocr_lower = document.get("ocr_text", "").lower()
    objects = [obj.lower() for obj in document.get("objects", [])]
    
    # Check what matched
    matches_transcript = any(word in transcript_lower for word in query_lower.split())
    matches_ocr = any(word in ocr_lower for word in query_lower.split())
    matches_objects = any(word in " ".join(objects) for word in query_lower.split())
    
    if matches_transcript:
        return "Mentions topic in spoken dialogue"
    elif matches_ocr:
        return "Shows text on screen"
    elif matches_objects:
        return "Contains relevant objects"
    else:
        return "Semantically similar content"


def rank(query: str, candidates: List[Dict], vector_scores: Dict[str, float], bm25_scores: Dict[str, float]) -> List[RankedResult]:
    """
    Convenience function for ranking (main entry point).
    
    Args:
        query: Search query text
        candidates: List of candidate document dictionaries
        vector_scores: Dictionary mapping video_id -> vector similarity score
        bm25_scores: Dictionary mapping video_id -> BM25 score
        
    Returns:
        List of RankedResult objects sorted by final_score (descending)
    """
    ranker = HybridRanker()
    return ranker.rank(query, candidates, vector_scores, bm25_scores)


def explain_match(query: str, document: Dict) -> str:
    """
    Generate a one-line explanation of why a document matched the query.
    Wrapper for explain_with_llm that handles the optional LLM feature.
    
    Args:
        query: Search query
        document: Document dictionary with transcript, ocr_text, objects, etc.
        
    Returns:
        One-line explanation string
    """
    return explain_with_llm(query, document)
