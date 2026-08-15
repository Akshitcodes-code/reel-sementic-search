"""
Test script for the hybrid ranking module.
Tests the ranking logic with sample data and 3 different queries.
"""

import sys
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent))

from backend.ranking.ranking import rank, explain_match


def create_sample_documents():
    """Create sample documents for testing."""
    return [
        {
            "video_id": "video1",
            "transcript": "A person is cooking in the kitchen, chopping vegetables and stirring a pot.",
            "ocr_text": "Recipe: Pasta Carbonara",
            "objects": ["2 person", "1 knife", "1 pot", "1 cutting board"],
            "duration": 15.0
        },
        {
            "video_id": "video2",
            "transcript": "Someone is playing basketball in the park, shooting hoops and dribbling.",
            "ocr_text": "Score: 24 - 18",
            "objects": ["1 person", "1 basketball", "1 basketball hoop"],
            "duration": 20.0
        },
        {
            "video_id": "video3",
            "transcript": "A chef is explaining how to make a perfect pasta dish with fresh ingredients.",
            "ocr_text": "Ingredients: Flour, Eggs, Water",
            "objects": ["1 person", "1 bowl", "1 rolling pin"],
            "duration": 25.0
        },
        {
            "video_id": "video4",
            "transcript": "People are dancing at a party with music playing in the background.",
            "ocr_text": "DJ Night",
            "objects": ["3 person", "1 microphone", "1 speaker"],
            "duration": 18.0
        },
        {
            "video_id": "video5",
            "transcript": "A dog is running in the grass chasing a ball in the backyard.",
            "ocr_text": "Good Boy!",
            "objects": ["1 dog", "1 ball", "1 tree"],
            "duration": 12.0
        }
    ]


def test_ranking():
    """Test the ranking module with 3 different queries."""
    print("=" * 80)
    print("TESTING HYBRID RANKING MODULE")
    print("=" * 80)
    print()
    
    # Create sample documents
    documents = create_sample_documents()
    print(f"Created {len(documents)} sample documents")
    print()
    
    # Test queries
    test_queries = [
        "cooking pasta recipe",
        "basketball sports",
        "dog playing outside"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"Test Query {i}: '{query}'")
        print("-" * 80)
        
        # Simulate vector scores (mock data for testing)
        # In real usage, these would come from FAISS
        vector_scores = {
            "video1": 0.85 if "cooking" in query or "pasta" in query else 0.2,
            "video2": 0.90 if "basketball" in query else 0.1,
            "video3": 0.88 if "cooking" in query or "pasta" in query else 0.15,
            "video4": 0.3,
            "video5": 0.92 if "dog" in query else 0.1
        }
        
        # Simulate BM25 scores (mock data for testing)
        # In real usage, these would come from BM25 index
        bm25_scores = {
            "video1": 5.2 if "cooking" in query or "pasta" in query else 0.5,
            "video2": 4.8 if "basketball" in query else 0.3,
            "video3": 5.5 if "cooking" in query or "pasta" in query else 0.4,
            "video4": 1.2,
            "video5": 3.5 if "dog" in query else 0.2
        }
        
        # Run ranking
        ranked_results = rank(query, documents, vector_scores, bm25_scores)
        
        # Display results
        print(f"Found {len(ranked_results)} results")
        print()
        
        for j, result in enumerate(ranked_results, 1):
            print(f"  {j}. {result.video_id}")
            print(f"     Final Score: {result.final_score:.3f}")
            print(f"     Vector Score: {result.vector_score:.3f}")
            print(f"     BM25 Score: {result.bm25_score:.3f}")
            print(f"     Keyword Bonus: {result.keyword_bonus_score:.3f}")
            
            # Generate explanation
            explanation = explain_match(query, {
                "transcript": result.transcript,
                "ocr_text": result.ocr_text,
                "objects": result.objects
            })
            print(f"     Why: {explanation}")
            print()
        
        print()


def main():
    """Main entry point for ranking tests."""
    test_ranking()
    
    print("=" * 80)
    print("RANKING TESTS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
