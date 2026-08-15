"""
CLI test script to validate the extraction pipeline on a single video.
Run this before integrating with the full API to verify all modules work.
"""

import sys
import json
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent))

from backend.document_combiner import DocumentCombiner
from backend.extract.video_extractor import VideoExtractor


def test_single_video(video_path: str, video_id: str = "test_video"):
    """
    Test the full extraction pipeline on a single video.
    
    Args:
        video_path: Path to the video file
        video_id: ID to use for the video
    """
    print("=" * 80)
    print("TESTING EXTRACTION PIPELINE")
    print("=" * 80)
    print(f"Video path: {video_path}")
    print(f"Video ID: {video_id}")
    print()
    
    # Check if video exists
    if not Path(video_path).exists():
        print(f"ERROR: Video file not found: {video_path}")
        return False
    
    # Test video extraction first
    print("Step 1: Testing video extraction...")
    extractor = VideoExtractor()
    try:
        duration = extractor.get_video_duration(video_path)
        print(f"  ✓ Duration: {duration:.2f} seconds")
        
        # Generate a test thumbnail
        thumbnail_path = f"data/thumbnails/{video_id}.jpg"
        success = extractor.generate_thumbnail(video_path, thumbnail_path)
        if success:
            print(f"  ✓ Thumbnail generated: {thumbnail_path}")
        else:
            print(f"  ✗ Thumbnail generation failed")
    except Exception as e:
        print(f"  ✗ Video extraction failed: {e}")
        return False
    
    print()
    
    # Test full document combination
    print("Step 2: Testing full document combination...")
    combiner = DocumentCombiner()
    
    try:
        document = combiner.create_combined_document(
            video_path,
            video_id,
            original_caption=None,  # Set to None if no caption available
            num_frames=5
        )
        
        print("  ✓ Document created successfully")
        print()
        
        # Display results
        print("DOCUMENT CONTENTS:")
        print("-" * 80)
        print(f"Video ID: {document['video_id']}")
        print(f"Duration: {document['duration']:.2f} seconds")
        print()
        
        print("TRANSCRIPT:")
        print(f"  {document['transcript'][:200]}..." if len(document['transcript']) > 200 else f"  {document['transcript']}")
        print()
        
        print("OCR TEXT:")
        print(f"  {document['ocr_text'][:200]}..." if len(document['ocr_text']) > 200 else f"  {document['ocr_text']}")
        print()
        
        print("DETECTED OBJECTS:")
        print(f"  {', '.join(document['objects']) if document['objects'] else 'None'}")
        print()
        
        print("COMBINED TEXT (for embedding):")
        print(f"  {document['combined_text'][:300]}..." if len(document['combined_text']) > 300 else f"  {document['combined_text']}")
        print()
        
        print("METADATA:")
        for key, value in document['metadata'].items():
            print(f"  {key}: {value}")
        
        print()
        print("=" * 80)
        print("PIPELINE TEST PASSED ✓")
        print("=" * 80)
        
        # Save document to JSON for inspection
        output_path = f"test_output_{video_id}.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(document, f, indent=2, ensure_ascii=False)
        print(f"Document saved to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Document combination failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main entry point for CLI testing."""
    if len(sys.argv) < 2:
        print("Usage: python test_pipeline.py <video_path> [video_id]")
        print()
        print("Example:")
        print("  python test_pipeline.py data/videos/sample.mp4")
        print("  python test_pipeline.py data/videos/sample.mp4 my_video")
        sys.exit(1)
    
    video_path = sys.argv[1]
    video_id = sys.argv[2] if len(sys.argv) > 2 else "test_video"
    
    success = test_single_video(video_path, video_id)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
