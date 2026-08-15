"""
Document combination module - combines ASR, OCR, object detection, and metadata
into a single searchable document per video.
"""

import logging
from typing import Dict, Optional
from pathlib import Path

from backend.asr.transcriber import ASRTranscriber
from backend.ocr.text_extractor import OCRTextExtractor
from backend.objects.object_detector import ObjectDetector
from backend.extract.video_extractor import VideoExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentCombiner:
    """Combines multiple extraction results into a single searchable document."""
    
    def __init__(
        self,
        asr_model_size: str = "tiny",
        ocr_use_gpu: bool = False,
        yolo_model_size: str = "n"
    ):
        """
        Initialize the document combiner with all extractors.
        
        Args:
            asr_model_size: Whisper model size ("tiny" or "base")
            ocr_use_gpu: Whether to use GPU for OCR
            yolo_model_size: YOLO model size ("n" for nano)
        """
        self.video_extractor = VideoExtractor()
        self.asr_transcriber = ASRTranscriber(model_size=asr_model_size)
        self.ocr_extractor = OCRTextExtractor(use_gpu=ocr_use_gpu)
        self.object_detector = ObjectDetector(model_size=yolo_model_size)
    
    def create_combined_document(
        self,
        video_path: str,
        video_id: str,
        original_caption: Optional[str] = None,
        num_frames: int = 5
    ) -> Dict:
        """
        Create a combined document from all extraction results.
        
        Args:
            video_path: Path to the video file
            video_id: Unique identifier for the video
            original_caption: Optional original caption (e.g., from MSR-VTT dataset)
            num_frames: Number of frames to sample for OCR and object detection
            
        Returns:
            Dictionary with combined document and metadata:
            {
                "video_id": "video_id",
                "video_path": "path/to/video.mp4",
                "combined_text": "full combined text for embedding",
                "transcript": "speech transcript",
                "ocr_text": "on-screen text",
                "objects": ["detected objects"],
                "original_caption": "original caption if provided",
                "duration": 15.5,
                "metadata": {...}
            }
        """
        logger.info(f"Processing video: {video_id}")
        
        # Get video duration
        try:
            duration = self.video_extractor.get_video_duration(video_path)
        except Exception as e:
            logger.error(f"Failed to get video duration: {e}")
            duration = 0.0
        
        # Extract transcript (ASR)
        logger.info("Extracting transcript...")
        asr_result = self.asr_transcriber.transcribe_video(video_path)
        transcript = asr_result.get("text", "").strip()
        
        # Extract OCR text
        logger.info("Extracting OCR text...")
        ocr_result = self.ocr_extractor.extract_text_from_video(video_path, num_frames)
        ocr_text = ocr_result.get("text", "").strip()
        
        # Detect objects
        logger.info("Detecting objects...")
        object_result = self.object_detector.detect_objects_in_video(video_path, num_frames)
        objects = object_result.get("objects", [])
        
        # Build combined text with clear section labels
        # This structure helps the embedding model understand the different content types
        combined_parts = []
        
        if original_caption:
            combined_parts.append(f"CAPTION: {original_caption}")
        
        if transcript:
            combined_parts.append(f"TRANSCRIPT: {transcript}")
        
        if ocr_text:
            combined_parts.append(f"ON_SCREEN_TEXT: {ocr_text}")
        
        if objects:
            objects_str = ", ".join(objects)
            combined_parts.append(f"VISIBLE_OBJECTS: {objects_str}")
        
        combined_text = " | ".join(combined_parts)
        
        # Build result document
        document = {
            "video_id": video_id,
            "video_path": video_path,
            "combined_text": combined_text,
            "transcript": transcript,
            "ocr_text": ocr_text,
            "objects": objects,
            "original_caption": original_caption or "",
            "duration": duration,
            "metadata": {
                "asr_language": asr_result.get("language"),
                "ocr_detection_count": ocr_result.get("total_detections", 0),
                "object_detection_count": object_result.get("total_detections", 0),
                "frames_processed": num_frames
            }
        }
        
        logger.info(f"Document created for {video_id}: {len(combined_text)} characters")
        return document
    
    def create_documents_batch(
        self,
        video_paths: Dict[str, str],
        captions: Optional[Dict[str, str]] = None,
        num_frames: int = 5
    ) -> Dict[str, Dict]:
        """
        Create combined documents for multiple videos.
        
        Args:
            video_paths: Dictionary mapping video_id -> video_path
            captions: Optional dictionary mapping video_id -> original caption
            num_frames: Number of frames to sample for OCR and object detection
            
        Returns:
            Dictionary mapping video_id -> combined document
        """
        if captions is None:
            captions = {}
        
        documents = {}
        failed_videos = {}
        
        for video_id, video_path in video_paths.items():
            try:
                caption = captions.get(video_id)
                document = self.create_combined_document(
                    video_path,
                    video_id,
                    original_caption=caption,
                    num_frames=num_frames
                )
                documents[video_id] = document
            except Exception as e:
                logger.error(f"Failed to process video {video_id}: {e}")
                failed_videos[video_id] = str(e)
        
        logger.info(f"Batch processing complete: {len(documents)} succeeded, {len(failed_videos)} failed")
        
        return {
            "documents": documents,
            "failed": failed_videos
        }


# Convenience function for quick usage
def create_document(
    video_path: str,
    video_id: str,
    original_caption: Optional[str] = None
) -> Dict:
    """
    Quick wrapper to create a combined document for a single video.
    
    Args:
        video_path: Path to the video file
        video_id: Unique identifier for the video
        original_caption: Optional original caption
        
    Returns:
        Combined document dictionary
    """
    combiner = DocumentCombiner()
    return combiner.create_combined_document(video_path, video_id, original_caption)
