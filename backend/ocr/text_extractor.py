"""
OCR (Optical Character Recognition) module using EasyOCR.
Extracts text from video frames (on-screen text, captions, etc.).
"""

import logging
import cv2
import numpy as np
from typing import List, Optional
import time

# Try to import EasyOCR, but handle gracefully if not available
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    logging.warning("EasyOCR not available, OCR will use stub implementation")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCRTextExtractor:
    """Extracts text from images using EasyOCR."""
    
    def __init__(self, use_gpu: bool = False, retry_on_failure: bool = True):
        """
        Initialize the OCR text extractor.
        
        Args:
            use_gpu: Whether to use GPU acceleration (default: False for CPU)
            retry_on_failure: Whether to retry once if OCR fails (default: True)
        """
        self.use_gpu = use_gpu
        self.retry_on_failure = retry_on_failure
        self.reader = None
        self.use_stub = not EASYOCR_AVAILABLE
        self._stub_fallback_attempted = False
        
        if not self.use_stub:
            logger.info(f"Initializing EasyOCR (use_gpu={use_gpu})...")
    
    def load_model(self):
        """Load the EasyOCR model (lazy loading to save startup time)."""
        if self.use_stub:
            logger.warning("Using stub OCR implementation (EasyOCR not available)")
            return
        
        if self.reader is None:
            try:
                logger.info("Loading EasyOCR reader...")
                # Use English only for speed, can add more languages if needed
                self.reader = easyocr.Reader(['en'], gpu=self.use_gpu)
                logger.info("EasyOCR reader loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load EasyOCR: {e}")
                if self.retry_on_failure and not self._stub_fallback_attempted:
                    logger.info("Falling back to stub implementation...")
                    self.use_stub = True
                    self._stub_fallback_attempted = True
                else:
                    raise
    
    def extract_text_from_image(self, image: np.ndarray) -> dict:
        """
        Extract text from a single image/frame.
        
        Args:
            image: Image as numpy array (from cv2)
            
        Returns:
            Dictionary with OCR results:
            {
                "text": "combined text from all detections",
                "detections": [
                    {"bbox": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]], "text": "detected text", "confidence": 0.95},
                    ...
                ]
            }
        """
        if self.use_stub:
            return self._stub_extract_text(image)
        
        self.load_model()
        
        try:
            # Run OCR
            results = self.reader.readtext(image)
            
            # Process results
            detections = []
            text_parts = []
            
            for (bbox, text, confidence) in results:
                # Filter low-confidence detections
                if confidence > 0.5:
                    detections.append({
                        "bbox": bbox,
                        "text": text,
                        "confidence": float(confidence)
                    })
                    text_parts.append(text)
            
            combined_text = " ".join(text_parts)
            
            result = {
                "text": combined_text,
                "detections": detections,
                "detection_count": len(detections)
            }
            
            logger.debug(f"OCR found {len(detections)} text regions")
            return result
            
        except Exception as e:
            logger.error(f"OCR failed: {e}")
            if self.retry_on_failure and not self._stub_fallback_attempted:
                logger.info("Falling back to stub implementation...")
                self.use_stub = True
                self._stub_fallback_attempted = True
                return self._stub_extract_text(image)
            else:
                return {
                    "text": "",
                    "detections": [],
                    "error": str(e)
                }
    
    def _stub_extract_text(self, image: np.ndarray) -> dict:
        """
        Stub implementation when EasyOCR is not available or fails.
        Returns empty results with a clear indicator.
        """
        logger.debug("Using stub OCR implementation")
        return {
            "text": "",
            "detections": [],
            "stub": True,
            "note": "OCR is using stub implementation - EasyOCR not available or failed"
        }
    
    def extract_text_from_frames(self, frames: List[np.ndarray]) -> dict:
        """
        Extract text from multiple frames and combine results.
        
        Args:
            frames: List of images as numpy arrays
            
        Returns:
            Dictionary with combined OCR results from all frames
        """
        all_detections = []
        all_text_parts = []
        
        for i, frame in enumerate(frames):
            logger.debug(f"Processing frame {i+1}/{len(frames)}")
            result = self.extract_text_from_image(frame)
            
            if "error" not in result:
                all_detections.extend(result.get("detections", []))
                if result.get("text"):
                    all_text_parts.append(result.get("text", ""))
        
        # Combine text from all frames, removing duplicates
        combined_text = " ".join(all_text_parts)
        
        # Deduplicate while preserving order
        seen = set()
        unique_text_parts = []
        for part in all_text_parts:
            words = part.split()
            for word in words:
                word_lower = word.lower()
                if word_lower not in seen:
                    seen.add(word_lower)
                    unique_text_parts.append(word)
        
        deduplicated_text = " ".join(unique_text_parts)
        
        result = {
            "text": deduplicated_text,
            "detections": all_detections,
            "total_detections": len(all_detections),
            "frames_processed": len(frames)
        }
        
        logger.info(f"OCR complete: {len(all_detections)} detections from {len(frames)} frames")
        return result
    
    def extract_text_from_video(
        self, 
        video_path: str, 
        num_frames: int = 5
    ) -> dict:
        """
        Extract text from a video by sampling frames.
        
        Args:
            video_path: Path to the video file
            num_frames: Number of frames to sample (default: 5)
            
        Returns:
            Dictionary with combined OCR results
        """
        from backend.extract.video_extractor import VideoExtractor
        
        # Extract sample frames
        extractor = VideoExtractor()
        frames = extractor.extract_sample_frames(video_path, num_frames)
        
        if not frames:
            logger.warning(f"No frames extracted from {video_path}")
            return {
                "text": "",
                "detections": [],
                "error": "No frames extracted"
            }
        
        # Run OCR on frames
        return self.extract_text_from_frames(frames)


# Singleton instance for reuse across the application
_ocr_instance = None

def get_ocr_extractor(use_gpu: bool = False) -> OCRTextExtractor:
    """
    Get or create a singleton OCRTextExtractor instance.
    
    Args:
        use_gpu: Whether to use GPU acceleration
        
    Returns:
        OCRTextExtractor instance
    """
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = OCRTextExtractor(use_gpu=use_gpu)
    return _ocr_instance


def extract_text_from_video(video_path: str, num_frames: int = 5) -> str:
    """
    Quick wrapper to extract text from a video and get just the text.
    
    Args:
        video_path: Path to the video file
        num_frames: Number of frames to sample
        
    Returns:
        Extracted text as a string
    """
    extractor = get_ocr_extractor()
    result = extractor.extract_text_from_video(video_path, num_frames)
    return result.get("text", "")
