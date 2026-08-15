"""
Object detection module using YOLOv8n (nano model).
Detects objects in video frames for semantic search enrichment.
"""

import logging
import cv2
import numpy as np
from typing import List, Dict, Optional
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ObjectDetector:
    """Detects objects in images using YOLOv8n."""
    
    def __init__(self, model_size: str = "n", confidence_threshold: float = 0.3):
        """
        Initialize the object detector.
        
        Args:
            model_size: YOLO model size - "n" (nano, fastest), "s" (small), "m" (medium), "l" (large)
            confidence_threshold: Minimum confidence for detection (default: 0.3)
        """
        self.model_size = model_size
        self.confidence_threshold = confidence_threshold
        self.model = None
        logger.info(f"Initializing YOLOv8{model_size} with confidence_threshold={confidence_threshold}")
    
    def load_model(self):
        """Load the YOLO model (lazy loading to save startup time)."""
        if self.model is None:
            try:
                logger.info(f"Loading YOLOv8{self.model_size} model...")
                # Load the nano model from ultralytics hub
                model_name = f"yolov8{self.model_size}.pt"
                self.model = YOLO(model_name)
                logger.info(f"YOLOv8{self.model_size} model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                raise
    
    def detect_objects(self, image: np.ndarray) -> dict:
        """
        Detect objects in a single image/frame.
        
        Args:
            image: Image as numpy array (from cv2)
            
        Returns:
            Dictionary with detection results:
            {
                "objects": ["person", "car", "dog", ...],
                "detections": [
                    {"class": "person", "confidence": 0.95, "bbox": [x, y, w, h]},
                    ...
                ],
                "count": 3
            }
        """
        self.load_model()
        
        try:
            # Run inference
            results = self.model(image, conf=self.confidence_threshold, verbose=False)
            
            # Process results
            detections = []
            object_names = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get class name and confidence
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = self.model.names[class_id]
                        
                        # Get bounding box
                        bbox = box.xyxy[0].cpu().numpy().tolist()
                        
                        detections.append({
                            "class": class_name,
                            "confidence": confidence,
                            "bbox": bbox
                        })
                        
                        object_names.append(class_name)
            
            # Count occurrences of each object
            object_counts = {}
            for obj in object_names:
                object_counts[obj] = object_counts.get(obj, 0) + 1
            
            # Create descriptive object list with counts
            object_list = [f"{count} {obj}" if count > 1 else obj for obj, count in object_counts.items()]
            
            result = {
                "objects": object_list,
                "object_counts": object_counts,
                "detections": detections,
                "count": len(detections)
            }
            
            logger.debug(f"Detected {len(detections)} objects: {object_list}")
            return result
            
        except Exception as e:
            logger.error(f"Object detection failed: {e}")
            return {
                "objects": [],
                "detections": [],
                "error": str(e)
            }
    
    def detect_objects_from_frames(self, frames: List[np.ndarray]) -> dict:
        """
        Detect objects in multiple frames and combine results.
        
        Args:
            frames: List of images as numpy arrays
            
        Returns:
            Dictionary with combined detection results from all frames
        """
        all_detections = []
        all_object_names = []
        
        for i, frame in enumerate(frames):
            logger.debug(f"Processing frame {i+1}/{len(frames)}")
            result = self.detect_objects(frame)
            
            if "error" not in result:
                all_detections.extend(result.get("detections", []))
                all_object_names.extend(result.get("objects", []))
        
        # Aggregate object counts across all frames
        object_counts = {}
        for obj in all_object_names:
            # Parse "2 person" -> "person" for counting
            obj_name = obj.split()[-1] if " " in obj else obj
            object_counts[obj_name] = object_counts.get(obj_name, 0) + 1
        
        # Create descriptive object list with total counts
        object_list = [f"{count} {obj}" if count > 1 else obj for obj, count in object_counts.items()]
        
        result = {
            "objects": object_list,
            "object_counts": object_counts,
            "detections": all_detections,
            "total_detections": len(all_detections),
            "frames_processed": len(frames)
        }
        
        logger.info(f"Object detection complete: {len(all_detections)} detections from {len(frames)} frames")
        return result
    
    def detect_objects_in_video(
        self, 
        video_path: str, 
        num_frames: int = 5
    ) -> dict:
        """
        Detect objects in a video by sampling frames.
        
        Args:
            video_path: Path to the video file
            num_frames: Number of frames to sample (default: 5)
            
        Returns:
            Dictionary with combined detection results
        """
        from backend.extract.video_extractor import VideoExtractor
        
        # Extract sample frames
        extractor = VideoExtractor()
        frames = extractor.extract_sample_frames(video_path, num_frames)
        
        if not frames:
            logger.warning(f"No frames extracted from {video_path}")
            return {
                "objects": [],
                "detections": [],
                "error": "No frames extracted"
            }
        
        # Run object detection on frames
        return self.detect_objects_from_frames(frames)
    
    def get_object_names_only(self, video_path: str, num_frames: int = 5) -> List[str]:
        """
        Convenience method to get just the detected object names.
        
        Args:
            video_path: Path to the video file
            num_frames: Number of frames to sample
            
        Returns:
            List of detected object names with counts
        """
        result = self.detect_objects_in_video(video_path, num_frames)
        return result.get("objects", [])


# Singleton instance for reuse across the application
_detector_instance = None

def get_object_detector(model_size: str = "n") -> ObjectDetector:
    """
    Get or create a singleton ObjectDetector instance.
    
    Args:
        model_size: YOLO model size (default: "n" for nano)
        
    Returns:
        ObjectDetector instance
    """
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = ObjectDetector(model_size=model_size)
    return _detector_instance


def detect_objects_in_video(video_path: str, num_frames: int = 5) -> List[str]:
    """
    Quick wrapper to detect objects in a video and get just the object names.
    
    Args:
        video_path: Path to the video file
        num_frames: Number of frames to sample
        
    Returns:
        List of detected object names with counts
    """
    detector = get_object_detector()
    return detector.get_object_names_only(video_path, num_frames)
