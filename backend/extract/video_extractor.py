"""
Video extraction module - handles video frame extraction, duration, and thumbnail generation.
Uses OpenCV for video processing.
"""

import cv2
import os
from pathlib import Path
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoExtractor:
    """Extracts frames, duration, and thumbnails from video files."""
    
    def __init__(self):
        """Initialize the video extractor."""
        pass
    
    def get_video_duration(self, video_path: str) -> float:
        """
        Get the duration of a video in seconds.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Duration in seconds as a float
            
        Raises:
            RuntimeError: If video cannot be opened
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        
        try:
            # Get frame count and FPS
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            if fps > 0:
                duration = frame_count / fps
            else:
                # Fallback if FPS is not available
                duration = 0.0
                logger.warning(f"Could not get FPS for {video_path}, using duration 0.0")
            
            return duration
        finally:
            cap.release()
    
    def extract_frame_at_time(self, video_path: str, time_seconds: float) -> Optional[cv2.typing.MatLike]:
        """
        Extract a single frame at a specific timestamp.
        
        Args:
            video_path: Path to the video file
            time_seconds: Timestamp in seconds to extract frame from
            
        Returns:
            Frame as numpy array, or None if extraction fails
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return None
        
        try:
            # Seek to the specific time
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps > 0:
                frame_number = int(time_seconds * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            
            # Read the frame
            ret, frame = cap.read()
            if ret:
                return frame
            else:
                logger.warning(f"Could not read frame at {time_seconds}s from {video_path}")
                return None
        finally:
            cap.release()
    
    def generate_thumbnail(
        self, 
        video_path: str, 
        output_path: str, 
        time_seconds: float = 1.0,
        size: Tuple[int, int] = (320, 180)
    ) -> bool:
        """
        Generate a thumbnail from a video at a specific timestamp.
        
        Args:
            video_path: Path to the video file
            output_path: Path where thumbnail will be saved
            time_seconds: Timestamp to extract frame from (default: 1.0s)
            size: Thumbnail size as (width, height) (default: 320x180 for 16:9)
            
        Returns:
            True if thumbnail was generated successfully, False otherwise
        """
        # Extract frame
        frame = self.extract_frame_at_time(video_path, time_seconds)
        if frame is None:
            # Try first frame if the specified time fails
            logger.warning(f"Failed to extract frame at {time_seconds}s, trying first frame")
            frame = self.extract_frame_at_time(video_path, 0.0)
            if frame is None:
                logger.error(f"Could not extract any frame from {video_path}")
                return False
        
        # Resize frame
        resized_frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save thumbnail
        success = cv2.imwrite(output_path, resized_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if success:
            logger.info(f"Generated thumbnail: {output_path}")
        else:
            logger.error(f"Failed to save thumbnail: {output_path}")
        
        return success
    
    def extract_sample_frames(
        self, 
        video_path: str, 
        num_frames: int = 5,
        output_dir: Optional[str] = None
    ) -> list[cv2.typing.MatLike]:
        """
        Extract evenly spaced sample frames from a video.
        Useful for OCR and object detection.
        
        Args:
            video_path: Path to the video file
            num_frames: Number of frames to extract
            output_dir: Optional directory to save frames to
            
        Returns:
            List of frames as numpy arrays
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return []
        
        frames = []
        
        try:
            duration = self.get_video_duration(video_path)
            if duration == 0:
                logger.warning(f"Video duration is 0 for {video_path}")
                return []
            
            # Calculate timestamps for evenly spaced frames
            timestamps = [i * duration / (num_frames + 1) for i in range(1, num_frames + 1)]
            
            for timestamp in timestamps:
                frame = self.extract_frame_at_time(video_path, timestamp)
                if frame is not None:
                    frames.append(frame)
                    
                    # Save frame if output_dir is specified
                    if output_dir:
                        os.makedirs(output_dir, exist_ok=True)
                        frame_path = os.path.join(output_dir, f"frame_{timestamp:.2f}s.jpg")
                        cv2.imwrite(frame_path, frame)
            
            logger.info(f"Extracted {len(frames)} frames from {video_path}")
            return frames
            
        finally:
            cap.release()
    
    def get_video_info(self, video_path: str) -> dict:
        """
        Get comprehensive information about a video file.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Dictionary with video information
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"error": f"Cannot open video: {video_path}"}
        
        try:
            info = {
                "path": video_path,
                "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "duration": self.get_video_duration(video_path)
            }
            return info
        finally:
            cap.release()


# Convenience function for quick usage
def get_video_duration(video_path: str) -> float:
    """Quick wrapper to get video duration."""
    extractor = VideoExtractor()
    return extractor.get_video_duration(video_path)


def generate_thumbnail(video_path: str, output_path: str) -> bool:
    """Quick wrapper to generate thumbnail."""
    extractor = VideoExtractor()
    return extractor.generate_thumbnail(video_path, output_path)
