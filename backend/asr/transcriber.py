"""
ASR (Automatic Speech Recognition) module using faster-whisper.
Uses the tiny or base model with CPU and int8 quantization for efficiency.
"""

import logging
from typing import Optional
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ASRTranscriber:
    """Transcribes audio from video files using faster-whisper."""
    
    def __init__(self, model_size: str = "tiny", device: str = "cpu", compute_type: str = "int8"):
        """
        Initialize the ASR transcriber.
        
        Args:
            model_size: Model size - "tiny" (fastest, less accurate) or "base" (slower, more accurate)
            device: Device to run on - "cpu" or "cuda"
            compute_type: Computation type - "int8" (fastest, quantized) or "float16"/"float32"
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.model = None
        logger.info(f"Initializing faster-whisper with model={model_size}, device={device}, compute_type={compute_type}")
    
    def load_model(self):
        """Load the Whisper model (lazy loading to save startup time)."""
        if self.model is None:
            try:
                logger.info(f"Loading Whisper model '{self.model_size}'...")
                self.model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type
                )
                logger.info("Whisper model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load Whisper model: {e}")
                raise
    
    def transcribe_audio(self, audio_path: str, language: Optional[str] = None) -> dict:
        """
        Transcribe audio file to text.
        
        Args:
            audio_path: Path to the audio file (or video file with audio)
            language: Language code (e.g., "en", "es"). If None, auto-detects.
            
        Returns:
            Dictionary with transcription results:
            {
                "text": "full transcript",
                "segments": [
                    {"start": 0.0, "end": 2.5, "text": "segment text"},
                    ...
                ],
                "language": "detected language"
            }
        """
        self.load_model()
        
        try:
            logger.info(f"Transcribing {audio_path}...")
            
            # Transcribe with language detection if not specified
            segments, info = self.model.transcribe(
                audio_path,
                language=language,
                beam_size=5,
                vad_filter=True,  # Voice Activity Detection to remove silence
                word_timestamps=False
            )
            
            # Collect all segments
            segment_list = []
            full_text_parts = []
            
            for segment in segments:
                segment_list.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip()
                })
                full_text_parts.append(segment.text.strip())
            
            full_text = " ".join(full_text_parts)
            
            result = {
                "text": full_text,
                "segments": segment_list,
                "language": info.language,
                "language_probability": info.language_probability
            }
            
            logger.info(f"Transcription complete: {len(full_text)} characters, language={info.language}")
            return result
            
        except Exception as e:
            logger.error(f"Transcription failed for {audio_path}: {e}")
            return {
                "text": "",
                "segments": [],
                "language": None,
                "error": str(e)
            }
    
    def transcribe_video(self, video_path: str, language: Optional[str] = None) -> dict:
        """
        Transcribe audio from a video file directly.
        
        Args:
            video_path: Path to the video file
            language: Language code (e.g., "en", "es"). If None, auto-detects.
            
        Returns:
            Dictionary with transcription results (same format as transcribe_audio)
        """
        # faster-whisper can handle video files directly if they have audio
        return self.transcribe_audio(video_path, language)
    
    def get_transcript_text_only(self, video_path: str, language: Optional[str] = None) -> str:
        """
        Convenience method to get just the transcript text.
        
        Args:
            video_path: Path to the video file
            language: Language code (e.g., "en", "es"). If None, auto-detects.
            
        Returns:
            Transcript text as a string, or empty string on failure
        """
        result = self.transcribe_video(video_path, language)
        return result.get("text", "")


# Singleton instance for reuse across the application
_transcriber_instance = None

def get_transcriber(model_size: str = "tiny") -> ASRTranscriber:
    """
    Get or create a singleton ASRTranscriber instance.
    
    Args:
        model_size: Model size to use ("tiny" or "base")
        
    Returns:
        ASRTranscriber instance
    """
    global _transcriber_instance
    if _transcriber_instance is None:
        _transcriber_instance = ASRTranscriber(model_size=model_size)
    return _transcriber_instance


def transcribe_video(video_path: str, language: Optional[str] = None) -> str:
    """
    Quick wrapper to transcribe a video and get just the text.
    
    Args:
        video_path: Path to the video file
        language: Language code (e.g., "en", "es"). If None, auto-detects.
        
    Returns:
        Transcript text as a string
    """
    transcriber = get_transcriber()
    return transcriber.get_transcript_text_only(video_path, language)
