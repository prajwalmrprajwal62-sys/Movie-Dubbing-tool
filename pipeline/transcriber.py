import logging
import gc
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional, Any

import torch
import whisperx

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class TranscriptionSegment:
    """Represents a single segment of transcribed text with exact timings."""
    text: str
    start: float
    end: float
    words: List[Dict[str, Any]]
    language: str

@dataclass
class TranscriptionResult:
    """Stores the complete result of the transcription process."""
    segments: List[TranscriptionSegment]
    language: str
    duration: float

def transcribe_audio(audio_path: Path, language: Optional[str] = None) -> TranscriptionResult:
    """
    Transcribes audio using WhisperX and performs forced alignment for word-level timestamps.
    Handles long audio seamlessly through WhisperX chunking.
    
    Args:
        audio_path: Path to the input audio file.
        language: Optional language code (e.g., 'en'). If None, auto-detects.
        
    Returns:
        TranscriptionResult containing aligned segments and metadata.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    logger.info(f"Loading WhisperX model (large-v3-turbo) on {device}...")
    # Load the base WhisperX model
    model = whisperx.load_model('large-v3-turbo', device=device, compute_type=compute_type)
    
    logger.info(f"Loading audio from {audio_path}...")
    # WhisperX loads the audio and handles necessary resampling internally
    audio = whisperx.load_audio(str(audio_path))
    
    logger.info("Transcribing audio...")
    # Transcribe audio. WhisperX handles chunking internally for long audio.
    result = model.transcribe(audio, batch_size=16, language=language)
    detected_language = result["language"]
    
    # We free the base model explicitly before alignment to manage GPU memory.
    # GPU memory management is crucial for heavy models on 16GB VRAM (T4).
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # WHY forced alignment? Whisper models output timestamps that tend to drift or hallucinate over long audio segments.
    # Forced alignment models (like Wav2Vec2) align the transcribed text precisely with the audio waveform,
    # giving millisecond-accurate word-level timestamps. This is critical for dubbing and lip-syncing modules downstream.
    logger.info(f"Loading alignment model for language: {detected_language}...")
    model_a, metadata = whisperx.load_align_model(language_code=detected_language, device=device)
    
    logger.info("Performing forced alignment...")
    aligned_result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
    
    # Clean up alignment model memory
    del model_a
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    logger.info("Structuring transcription results...")
    structured_segments = []
    for seg in aligned_result["segments"]:
        structured_segments.append(TranscriptionSegment(
            text=seg.get("text", "").strip(),
            start=seg.get("start", 0.0),
            end=seg.get("end", 0.0),
            words=seg.get("words", []),
            language=detected_language
        ))
        
    # Estimate total duration
    duration = 0.0
    if structured_segments:
        duration = structured_segments[-1].end
        
    logger.info(f"Transcription completed with {len(structured_segments)} segments.")
    return TranscriptionResult(
        segments=structured_segments,
        language=detected_language,
        duration=duration
    )

if __name__ == "__main__":
    import sys
    
    # Setup testing block for standalone execution
    if len(sys.argv) < 2:
        print("Usage: python transcriber.py <path_to_audio_file>")
        sys.exit(1)
        
    test_audio = Path(sys.argv[1])
    try:
        res = transcribe_audio(test_audio)
        print("--- Transcription Successful ---")
        print(f"Detected Language: {res.language}")
        print(f"Total Duration (sec): {res.duration:.2f}")
        print(f"Total Segments: {len(res.segments)}")
        
        if res.segments:
            first = res.segments[0]
            print(f"\nFirst Segment: [{first.start:.2f} - {first.end:.2f}] {first.text}")
            if first.words:
                print(f"First Word Alignment: {first.words[0]}")
    except Exception as e:
        logger.error(f"Error during standalone testing: {e}")
