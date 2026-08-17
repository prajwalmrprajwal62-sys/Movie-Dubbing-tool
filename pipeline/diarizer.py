import os
import logging
import torch
import gc
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class DiarizedSegment:
    start: float
    end: float
    text: str
    speaker_id: str
    words: List[Dict[str, Any]] = None

@dataclass
class DiarizationResult:
    segments: List[DiarizedSegment]
    num_speakers: int
    speaker_map: Dict[str, str]

def diarize_audio(
    audio_path: Path, 
    transcription_segments: List[Dict[str, Any]], 
    min_speakers: int = 2, 
    max_speakers: int = 8
) -> DiarizationResult:
    """
    Performs speaker diarization and assigns a speaker ID to each transcription segment.
    
    WHY we run diarization on the Demucs dialogue stem (not raw audio):
    Music and sound effects (SFX) in the raw audio can severely confuse the diarization model,
    leading to false speaker detections or completely failing to identify the correct number of speakers.
    """
    hf_token = os.environ.get('HF_TOKEN')
    if not hf_token:
        logger.warning("HF_TOKEN environment variable not set. Diarization may fail if the model requires authentication.")
    
    diarization = None
    try:
        from pyannote.audio import Pipeline
        
        logger.info(f"Loading pyannote/speaker-diarization-3.1 model...")
        pipeline = Pipeline.from_pretrained(
            'pyannote/speaker-diarization-3.1', 
            use_auth_token=hf_token
        )
        
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
        
        logger.info(f"Running diarization on {audio_path}...")
        # Diarization output is an Annotation object
        diarization = pipeline(
            str(audio_path), 
            min_speakers=min_speakers, 
            max_speakers=max_speakers
        )
        
        # Explicit GPU memory cleanup
        del pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        logger.error(f"Diarization failed: {e}. Falling back to single-speaker mode.")
        # Ensure cleanup on failure
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    diarized_segments = []
    speaker_set = set()
    
    if diarization is None:
        # Fallback to single speaker
        for seg in transcription_segments:
            speaker_id = "SPEAKER_00"
            speaker_set.add(speaker_id)
            diarized_segments.append(
                DiarizedSegment(
                    start=seg.get("start", 0.0),
                    end=seg.get("end", 0.0),
                    text=seg.get("text", ""),
                    speaker_id=speaker_id,
                    words=seg.get("words", [])
                )
            )
    else:
        # Merge diarization output with transcription segments
        for seg in transcription_segments:
            seg_start = seg.get("start", 0.0)
            seg_end = seg.get("end", 0.0)
            
            # Find the speaker that overlaps the most with this segment
            best_speaker = "SPEAKER_00" # default fallback
            max_overlap = 0.0
            
            # diarization.itertracks(yield_label=True) yields (segment, track, label)
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                # Calculate overlap
                overlap_start = max(seg_start, turn.start)
                overlap_end = min(seg_end, turn.end)
                overlap = max(0.0, overlap_end - overlap_start)
                
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_speaker = speaker
            
            speaker_set.add(best_speaker)
            diarized_segments.append(
                DiarizedSegment(
                    start=seg_start,
                    end=seg_end,
                    text=seg.get("text", ""),
                    speaker_id=best_speaker,
                    words=seg.get("words", [])
                )
            )

    speaker_list = sorted(list(speaker_set))
    speaker_map = {old_id: f"speaker_{i}" for i, old_id in enumerate(speaker_list)}
    
    # Rename speakers to a simpler format
    for seg in diarized_segments:
        seg.speaker_id = speaker_map[seg.speaker_id]
        
    logger.info(f"Diarization complete. Found {len(speaker_list)} speakers.")
    
    return DiarizationResult(
        segments=diarized_segments,
        num_speakers=len(speaker_list),
        speaker_map=speaker_map
    )

if __name__ == '__main__':
    # Mock usage
    dummy_audio_path = Path("dummy_dialogue_stem.wav")
    dummy_transcription = [
        {"start": 0.0, "end": 2.5, "text": "Hello, how are you?", "words": []},
        {"start": 3.0, "end": 5.0, "text": "I am fine, thank you.", "words": []}
    ]
    
    logger.info("Testing diarizer module...")
    # This will likely fallback since there's no real audio file and we might not have HF_TOKEN or pyannote
    result = diarize_audio(dummy_audio_path, dummy_transcription)
    logger.info(f"Result: {result}")
