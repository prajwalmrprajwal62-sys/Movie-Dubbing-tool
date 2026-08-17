"""
Character Manager — Persistent voice identity across the full movie.

Uses pitch-based (F0) gender classification to create stable character profiles
that don't change across scenes. Extracts multiple reference clips per speaker.
"""

import librosa
import numpy as np
from pathlib import Path
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class CharacterManager:
    """
    Manages per-character voice identity across the entire movie.
    
    How it works:
    1. After diarization, groups all segments by speaker ID
    2. Classifies gender per speaker using median F0 pitch analysis
    3. Extracts MULTIPLE reference clips (top 3 cleanest) per speaker
    4. Assigns distinct TTS voices per gender to prevent swaps
    """
    
    MALE_THRESHOLD = 165.0  # Hz — below this = male, above = female
    
    def __init__(self, vocal_path: str):
        self.vocal_path = str(vocal_path)
        self.characters = {}
    
    def analyze_speakers(self, diarization_segments: list) -> dict:
        """Build character profiles from diarization output."""
        
        # Group segments by speaker
        speaker_segs = defaultdict(list)
        for seg in diarization_segments:
            # Handle both dict and object formats
            if isinstance(seg, dict):
                spk = seg.get('speaker_id') or seg.get('speaker', 'UNKNOWN')
                start = seg.get('start', 0)
                end = seg.get('end', 0)
            else:
                spk = getattr(seg, 'speaker_id', getattr(seg, 'speaker', 'UNKNOWN'))
                start = getattr(seg, 'start', 0)
                end = getattr(seg, 'end', 0)
            speaker_segs[spk].append({'start': start, 'end': end})
        
        logger.info(f"Analyzing {len(speaker_segs)} unique speakers...")
        
        for speaker_id, segments in speaker_segs.items():
            gender, median_f0, confidence = self._detect_gender(segments)
            best_refs = self._find_best_references(segments, top_k=3)
            total_time = sum(s['end'] - s['start'] for s in segments)
            
            self.characters[speaker_id] = {
                'gender': gender,
                'median_f0': median_f0,
                'confidence': confidence,
                'reference_clips': best_refs,
                'segment_count': len(segments),
                'total_speaking_time': total_time,
            }
            
            logger.info(
                f"  {speaker_id}: {gender} (F0: {median_f0:.0f} Hz, "
                f"confidence: {confidence:.0%}, {len(segments)} segments, "
                f"{total_time:.1f}s total)"
            )
        
        males = sum(1 for c in self.characters.values() if c['gender'] == 'male')
        females = sum(1 for c in self.characters.values() if c['gender'] == 'female')
        unknown = sum(1 for c in self.characters.values() if c['gender'] == 'unknown')
        logger.info(f"Character Summary: {males} male, {females} female, {unknown} unknown")
        
        return self.characters
    
    def _detect_gender(self, segments: list, max_samples: int = 15) -> tuple:
        """Detect gender using median F0 across multiple segments."""
        all_f0 = []
        
        for seg in segments[:max_samples]:
            try:
                duration = min(seg['end'] - seg['start'], 5.0)
                if duration < 0.5:
                    continue
                y, sr = librosa.load(
                    self.vocal_path, sr=16000,
                    offset=seg['start'], duration=duration
                )
                f0, voiced_flag, voiced_probs = librosa.pyin(
                    y, fmin=50, fmax=300, sr=sr
                )
                voiced = f0[~np.isnan(f0)]
                all_f0.extend(voiced.tolist())
            except Exception as e:
                logger.debug(f"F0 extraction failed for segment {seg['start']:.1f}s: {e}")
                continue
        
        if len(all_f0) < 10:
            return 'unknown', 0.0, 0.0
        
        median = float(np.median(all_f0))
        distance = abs(median - self.MALE_THRESHOLD)
        confidence = min(distance / 50.0, 1.0)
        gender = 'male' if median < self.MALE_THRESHOLD else 'female'
        
        return gender, median, confidence
    
    def _find_best_references(self, segments: list, top_k: int = 3) -> list:
        """Find the cleanest, ideal-length segments as reference clips."""
        scored = []
        for seg in segments:
            duration = seg['end'] - seg['start']
            if duration < 2.0 or duration > 15.0:
                continue
            score = min(duration, 10.0)
            if 4.0 <= duration <= 8.0:
                score *= 2.0
            elif 3.0 <= duration <= 10.0:
                score *= 1.5
            scored.append((score, seg))
        
        scored.sort(key=lambda x: -x[0])
        return [s[1] for s in scored[:top_k]]
    
    def get_voice_config(self, speaker_id: str) -> dict:
        """Get voice configuration for a speaker."""
        char = self.characters.get(speaker_id, {})
        return {
            'gender': char.get('gender', 'unknown'),
            'best_reference': char.get('reference_clips', [None])[0] if char.get('reference_clips') else None,
            'all_references': char.get('reference_clips', []),
            'confidence': char.get('confidence', 0.0),
        }
    
    def validate_voice_match(self, speaker_id: str, reference_path: str) -> bool:
        """Cross-check: Verify the reference audio gender matches the speaker's classified gender."""
        char = self.characters.get(speaker_id)
        if not char or char['gender'] == 'unknown':
            return True
        
        try:
            y, sr = librosa.load(reference_path, sr=16000)
            f0, _, _ = librosa.pyin(y, fmin=50, fmax=300, sr=sr)
            voiced = f0[~np.isnan(f0)]
            
            if len(voiced) < 5:
                return True
            
            ref_median = float(np.median(voiced))
            ref_gender = 'male' if ref_median < self.MALE_THRESHOLD else 'female'
            
            if ref_gender != char['gender']:
                logger.warning(
                    f"GENDER MISMATCH for {speaker_id}: "
                    f"Speaker is {char['gender']} but reference clip is {ref_gender}. "
                    f"Speaker F0={char['median_f0']:.0f}Hz, Ref F0={ref_median:.0f}Hz"
                )
                return False
            return True
        except Exception:
            return True
