import logging
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
import numpy as np
import soundfile as sf

# Conditional import as pyrubberband requires external dependencies (rubberband-cli)
try:
    import pyrubberband as pyrb
except ImportError:
    pyrb = None

# Configure module logger
logger = logging.getLogger(__name__)

class TimingStatus(Enum):
    OK = "ok"
    STRETCHED = "stretched"
    TOO_LONG = "too_long"
    PADDED = "padded"

@dataclass
class TimingResult:
    output_path: Path
    original_duration: float
    target_duration: float
    final_duration: float
    stretch_factor: float
    status: TimingStatus

def apply_crossfade(audio: np.ndarray, sr: int, crossfade_duration: float) -> np.ndarray:
    """
    Applies a linear fade-in and fade-out to the audio array to prevent clicking 
    artifacts at segment boundaries when remixed later.
    """
    fade_len = int(crossfade_duration * sr)
    if fade_len == 0 or len(audio) < 2 * fade_len:
        return audio
        
    fade_in = np.linspace(0, 1, fade_len)
    fade_out = np.linspace(1, 0, fade_len)
    
    # Handle both mono and stereo
    if len(audio.shape) > 1:
        fade_in = np.expand_dims(fade_in, axis=1)
        fade_out = np.expand_dims(fade_out, axis=1)
        
    result = audio.copy()
    result[:fade_len] *= fade_in
    result[-fade_len:] *= fade_out
    
    return result

def adjust_timing(
    audio_path: Path, 
    target_duration: float, 
    output_path: Path, 
    max_stretch: float = 3.0, 
    crossfade_duration: float = 0.05
) -> TimingResult:
    """
    Adjusts the timing of a TTS-generated audio segment to fit a target duration.
    
    Args:
        audio_path: Path to the generated audio file.
        target_duration: The desired duration in seconds.
        output_path: Where to save the adjusted audio file.
        max_stretch: Maximum allowed speedup factor before returning TOO_LONG.
        crossfade_duration: Duration of the crossfade to apply at edges.
        
    Returns:
        TimingResult containing status and metadata.
    """
    logger.info(f"Adjusting timing for {audio_path.name}. Target duration: {target_duration:.2f}s")
    
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
    audio, sr = sf.read(str(audio_path))
    
    # Calculate durations
    original_len = len(audio)
    original_duration = original_len / sr if sr > 0 else 0.0
    
    # Short segment threshold
    if target_duration < 0.5:
        logger.warning(f"Very short target duration ({target_duration:.2f}s) for {audio_path.name}. Handling carefully.")
    
    # 2. If audio fits within target closely enough, return as-is
    if abs(original_duration - target_duration) < 0.01:
        logger.info("Audio duration matches target closely. Applying crossfade and returning OK.")
        final_audio = apply_crossfade(audio, sr, crossfade_duration)
        sf.write(str(output_path), final_audio, sr)
        return TimingResult(
            output_path=output_path,
            original_duration=original_duration,
            target_duration=target_duration,
            final_duration=original_duration,
            stretch_factor=1.0,
            status=TimingStatus.OK
        )
        
    # If audio is shorter than target, we pad with silence.
    if original_duration < target_duration:
        logger.info(f"Audio shorter than target ({original_duration:.2f}s < {target_duration:.2f}s). Padding.")
        pad_duration = target_duration - original_duration
        pad_len = int(pad_duration * sr)
        
        # Crossfade before padding so the fade applies to the actual speech boundaries
        faded_audio = apply_crossfade(audio, sr, crossfade_duration)
        
        if len(audio.shape) > 1:
            padding = np.zeros((pad_len, audio.shape[1]), dtype=audio.dtype)
        else:
            padding = np.zeros(pad_len, dtype=audio.dtype)
            
        final_audio = np.concatenate([faded_audio, padding])
        
        sf.write(str(output_path), final_audio, sr)
        return TimingResult(
            output_path=output_path,
            original_duration=original_duration,
            target_duration=target_duration,
            final_duration=target_duration,
            stretch_factor=1.0,
            status=TimingStatus.PADDED
        )
        
    # 3. If audio is longer than target, speed it up.
    # speedup_ratio > 1.0 means we need to make audio faster (e.g. 1.25 = 25% faster).
    speedup_ratio = original_duration / target_duration

    # 4. If audio is over max_stretch → return 'too_long' status
    if speedup_ratio > max_stretch:
        # WHY there's a hard ceiling:
        # Past this threshold, phase vocoder artifacts make speech sound highly robotic
        # or metallic, even when using a high-quality stretching library like rubberband.
        # Triggering a re-translation with tighter length constraints yields much better,
        # natural-sounding results than extreme time-stretching.
        logger.warning(
            f"Required speedup ({speedup_ratio:.2f}x) exceeds max_stretch ({max_stretch}x). "
            "Returning TOO_LONG status. Copying original audio as fallback."
        )
        # Still write the original audio so downstream always has a valid file
        import shutil
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(str(audio_path), str(output_path))
        return TimingResult(
            output_path=output_path,
            original_duration=original_duration,
            target_duration=target_duration,
            final_duration=original_duration,
            stretch_factor=speedup_ratio,
            status=TimingStatus.TOO_LONG
        )

    # --- FIX: pyrubberband time_stretch expects a ratio > 1.0 to SPEED UP audio.
    # The previous code passed (target/original) which gives < 1.0 and SLOWS audio DOWN.
    # Correct value: original/target > 1.0 tells rubberband to compress time (speed up). ---
    pyrb_stretch_factor = speedup_ratio  # e.g. 1.25 = play 25% faster

    # Perform time stretch using pyrubberband
    logger.info(f"Applying time stretch with speedup factor {pyrb_stretch_factor:.2f}x")
    if pyrb is None:
        raise ImportError("pyrubberband is required for time-stretching but is not installed.")

    try:
        stretched_audio = pyrb.time_stretch(audio, sr, pyrb_stretch_factor)
    except Exception as e:
        logger.error(f"Error during time stretching: {e}")
        raise
        
    # 5. Add crossfade at segment boundaries
    final_audio = apply_crossfade(stretched_audio, sr, crossfade_duration)
    sf.write(str(output_path), final_audio, sr)
    
    final_duration = len(final_audio) / sr
    
    return TimingResult(
        output_path=output_path,
        original_duration=original_duration,
        target_duration=target_duration,
        final_duration=final_duration,
        stretch_factor=pyrb_stretch_factor,
        status=TimingStatus.STRETCHED
    )


if __name__ == "__main__":
    # Configure basic logging for standalone execution
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    
    # Create dummy audio to test
    dummy_sr = 22050
    dummy_duration = 2.0
    dummy_audio = np.random.randn(int(dummy_sr * dummy_duration)).astype(np.float32)
    
    base_path = Path(__file__).parent.parent
    input_path = base_path / "test_input.wav"
    output_path = base_path / "test_output.wav"
    
    try:
        sf.write(str(input_path), dummy_audio, dummy_sr)
        
        # Test 1: Needs Padding (Target 3.0s)
        logger.info("--- Test 1: Padding ---")
        res1 = adjust_timing(input_path, 3.0, output_path)
        logger.info(f"Result: {res1}")
        
        # Test 2: Needs Stretching (Target 1.8s)
        logger.info("--- Test 2: Stretching ---")
        try:
            res2 = adjust_timing(input_path, 1.8, output_path)
            logger.info(f"Result: {res2}")
        except Exception as e:
            logger.error(f"Stretch test failed (expected if pyrb not installed properly): {e}")
            
        # Test 3: Too Long (Target 1.0s) -> speedup ratio is 2.0 > 1.3
        logger.info("--- Test 3: Too Long ---")
        res3 = adjust_timing(input_path, 1.0, output_path)
        logger.info(f"Result: {res3}")
        
    except Exception as e:
        logger.error(f"Test execution failed: {e}")
    finally:
        # Cleanup
        if input_path.exists():
            input_path.unlink()
        if output_path.exists():
            output_path.unlink()
