import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict

logger = logging.getLogger(__name__)


@dataclass
class RemixResult:
    output_path: Path
    duration: float
    file_size: int
    dialogue_lufs: float
    instrumental_lufs: float


def _parse_loudnorm_json(stderr_output: str) -> Dict[str, str]:
    """
    Parses the JSON output from FFmpeg's loudnorm filter.
    FFmpeg prints the loudnorm stats as JSON at the end of stderr.
    """
    # The JSON block is usually bounded by '{' and '}' at the end of the output.
    # We'll use a regex to extract it.
    match = re.search(r"(\{.*?\})", stderr_output, re.DOTALL)
    if not match:
        raise ValueError("Could not find loudnorm JSON output in FFmpeg stderr.")
    
    try:
        data = json.loads(match.group(1))
        # Ensure we have the required keys
        required_keys = ["input_i", "input_tp", "input_lra", "input_thresh"]
        for key in required_keys:
            if key not in data:
                raise ValueError(f"Missing key '{key}' in loudnorm JSON.")
        return data
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse loudnorm JSON: {e}")


def _two_pass_normalize(input_path: Path, output_path: Path, target_lufs: float, target_tp: float) -> float:
    """
    Applies two-pass loudnorm normalization to an audio file.
    WHY TWO-PASS: Single-pass loudnorm applies dynamic compression which causes audible volume pumping.
    Two-pass measures the audio first, then applies clean linear gain in the second pass, preserving dynamics.
    
    Returns the target LUFS used.
    """
    logger.info(f"Starting pass 1 of loudnorm for {input_path}")
    
    # Pass 1: measure
    pass1_cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-af", f"loudnorm=I={target_lufs}:TP={target_tp}:LRA=11:print_format=json",
        "-f", "null", "-"
    ]
    
    try:
        result = subprocess.run(pass1_cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg pass 1 failed: {e.stderr}")
        raise RuntimeError(f"FFmpeg loudnorm pass 1 failed on {input_path}") from e

    stats = _parse_loudnorm_json(result.stderr)
    
    logger.info(f"Pass 1 measured: I={stats['input_i']}, TP={stats['input_tp']}")
    
    # Handle silent audio: skip normalization if -inf measured
    if stats['input_i'] == '-inf' or stats['input_tp'] == '-inf':
        logger.warning(f"Silent audio detected in {input_path}, copying without normalization")
        import shutil
        shutil.copy(str(input_path), str(output_path))
        return 0.0
    
    logger.info(f"Starting pass 2 of loudnorm for {input_path}")
    
    # Pass 2: apply with linear=true
    pass2_cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-af", f"loudnorm=I={target_lufs}:TP={target_tp}:LRA=11:"
               f"measured_I={stats['input_i']}:"
               f"measured_TP={stats['input_tp']}:"
               f"measured_LRA={stats['input_lra']}:"
               f"measured_thresh={stats['input_thresh']}:linear=true",
        str(output_path)
    ]
    
    try:
        subprocess.run(pass2_cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg pass 2 failed: {e.stderr}")
        # Fall back to copying the file rather than crashing
        import shutil
        shutil.copy(str(input_path), str(output_path))
        return 0.0
        
    logger.info(f"Finished two-pass normalization for {input_path} -> {output_path}")
    return target_lufs


def _get_audio_duration(audio_path: Path) -> float:
    """Helper to get duration of audio file using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        val = result.stdout.strip()
        if val == 'N/A' or not val:
            return 0.0
        return float(val)
    except (subprocess.CalledProcessError, ValueError) as e:
        logger.warning(f"Could not get duration for {audio_path}: {e}")
        return 0.0


def remix_audio(dialogue_path: Path, instrumental_path: Path, output_path: Path, video_path: Optional[Path] = None) -> RemixResult:
    """
    Remixes dialogue and instrumental tracks, optionally muxing with original video.
    """
    temp_dir = output_path.parent / "temp_remix"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    norm_dialogue = temp_dir / "norm_dialogue.wav"
    norm_instrumental = temp_dir / "norm_instrumental.wav"
    mixed_audio = temp_dir / "mixed_audio.wav"
    
    try:
        # 1. Normalize Dialogue to -16 LUFS (TP -1.5 dBTP)
        dialogue_lufs = _two_pass_normalize(dialogue_path, norm_dialogue, target_lufs=-16.0, target_tp=-1.5)
        
        # 2. Normalize Instrumental to -22 LUFS (TP -1.0 dBTP)
        instrumental_lufs = _two_pass_normalize(instrumental_path, norm_instrumental, target_lufs=-22.0, target_tp=-1.0)
        
        # 3. Ducking via Sidechain Compress
        # WHY SIDECHAINCOMPRESS: Professional dubbing studios use ducking (M&E ducks -2 to -4 dB when dialogue is active) 
        # so voices cut through clearly without overpowering the music permanently.
        logger.info("Applying sidechain compression for dynamic ducking and mixing...")
        mix_cmd = [
            "ffmpeg", "-y",
            "-i", str(norm_instrumental),
            "-i", str(norm_dialogue),
            "-filter_complex",
            "[1:a]asplit=2[sc][voice];[0:a][sc]sidechaincompress=threshold=0.08:ratio=4:attack=15:release=200[bg];[bg][voice]amix=inputs=2:duration=first",
            str(mixed_audio)
        ]
        
        try:
            subprocess.run(mix_cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg mixing failed: {e.stderr}")
            raise RuntimeError("FFmpeg mixing (sidechain compression) failed.") from e

        # 4 & 5. Final Output Generation (Muxing / Fading / AAC)
        logger.info(f"Generating final output to {output_path}")
        
        # Determine fade out duration based on file length
        duration = _get_audio_duration(mixed_audio)
        fade_out_start = max(0, duration - 1.0) # 1 second fade out
        
        final_cmd = ["ffmpeg", "-y"]
        if video_path:
            final_cmd.extend(["-i", str(video_path)])
            
        final_cmd.extend(["-i", str(mixed_audio)])
        
        if video_path:
            # Map video from input 0, audio from input 1
            final_cmd.extend([
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy"
            ])
            
        # Audio settings: AAC 192k, Fade in (0.5s), Fade out (1.0s at end)
        final_cmd.extend([
            "-c:a", "aac",
            "-b:a", "192k",
            "-af", f"afade=t=in:ss=0:d=0.5,afade=t=out:st={fade_out_start}:d=1.0",
            str(output_path)
        ])
        
        try:
            subprocess.run(final_cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg final export failed: {e.stderr}")
            raise RuntimeError("FFmpeg final output generation failed.") from e
            
        # Gather result metrics
        file_size = output_path.stat().st_size
        final_duration = _get_audio_duration(output_path) if video_path else duration
        
        logger.info("Remix completed successfully.")
        return RemixResult(
            output_path=output_path,
            duration=final_duration,
            file_size=file_size,
            dialogue_lufs=dialogue_lufs,
            instrumental_lufs=instrumental_lufs
        )
        
    finally:
        # Cleanup temp files
        for f in [norm_dialogue, norm_instrumental, mixed_audio]:
            if f.exists():
                try:
                    f.unlink()
                except Exception as e:
                    logger.warning(f"Failed to delete temp file {f}: {e}")
        try:
            if temp_dir.exists() and not any(temp_dir.iterdir()):
                temp_dir.rmdir()
        except Exception as e:
            logger.warning(f"Failed to remove temp directory {temp_dir}: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    # Dummy paths for testing (requires actual files to run)
    base_dir = Path(r"c:\Users\prajw\Documents\Movie Dubbing Tool")
    dialogue = base_dir / "sample_dialogue.wav"
    instrumental = base_dir / "sample_instrumental.wav"
    video = base_dir / "sample_video.mp4"
    output = base_dir / "output_remixed.mp4"
    
    print("Run this script with real files to test the remixer pipeline.")
    # result = remix_audio(dialogue, instrumental, output, video)
    # print(result)
