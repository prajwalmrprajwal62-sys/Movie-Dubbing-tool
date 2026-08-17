import logging
import subprocess
import shutil
from dataclasses import dataclass
from pathlib import Path
import torch
import torchaudio

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class SeparationResult:
    """Dataclass to hold the results of the audio separation process."""
    vocals_path: Path
    no_vocals_path: Path
    vocals_duration_sec: float
    no_vocals_duration_sec: float
    vocals_size_mb: float
    no_vocals_size_mb: float


def check_disk_space(directory: Path, required_bytes: int) -> bool:
    """Check if there is enough disk space in the given directory."""
    try:
        # Fallback to the parent directory if the target doesn't exist yet
        check_dir = directory if directory.exists() else directory.parent
        total, used, free = shutil.disk_usage(check_dir)
        return free >= required_bytes
    except Exception as e:
        logger.warning(f"Failed to check disk space: {e}")
        # Optimistically proceed if the check fails rather than crashing
        return True


def extract_audio_from_video(video_path: Path, output_audio_path: Path) -> None:
    """
    Extract audio from video file using FFmpeg.
    We convert to 44.1kHz 16-bit PCM WAV to maximize compatibility with Demucs 
    and avoid potential sampling rate issues during inference.
    """
    logger.info(f"Extracting audio from {video_path} to {output_audio_path}")
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
        
    cmd = [
        "ffmpeg",
        "-y",                   # Overwrite output files without asking
        "-i", str(video_path),  # Input file
        "-vn",                  # Disable video stream
        "-acodec", "pcm_s16le", # PCM 16-bit little-endian
        "-ar", "44100",         # 44.1 kHz sampling rate
        "-ac", "2",             # Stereo
        str(output_audio_path)
    ]
    
    try:
        # Ensure ffmpeg is available before running
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found in system PATH. Please install it.")
            
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.debug(f"FFmpeg stdout: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg failed with stderr: {e.stderr}")
        raise RuntimeError(f"Failed to extract audio using FFmpeg: {e.stderr}") from e


def separate_audio(video_path: Path, output_dir: Path) -> SeparationResult:
    """
    Extracts audio from a video and separates it into vocals (dialogue) and background (no_vocals).
    This function handles the end-to-end extraction and separation pipeline.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Input video file does not exist: {video_path}")
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # We require roughly 1GB free space as a baseline for temporary WAVs and output stems.
    # This prevents incomplete file writes midway through processing.
    if not check_disk_space(output_dir, 1024 * 1024 * 1024):
        raise OSError(f"Insufficient disk space in {output_dir}. At least 1GB recommended.")
        
    extracted_audio_path = output_dir / f"{video_path.stem}_extracted.wav"
    vocals_path = output_dir / f"{video_path.stem}_vocals.wav"
    no_vocals_path = output_dir / f"{video_path.stem}_no_vocals.wav"
    
    # Extract audio using FFmpeg as a subprocess
    extract_audio_from_video(video_path, extracted_audio_path)
    
    logger.info("Initializing Demucs model")
    
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        from demucs.audio import convert_audio
    except ImportError as e:
        raise ImportError("Demucs is not installed. Please install it using 'pip install demucs'.") from e

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device for separation: {device}")
    
    model = None
    try:
        logger.info(f"Loading audio file: {extracted_audio_path}")
        try:
            wav, sr = torchaudio.load(extracted_audio_path, backend="soundfile")
        except Exception as e:
            raise ValueError(f"Corrupt or unsupported audio file extracted: {e}") from e
            
        # Load the default htdemucs model.
        # This is the V4 hybrid transformer model, which provides high-quality separation.
        model = get_model("htdemucs")
        model.to(device)
        model.eval()
        
        # Audio must match the sample rate and channels the model expects.
        wav = convert_audio(wav, sr, model.samplerate, model.audio_channels)
        
        # Add a batch dimension since apply_model expects [batch, channels, time]
        wav = wav.unsqueeze(0).to(device)
        
        logger.info("Starting audio separation. This may take a while depending on hardware.")
        
        with torch.no_grad():
            # Apply the model. Shifts=1 is a good balance between speed and quality.
            # We take index [0] to remove the batch dimension from the output.
            sources = apply_model(model, wav, shifts=1, split=True, overlap=0.25)[0]
            
        # Find the 'vocals' source in the model's outputs
        source_names = model.sources
        if "vocals" not in source_names:
            raise RuntimeError(f"Model does not output 'vocals' stem. Available sources: {source_names}")
            
        vocals_idx = source_names.index("vocals")
        vocals_tensor = sources[vocals_idx]
        
        # Emulate --two-stems=vocals by summing all non-vocal tracks to create the background track.
        # This aggregates drums, bass, and other into a single "no_vocals" instrumental track.
        non_vocal_indices = [i for i, name in enumerate(source_names) if name != "vocals"]
        no_vocals_tensor = torch.stack([sources[i] for i in non_vocal_indices]).sum(dim=0)
        
        target_sr = 44100
        vocals_tensor_cpu = vocals_tensor.cpu()
        no_vocals_tensor_cpu = no_vocals_tensor.cpu()
        
        # Demucs might output at a different sample rate (e.g., 44.1kHz), but we ensure it matches the target.
        if model.samplerate != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=model.samplerate, new_freq=target_sr)
            vocals_tensor_cpu = resampler(vocals_tensor_cpu)
            no_vocals_tensor_cpu = resampler(no_vocals_tensor_cpu)
            
        logger.info(f"Saving stems to {output_dir}")
        torchaudio.save(str(vocals_path), vocals_tensor_cpu, target_sr, bits_per_sample=16, backend="soundfile")
        torchaudio.save(str(no_vocals_path), no_vocals_tensor_cpu, target_sr, bits_per_sample=16, backend="soundfile")
        
    finally:
        # Explicit GPU memory cleanup is necessary because models like Demucs use a lot of VRAM.
        # This allows subsequent heavy models (e.g., Whisper, TTS) to run without OOM errors.
        logger.info("Cleaning up model and freeing GPU memory")
        if model is not None:
            del model
            
        # Also clean up large tensors if they were created and remain in local scope
        if 'wav' in locals():
            del wav
        if 'sources' in locals():
            del sources
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        # Clean up the intermediate extracted audio file to save disk space
        if extracted_audio_path.exists():
            extracted_audio_path.unlink()
            
    # Calculate file sizes in MB for logging and returning
    vocals_size = vocals_path.stat().st_size / (1024 * 1024)
    no_vocals_size = no_vocals_path.stat().st_size / (1024 * 1024)
    
    # Calculate duration of the stems using torchaudio.info
    try:
        vocals_info = torchaudio.info(vocals_path)
        no_vocals_info = torchaudio.info(no_vocals_path)
        vocals_duration = vocals_info.num_frames / vocals_info.sample_rate
        no_vocals_duration = no_vocals_info.num_frames / no_vocals_info.sample_rate
    except Exception as e:
        logger.warning(f"Could not retrieve audio info for duration calculation: {e}")
        vocals_duration = 0.0
        no_vocals_duration = 0.0
        
    result = SeparationResult(
        vocals_path=vocals_path,
        no_vocals_path=no_vocals_path,
        vocals_duration_sec=vocals_duration,
        no_vocals_duration_sec=no_vocals_duration,
        vocals_size_mb=vocals_size,
        no_vocals_size_mb=no_vocals_size
    )
    
    logger.info("Separation complete:")
    logger.info(f"Vocals: {result.vocals_duration_sec:.2f}s, {result.vocals_size_mb:.2f}MB")
    logger.info(f"No Vocals: {result.no_vocals_duration_sec:.2f}s, {result.no_vocals_size_mb:.2f}MB")
    
    return result


if __name__ == "__main__":
    # Provides a standalone CLI interface for testing the module independently.
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract audio from a video and separate dialogue from background.")
    parser.add_argument("video_path", type=str, help="Path to the input video file")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save separated audio stems")
    
    args = parser.parse_args()
    
    try:
        res = separate_audio(Path(args.video_path), Path(args.output_dir))
        print("\n--- Separation Results ---")
        print(f"Vocals path:       {res.vocals_path}")
        print(f"Vocals size:       {res.vocals_size_mb:.2f} MB")
        print(f"Vocals duration:   {res.vocals_duration_sec:.2f} sec")
        print(f"No vocals path:    {res.no_vocals_path}")
        print(f"No vocals size:    {res.no_vocals_size_mb:.2f} MB")
        print(f"No vocals duration:{res.no_vocals_duration_sec:.2f} sec")
    except Exception as e:
        logger.error(f"Error during audio separation: {e}")
        sys.exit(1)
