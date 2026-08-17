"""
TTS Engine Module for the AI Movie Dubbing Tool.

WHY Chatterbox is primary vs Kokoro:
- Chatterbox TTS is the primary backend because it provides true zero-shot voice cloning 
  (using a 5-10s reference audio) and granular emotion control via the 'exaggeration' parameter. 
  It is also MIT licensed, making it highly flexible.
- Kokoro TTS is used as a fallback because it is incredibly fast (82M params, RTF ~0.03) and 
  Apache 2.0 licensed, but it lacks voice cloning and emotion control (it uses preset voices).
"""

import gc
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torchaudio
import soundfile as sf

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class TTSResult:
    """Data class to store the results of TTS generation."""
    output_path: Path
    duration: float
    sample_rate: int
    generation_time: float


class TTSEngine(ABC):
    """Abstract base class for all TTS engines."""
    
    @abstractmethod
    def generate(self, text: str, emotion: str, reference_audio: Optional[Path], output_path: Path) -> TTSResult:
        """
        Generate speech from text.
        
        Args:
            text: Text to synthesize.
            emotion: Emotion tag.
            reference_audio: Path to the reference audio for voice cloning (if supported).
            output_path: Path where the output wav file should be saved.
            
        Returns:
            TTSResult containing metadata about the generated audio.
        """
        pass


class ChatterboxEngine(TTSEngine):
    """Chatterbox TTS backend implementation (Primary).
    
    Caches the model across calls to avoid reloading 3GB of weights per segment.
    Call cleanup() when done processing all segments to free GPU memory.
    """
    
    # Emotion to exaggeration intensity mapping
    EMOTION_MAP: Dict[str, float] = {
        'neutral': 0.15,
        'happy': 0.65,
        'sad': 0.55,
        'angry': 0.85,
        'fearful': 0.7,
        'surprised': 0.75,
        'whispering': 0.3,
        'disgusted': 0.6,
        'shouting': 0.9,
        'teasing': 0.5,
        'reflective': 0.25,
        'urgent': 0.7,
    }

    def __init__(self):
        self._model = None
        self._sample_rate = None

    def _get_model(self):
        """Lazily load and cache the Chatterbox model."""
        if self._model is None:
            try:
                from chatterbox.tts import ChatterboxTTS
            except ImportError:
                logger.error("Chatterbox package is not installed. Install with: pip install chatterbox")
                raise
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            logger.info(f"Loading Chatterbox model on {device} (first call, will be cached)...")
            self._model = ChatterboxTTS.from_pretrained(device=device)
            self._sample_rate = self._model.sr
        return self._model

    def cleanup(self):
        """Release the cached model and free GPU memory."""
        if self._model is not None:
            logger.info("Releasing cached Chatterbox model...")
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    # Maximum characters per chunk sent to Chatterbox.
    # Chatterbox has a ~10-15 second generation limit before it silently truncates.
    # Keeping chunks under ~180 chars (≈8-10s of speech) prevents mid-sentence cut-offs.
    MAX_CHUNK_CHARS: int = 180

    def _split_into_chunks(self, text: str) -> List[str]:
        """Split long text at sentence boundaries to stay under Chatterbox's token limit.
        
        Splits on: period, exclamation, question mark, semicolon, or comma — 
        preferring the latest possible split point before MAX_CHUNK_CHARS.
        If a single word exceeds the limit (extremely rare), it is left as-is.
        """
        if len(text) <= self.MAX_CHUNK_CHARS:
            return [text]

        # Split on sentence-boundary punctuation, keeping the delimiter with the chunk.
        sentences = re.split(r'(?<=[.!?;,])\s+', text)
        chunks: List[str] = []
        current = ""

        for sentence in sentences:
            if not current:
                current = sentence
            elif len(current) + 1 + len(sentence) <= self.MAX_CHUNK_CHARS:
                current += " " + sentence
            else:
                chunks.append(current.strip())
                current = sentence

        if current.strip():
            chunks.append(current.strip())

        logger.info(f"Text split into {len(chunks)} chunk(s) for Chatterbox generation.")
        return chunks

    def generate(self, text: str, emotion: str, reference_audio: Optional[Path], output_path: Path) -> TTSResult:
        start_time = time.time()
        logger.info(f"Generating speech with Chatterbox for text: '{text[:50]}...'")
        
        model = self._get_model()
        exaggeration = self.EMOTION_MAP.get(emotion.lower(), 0.0)
        sample_rate = self._sample_rate

        # --- FIX: Split long text into chunks to avoid Chatterbox token-limit truncation ---
        # Chatterbox silently stops generating mid-sentence when input exceeds ~10-15s of speech.
        # We split at sentence boundaries, generate each chunk, then concatenate the waveforms.
        chunks = self._split_into_chunks(text)
        wav_parts: List[np.ndarray] = []

        logger.info(f"Synthesizing {len(chunks)} chunk(s)...")
        for i, chunk in enumerate(chunks):
            logger.info(f"  Chunk {i+1}/{len(chunks)}: '{chunk[:40]}...'")
            with torch.no_grad():
                wav_tensor = model.generate(
                    chunk,
                    audio_prompt_path=str(reference_audio) if reference_audio else None,
                    exaggeration=exaggeration,
                    cfg_weight=0.7
                )
            wav_np = wav_tensor.cpu().numpy()
            if wav_np.ndim == 2:
                wav_np = wav_np.squeeze(0)  # (1, N) -> (N,)
            wav_parts.append(wav_np)

        # Concatenate all chunks into a single continuous waveform
        wav_np = np.concatenate(wav_parts) if len(wav_parts) > 1 else wav_parts[0]
        # --- END FIX ---

        # Ensure the directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save using soundfile (torchaudio.save is broken on some Kaggle environments)
        logger.info(f"Saving generated audio to {output_path}")
        sf.write(str(output_path), wav_np, sample_rate)

        duration = len(wav_np) / sample_rate
        generation_time = time.time() - start_time

        return TTSResult(
            output_path=output_path,
            duration=duration,
            sample_rate=sample_rate,
            generation_time=generation_time
        )


class KokoroEngine(TTSEngine):
    """Kokoro TTS backend implementation (Fallback)."""
    
    def generate(self, text: str, emotion: str, reference_audio: Optional[Path], output_path: Path) -> TTSResult:
        start_time = time.time()
        logger.info(f"Generating speech with Kokoro for text: '{text[:30]}...'")
        
        try:
            from kokoro import KPipeline
        except ImportError:
            logger.error("Kokoro package is not installed. Install with: pip install kokoro")
            raise

        logger.info("Initializing Kokoro pipeline...")
        # 'a' for American English
        pipeline = KPipeline(lang_code='a')
        
        # Kokoro doesn't natively support voice cloning or granular emotion via exaggeration
        # so we ignore the emotion and reference_audio arguments and use a preset voice.
        logger.info("Synthesizing audio... (Note: Kokoro ignores emotion and reference audio)")
        
        audio_chunks = []
        # Generate using the 'hf_alpha' voice
        for gs, ps, audio in pipeline(text, voice='hf_alpha'):
            if audio is not None:
                audio_chunks.append(audio)
        
        if not audio_chunks:
            raise RuntimeError("Kokoro pipeline did not generate any audio.")
            
        final_audio = np.concatenate(audio_chunks)
        sample_rate = 24000
        
        # Ensure the directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving generated audio to {output_path}")
        sf.write(str(output_path), final_audio, sample_rate)
        
        duration = len(final_audio) / sample_rate
        generation_time = time.time() - start_time
        
        # Explicit GPU memory cleanup
        logger.info("Cleaning up GPU memory...")
        del pipeline
        del final_audio
        del audio_chunks
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
            
        return TTSResult(
            output_path=output_path,
            duration=duration,
            sample_rate=sample_rate,
            generation_time=generation_time
        )


def create_tts_engine(backend: str = 'chatterbox') -> TTSEngine:
    """
    Factory function to create the appropriate TTS engine.
    
    Args:
        backend: String name of the backend to use ('chatterbox' or 'kokoro').
        
    Returns:
        An instantiated TTSEngine object.
    """
    backend = backend.lower()
    if backend == 'chatterbox':
        return ChatterboxEngine()
    elif backend == 'kokoro':
        return KokoroEngine()
    else:
        raise ValueError(f"Unknown TTS backend: {backend}. Choose 'chatterbox' or 'kokoro'.")


def generate_speech(text: str, emotion: str, reference_audio: Union[Path, None], output_path: Path, backend: str = 'chatterbox') -> TTSResult:
    """
    Main entry point for generating speech.
    
    Args:
        text: Text to synthesize.
        emotion: Emotion tag.
        reference_audio: Path to reference audio for cloning (optional).
        output_path: Path to save the resulting audio.
        backend: The TTS backend to use.
        
    Returns:
        TTSResult containing details of the generation.
    """
    engine = create_tts_engine(backend)
    return engine.generate(text, emotion, reference_audio, output_path)


if __name__ == '__main__':
    # Standalone testing block
    import tempfile
    
    test_text = "This is a test of the text to speech engine. Hello world!"
    test_emotion = "happy"
    
    logging.info("Starting TTS standalone test.")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / "test_output.wav"
        
        # Testing Kokoro since Chatterbox may require heavy downloads and setup that isn't ideal for a quick test
        logger.info("Testing Kokoro fallback engine...")
        try:
            result = generate_speech(
                text=test_text,
                emotion=test_emotion,
                reference_audio=None,
                output_path=out_file,
                backend='kokoro'
            )
            logger.info(f"Success! Generated audio at {result.output_path}")
            logger.info(f"Duration: {result.duration:.2f}s, Time taken: {result.generation_time:.2f}s")
        except Exception as e:
            logger.error(f"Kokoro testing failed: {e}")
