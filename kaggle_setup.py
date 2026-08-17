# =============================================================================
# 🎬 Movie Dubbing Tool — Kaggle Notebook Setup
# =============================================================================
# Run this entire cell first to set up the environment.
# Then run the pipeline or launch the Gradio UI.
#
# Estimated setup time: ~3-5 minutes (downloading models)
# GPU required: Yes (T4 16GB)
# =============================================================================

# ─── 1. Environment Variables ────────────────────────────────────────────────
# Set these BEFORE running anything else
import os

# REQUIRED: HuggingFace token for pyannote speaker diarization
# Get yours at: https://huggingface.co/settings/tokens
# Then accept model terms at: https://huggingface.co/pyannote/speaker-diarization-3.1
os.environ['HF_TOKEN'] = 'HFAKvuFzBbSNUu8zJUgj5mZjrR6XPAb'  # <-- REPLACE THIS

# REQUIRED: Google Gemini API key for translation (free tier)
# Get yours at: https://aistudio.google.com/apikey
os.environ['GEMINI_API_KEY'] = 'AIzaSyCk2fkIDpbA0MCnqvohmq8bZZxIBeoosMs'  # <-- REPLACE THIS

# OPTIONAL: Groq API key (fallback translation if Gemini quota exhausted)
# Get yours at: https://console.groq.com
os.environ['GROQ_API_KEY'] = ''  # <-- Optional

# ─── 2. Install System Dependencies ─────────────────────────────────────────
# rubberband-cli: required by pyrubberband for high-quality time-stretching
# ffmpeg: audio/video processing (usually pre-installed on Kaggle)
import subprocess
subprocess.run(['apt-get', 'install', '-y', 'rubberband-cli', 'ffmpeg'], 
               capture_output=True)

# ─── 3. Install Python Dependencies ─────────────────────────────────────────
subprocess.run(['pip', 'install', '-q', 
                'demucs', 'whisperx', 'faster-whisper',
                'pyannote.audio', 'google-generativeai', 'groq',
                'chatterbox-tts', 'kokoro',
                'pyrubberband', 'librosa', 'soundfile',
                'gradio', 'tqdm', 'gdown'],
               capture_output=True)

print("✅ Dependencies installed!")

# ─── 4. Verify GPU ──────────────────────────────────────────────────────────
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
    print(f"✅ GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
else:
    print("⚠️ No GPU detected! Enable GPU in Kaggle: Settings → Accelerator → GPU T4 x2")

# ─── 5. Verify API Keys ─────────────────────────────────────────────────────
if os.environ.get('HF_TOKEN', '').startswith('hf_YOUR'):
    print("⚠️ HF_TOKEN not set! Replace 'hf_YOUR_TOKEN_HERE' with your actual token")
elif os.environ.get('HF_TOKEN'):
    print("✅ HF_TOKEN set")

if os.environ.get('GEMINI_API_KEY', '').startswith('YOUR'):
    print("⚠️ GEMINI_API_KEY not set! Replace 'YOUR_GEMINI_KEY_HERE' with your actual key")
elif os.environ.get('GEMINI_API_KEY'):
    print("✅ GEMINI_API_KEY set")

print("\n🎬 Setup complete! Ready to dub movies.")
print("─" * 50)
print("Next steps:")
print("  Option A: Launch Gradio UI → run the next cell")
print("  Option B: Run pipeline directly → see the cell after that")
