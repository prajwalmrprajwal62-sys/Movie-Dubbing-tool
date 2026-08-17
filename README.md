# 🎬 AI Movie Dubbing Tool

**Translate movie dialogue to Hindi/English while preserving emotions, background music, and the original movie feel — all for free using open-source models.**

> ⚠️ **Personal use only.** This tool is designed for processing movies you own for your own viewing. Do not redistribute dubbed content. Use public-domain films for testing and demos.

---

## 🎯 What This Does

Takes any movie (up to 180–200 minutes), separates dialogue from background music/SFX, translates dialogue to Hindi (or English), generates emotion-matched dubbed speech with voice cloning, and remixes everything back into a watchable video — preserving the original movie's feel.

**What gets translated:** All spoken dialogue  
**What stays untouched:** Background music, sound effects, songs  
**Processing time:** ~50–60 minutes for a full 3-hour movie on a T4 GPU

## 🏗️ Architecture

```
Input video
  → FFmpeg: extract audio
  → Demucs v4: separate Dialogue + Instrumental stems
  → WhisperX: transcribe with millisecond-accurate timestamps
  → pyannote: identify who's speaking (speaker diarization)
  → Gemini API: translate + detect emotion (batched, free tier)
  → Chatterbox TTS: generate dubbed speech with emotion + voice cloning
  → pyrubberband: adjust timing to match original pacing
  → FFmpeg: normalize, mix, and mux onto original video
  → Output: dubbed video (personal use)
```

## 🛠️ Tech Stack

| Component | Tool | License |
|---|---|---|
| Stem Separation | Demucs v4 | MIT |
| Transcription | WhisperX (large-v3-turbo) | MIT |
| Speaker Diarization | pyannote.audio 3.1 | MIT |
| Translation + Emotion | Gemini 2.5 Flash (free tier) | Free API |
| Text-to-Speech | Chatterbox TTS / Kokoro | MIT / Apache 2.0 |
| Time-Stretching | pyrubberband | MIT |
| Audio Mixing | FFmpeg | LGPL |
| Web UI | Gradio | Apache 2.0 |

## 📋 Prerequisites

1. **Kaggle account** (or Google Colab) — for free T4 GPU access
2. **HuggingFace account** — for pyannote.audio models
   - Create account at [huggingface.co](https://huggingface.co)
   - Accept model terms at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - Generate API token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. **Google AI Studio API key** — for Gemini translation (free tier)
   - Get key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
4. **(Optional) Groq API key** — fallback translation
   - Get key at [console.groq.com](https://console.groq.com)

## 🚀 Quick Start (Kaggle Notebook)

### 1. Set up environment variables
```python
import os
os.environ['HF_TOKEN'] = 'hf_your_token_here'
os.environ['GEMINI_API_KEY'] = 'your_gemini_key_here'
os.environ['GROQ_API_KEY'] = 'your_groq_key_here'  # optional
```

### 2. Install dependencies
```bash
!pip install -r requirements.txt
!apt-get install -y rubberband-cli ffmpeg
```

### 3. Run the pipeline

**Option A: Gradio UI**
```python
from app import launch_app
launch_app(share=True)
# Opens a public URL you can access from any browser
```

**Option B: Python script**
```python
from pathlib import Path
from pipeline.orchestrator import MovieDubber

dubber = MovieDubber(target_language='hi', tts_backend='chatterbox')
result = dubber.dub(
    video_path=Path('/path/to/your/movie.mp4'),
    output_dir=Path('/path/to/output/'),
)
print(f"Dubbed video: {result.output_video_path}")
```

## 📁 Project Structure

```
Movie Dubbing Tool/
├── pipeline/
│   ├── __init__.py
│   ├── audio_separator.py    # Demucs v4 stem separation
│   ├── transcriber.py        # WhisperX transcription + alignment
│   ├── diarizer.py           # pyannote speaker diarization
│   ├── translator.py         # Gemini API translation + emotion
│   ├── tts_engine.py         # Chatterbox / Kokoro TTS
│   ├── timing_adjuster.py    # pyrubberband time-stretching
│   ├── remixer.py            # FFmpeg mixing + normalization
│   └── orchestrator.py       # MovieDubber pipeline controller
├── app.py                    # Gradio web UI
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🎬 Test Content (Public Domain)

For testing, use these Creative Commons licensed films:
- [**Sintel**](https://durian.blender.org/download/) — 14 min animated film (CC-BY 3.0)
- [**Tears of Steel**](https://mango.blender.org/) — 12 min sci-fi (CC-BY 3.0)
- [**Big Buck Bunny**](https://peach.blender.org/) — 10 min animated comedy (CC-BY 3.0)

## 💰 Cost

| Resource | Cost |
|---|---|
| GPU (Kaggle) | **$0** (30 hrs/week free) |
| Gemini API | **$0** (1,500 calls/day free) |
| TTS models | **$0** (self-hosted on GPU) |
| Storage | **$0** (Cloudflare R2, 10GB free) |
| **Total per movie** | **$0** |

## ⚖️ Legal Disclaimer

This tool is designed for **personal, non-commercial use only**:
- Process movies you legally own for your own private viewing
- Use public-domain or Creative Commons content for testing and demos
- **Do NOT** redistribute, upload, or share dubbed versions of copyrighted movies
- A dub is a derivative work — unauthorized distribution is copyright infringement

## 🙏 Credits

Built with: [Demucs](https://github.com/facebookresearch/demucs) (Meta), [WhisperX](https://github.com/m-bain/whisperX), [pyannote.audio](https://github.com/pyannote/pyannote-audio), [Chatterbox TTS](https://github.com/resemble-ai/chatterbox) (Resemble AI), [Kokoro TTS](https://github.com/hexgrad/kokoro), [Gradio](https://gradio.app/), [FFmpeg](https://ffmpeg.org/)
