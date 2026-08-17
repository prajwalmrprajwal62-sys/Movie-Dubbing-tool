"""
Movie Dubbing Tool — Gradio Web Interface

A Gradio-based UI for the AI movie dubbing pipeline.
Designed to run inside a Kaggle/Colab notebook with `share=True`
for temporary public access. Pure Python — no JavaScript.

Usage (in notebook):
    !python app.py
    # Or import and call launch_app() directly

Usage (standalone):
    python app.py --share
"""

import os
import time
import logging
import tempfile
from pathlib import Path
from typing import Optional

import gradio as gr

from pipeline.orchestrator import MovieDubber, DubResult

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state for progress tracking
# ---------------------------------------------------------------------------
_progress_log: list[str] = []
_current_stage: str = ""
_current_progress: float = 0.0


def _progress_callback(stage: str, progress: float, message: str) -> None:
    """Called by the orchestrator to report pipeline progress."""
    global _current_stage, _current_progress
    _current_stage = stage
    _current_progress = progress
    log_entry = f"[{stage}] {progress:.0%} — {message}"
    _progress_log.append(log_entry)
    logger.info(log_entry)


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------
def run_dubbing(
    video_file: Optional[str],
    drive_url: str,
    target_language: str,
    tts_backend: str,
) -> tuple[str, str, str]:
    """
    Main pipeline entry point called by the Gradio UI.

    Args:
        video_file: Path to uploaded video file (small clips only).
        drive_url: Google Drive URL for large files (bypasses upload limit).
        target_language: Target language code ('hi' for Hindi, 'en' for English).
        tts_backend: TTS backend to use ('chatterbox' or 'kokoro').

    Returns:
        Tuple of (output_video_path, progress_log_text, status_message).
    """
    global _progress_log
    _progress_log = []

    # ── Validate input ──────────────────────────────────────────────────
    if not video_file and not drive_url.strip():
        return None, "", "❌ Please upload a video file or provide a Google Drive URL."

    # Determine input video path
    if video_file:
        video_path = Path(video_file)
    elif drive_url.strip():
        # Download from Google Drive
        video_path = _download_from_drive(drive_url.strip())
        if video_path is None:
            return None, "", "❌ Failed to download from Google Drive URL."
    else:
        return None, "", "❌ No input provided."

    if not video_path.exists():
        return None, "", f"❌ Video file not found: {video_path}"

    # ── Set up output directory ─────────────────────────────────────────
    output_dir = Path(tempfile.mkdtemp(prefix="movie_dub_"))
    logger.info(f"Output directory: {output_dir}")

    # ── Map language selection ──────────────────────────────────────────
    lang_map = {"Hindi (हिंदी)": "hi", "English": "en"}
    lang_code = lang_map.get(target_language, "hi")

    # ── Map TTS backend selection ───────────────────────────────────────
    backend_map = {
        "Chatterbox (emotion + voice cloning)": "chatterbox",
        "Kokoro (fast, lightweight)": "kokoro",
    }
    backend = backend_map.get(tts_backend, "chatterbox")

    # ── Run the pipeline ────────────────────────────────────────────────
    try:
        dubber = MovieDubber(
            target_language=lang_code,
            tts_backend=backend,
            max_retries=2,
        )

        start_time = time.time()
        result: DubResult = dubber.dub(
            video_path=video_path,
            output_dir=output_dir,
            progress_callback=_progress_callback,
        )
        elapsed = time.time() - start_time

        # Format progress log
        log_text = "\n".join(_progress_log)

        # Format status
        status = (
            f"✅ Dubbing complete!\n"
            f"📁 Output: {result.output_video_path}\n"
            f"⏱️ Total time: {elapsed / 60:.1f} minutes\n"
            f"🎬 Segments processed: {result.num_segments}\n"
            f"🔄 Retries needed: {result.num_retries}\n"
            f"\nStage breakdown:\n"
        )
        for stage_name, stage_time in result.stage_times.items():
            status += f"  • {stage_name}: {stage_time:.1f}s\n"

        output_path = str(result.output_video_path)
        return output_path, log_text, status

    except Exception as e:
        logger.exception("Pipeline failed")
        log_text = "\n".join(_progress_log)
        return None, log_text, f"❌ Pipeline failed: {str(e)}"


def _download_from_drive(url: str) -> Optional[Path]:
    """
    Download a file from a Google Drive sharing URL.

    Supports URLs in these formats:
    - https://drive.google.com/file/d/FILE_ID/view
    - https://drive.google.com/open?id=FILE_ID
    """
    import re
    import subprocess

    # Extract file ID from various Google Drive URL formats
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
    ]

    file_id = None
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            file_id = match.group(1)
            break

    if not file_id:
        logger.error(f"Could not extract file ID from URL: {url}")
        return None

    # Use gdown to download (commonly available in Colab/Kaggle)
    output_dir = Path(tempfile.mkdtemp(prefix="drive_dl_"))
    output_path = output_dir / "input_video.mp4"

    try:
        # gdown is pre-installed in Colab and Kaggle
        import gdown

        gdown.download(
            f"https://drive.google.com/uc?id={file_id}",
            str(output_path),
            quiet=False,
        )

        if output_path.exists() and output_path.stat().st_size > 0:
            logger.info(f"Downloaded video to: {output_path}")
            return output_path
        else:
            logger.error("Download produced empty file")
            return None

    except ImportError:
        # Fallback: try wget
        logger.warning("gdown not available, trying wget...")
        try:
            subprocess.run(
                [
                    "wget",
                    "--no-check-certificate",
                    f"https://drive.google.com/uc?export=download&id={file_id}",
                    "-O",
                    str(output_path),
                ],
                check=True,
                capture_output=True,
            )
            if output_path.exists():
                return output_path
        except Exception as e:
            logger.error(f"wget download failed: {e}")

    return None


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def create_app() -> gr.Blocks:
    """Build the Gradio interface."""

    with gr.Blocks(
        title="🎬 Movie Dubbing Tool",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="purple",
        ),
    ) as app:
        gr.Markdown(
            """
            # 🎬 AI Movie Dubbing Tool

            **Translate movie dialogue to Hindi/English while preserving emotions,
            background music, and the original movie feel.**

            Upload a video clip or paste a Google Drive link for full movies.
            The pipeline runs entirely on GPU — no external paid services required.

            > ⚠️ **Personal use only.** Process movies you own for your own viewing.
            > Test with public-domain films like [Sintel](https://durian.blender.org/download/)
            > or [Tears of Steel](https://mango.blender.org/).
            """
        )

        with gr.Row():
            # ── Left column: Input ──────────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 📥 Input")

                video_input = gr.File(
                    label="Upload Video (small clips, <500MB)",
                    file_types=["video"],
                    type="filepath",
                )

                drive_url = gr.Textbox(
                    label="Google Drive URL (for full movies)",
                    placeholder="https://drive.google.com/file/d/.../view",
                    info="Paste a Google Drive sharing link for files larger than 500MB",
                )

                target_language = gr.Dropdown(
                    label="Target Language",
                    choices=["Hindi (हिंदी)", "English"],
                    value="Hindi (हिंदी)",
                    info="Language to dub the movie into",
                )

                tts_backend = gr.Dropdown(
                    label="TTS Engine",
                    choices=[
                        "Chatterbox (emotion + voice cloning)",
                        "Kokoro (fast, lightweight)",
                    ],
                    value="Chatterbox (emotion + voice cloning)",
                    info="Chatterbox: better emotion/voice cloning. Kokoro: 10x faster.",
                )

                dub_button = gr.Button(
                    "🎙️ Dub It!",
                    variant="primary",
                    size="lg",
                )

            # ── Right column: Output ────────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Output")

                status_output = gr.Textbox(
                    label="Status",
                    lines=8,
                    interactive=False,
                )

                progress_log = gr.Textbox(
                    label="Pipeline Log",
                    lines=12,
                    interactive=False,
                    show_copy_button=True,
                )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🎬 Original")
                original_player = gr.Video(label="Original Video")

            with gr.Column():
                gr.Markdown("### 🎙️ Dubbed")
                dubbed_player = gr.Video(label="Dubbed Video")

        # ── Wire up the button ──────────────────────────────────────────
        dub_button.click(
            fn=run_dubbing,
            inputs=[video_input, drive_url, target_language, tts_backend],
            outputs=[dubbed_player, progress_log, status_output],
        )

        # Show original video when uploaded
        video_input.change(
            fn=lambda x: x,
            inputs=[video_input],
            outputs=[original_player],
        )

        gr.Markdown(
            """
            ---
            **Pipeline:** Demucs → WhisperX → pyannote → Gemini API → Chatterbox/Kokoro TTS → pyrubberband → FFmpeg

            Built with ❤️ for movie accessibility. All models are open-source (MIT/Apache 2.0).
            """
        )

    return app


def launch_app(share: bool = True, server_port: int = 7860) -> None:
    """Launch the Gradio app."""
    app = create_app()
    app.launch(
        share=share,
        server_port=server_port,
        show_error=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Movie Dubbing Tool UI")
    parser.add_argument(
        "--share",
        action="store_true",
        default=True,
        help="Create a public Gradio share link (default: True)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Server port (default: 7860)",
    )
    args = parser.parse_args()

    launch_app(share=args.share, server_port=args.port)
