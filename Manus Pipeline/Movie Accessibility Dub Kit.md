# Movie Accessibility Dub Kit

> **Status: experimental, personal-use accessibility workflow.** This repository is not a commercial dubbing product, does not grant rights to any film, and must not be used to distribute copyrighted source footage or derivative dubs.

This is a clean handoff of the parts of a movie-accessibility dubbing experiment that were worth keeping. It is deliberately **not** an “upload a film and AI will dub it perfectly” app. The prior tests showed that uncontrolled automation can make the output worse: poor source transcripts, wrong speaker routing, literal or formal translation, cut-off sentences, and timing drift destroy comprehension and immersion.

The renderer therefore accepts only a **human-approved dialogue ledger**. It synthesizes each complete approved line, assigns a pre-reviewed voice using a stable speaker map, fits audio only within a conservative speed limit, preserves the original music/effects stem, creates **English-only subtitles**, and generates a manifest plus release-QC report.

## What this kit solves—and what it does not

| Stage | Included here | Intentionally not automated |
|---|---|---|
| Dialogue source | A structured, validated approval ledger | ASR/transcription from noisy film audio |
| Translation | A field for approved natural Hinglish and English subtitle text | Direct machine translation without a fluent review |
| Speaker voices | A manual `speaker_id → male/female` voice map | Cue-by-cue gender guessing from pitch/F0 |
| Timing | Whole-line generation plus bounded tempo fitting | Cutting phonemes, fragment fallbacks, or silent padding tricks |
| Soundtrack | Mix the synthesized dialogue with a separate music/effects stem | High-quality source separation from every complex movie mix |
| Output | MKV with dubbed audio, English subtitle stream, manifest, and QC report | Guarantees of professional film/OTT quality |

The `max_tempo` default is **1.35×**. The renderer hard-stops above **1.50×**. If the full approved sentence cannot fit, it asks for a shorter approved rewrite at a word boundary rather than chopping speech. This is the main design choice that prevents the most frustrating failure from earlier attempts: audible cut-offs.

## Architecture

```text
Human-reviewed source + translation + speaker map
                    │
                    ▼
          Approved dialogue ledger (JSON)
                    │
                    ▼
  Piper TTS per complete line → bounded FFmpeg tempo fit
                    │
                    ▼
          Dubbed dialogue stem + render manifest
                    │
                    ├──► English-only SRT subtitle stream
                    ▼
Original music/effects (“no vocals”) stem → sidechain ducking + mix
                    │
                    ▼
       MKV mux → technical QC report → manual listening review
```

> **Most important rule:** Do not let an LLM, ASR model, or pitch heuristic silently overwrite a human-approved source line, translation, or speaker route after review.

## Requirements

Install the local tools before using the kit. FFmpeg handles media probing, timing, mix, and MKV muxing. Piper provides local speech synthesis. The Python dependencies are `numpy` and `soundfile`.

```bash
sudo pip3 install piper-tts numpy soundfile
# Install FFmpeg through your operating system package manager if it is not already available.
ffmpeg -version
ffprobe -version
python3 -m piper --help
```

To create a music-and-effects stem, use a separation tool such as [Demucs][1]. Treat the resulting `no_vocals` stem as an input that needs a human listening check, especially during overlap, crowd scenes, or music-heavy dialogue. Film vocal separation is not perfect.

## Project setup

Copy the two templates into a private project folder outside Git. Do **not** commit films, isolated stems, voice-model binaries, rendered outputs, raw transcripts, or any personal/private media to GitHub.

```bash
mkdir -p private_project
cp examples/project.config.example.json private_project/config.json
cp examples/approved_dialogue_ledger.example.json private_project/approved_dialogue_ledger.json
```

Edit `config.json` to point at your own authorized video, your own `no_vocals` music/effects stem, and locally stored Piper voice models. Edit `approved_dialogue_ledger.json` only after you have reviewed each cue.

| Ledger field | Meaning | Gate enforced by the renderer |
|---|---|---|
| `start`, `end` | The verified dialogue window in seconds | Must be valid and chronological |
| `speaker_id` | A stable recurring speaker label such as `SPEAKER_02` | Must be present in the manual `voice_map` |
| `tts_text` | Exact approved Hinglish/Hindi text to speak | Must be non-empty; digits are blocked by default |
| `english_subtitle` | Viewer-facing subtitle text | Must be non-empty and contain no Devanagari |
| `source_confidence` | `green`, `approved`, or `human_verified` only | Amber/uncertain rows block rendering |
| `translation_approved` | Human sign-off on spoken meaning and register | Must be `true` |

For a natural Hinglish dub, write one natural mixed-language utterance where it belongs. Do not alternate entire formal Hindi and English sentences merely to hit a ratio. Keep names, brands, and any English terms that a real speaker would retain. Spell any numbers as words in the intended spoken language before synthesis.

## Run the pipeline

Start with preflight. It creates `outputs/preflight.json` and blocks unreviewed translations, ambiguous speaker routing, non-English subtitle text, and unsafe configuration.

```bash
python3 src/dubkit.py preflight \
  --project-dir private_project \
  --config private_project/config.json \
  --ledger private_project/approved_dialogue_ledger.json
```

Run one stage at a time while experimenting. This makes the process resumable and prevents a later error from forcing you to rerun source review or translation.

```bash
python3 src/dubkit.py render --project-dir private_project --config private_project/config.json --ledger private_project/approved_dialogue_ledger.json
python3 src/dubkit.py subtitles --project-dir private_project --config private_project/config.json
python3 src/dubkit.py mix --project-dir private_project --config private_project/config.json
python3 src/dubkit.py mux --project-dir private_project --config private_project/config.json
python3 src/dubkit.py qc --project-dir private_project --config private_project/config.json
```

When the input ledger and voices have already been tested on a short listener-approved scene, the full sequence can run with `all`:

```bash
python3 src/dubkit.py all \
  --project-dir private_project \
  --config private_project/config.json \
  --ledger private_project/approved_dialogue_ledger.json
```

The result is written under `private_project/outputs/`.

| File | Purpose |
|---|---|
| `dubbed_dialogue.wav` | Synthesized dialogue-only stem |
| `subtitles.en.srt` | English-only subtitle source |
| `mixed_audio.m4a` | Dubbed dialogue mixed with original music/effects |
| `dubbed_accessibility.mkv` | Video with a Hinglish audio stream and English subtitle stream |
| `render_manifest.json` | Per-line source, voice route, timing, and immutable-text record |
| `release_qc.json` | Technical checks, SHA-256 checksum, and required remaining listening checks |

## Mandatory quality gates

A long render is appropriate only after a short scene passes the following gates. If any gate fails, correct only the affected ledger rows or voice mapping; do not restart the entire pipeline in the hope that a broader research change will help.

| Gate | Pass condition | If it fails |
|---|---|---|
| Meaning | A fluent listener confirms the subtitle and spoken line preserve the scene’s meaning | Fix the source/translation ledger row; do not change audio timing first |
| Register | The line sounds conversational, not textbook Hindi | Rewrite the approved `tts_text` naturally |
| Voice route | The visible recurring character has the intended voice | Correct the persistent `speaker_id → voice_map`, not a single pitch threshold |
| Timing | No rushed speech, delayed cue, overlap, or word cut-off | Use a shorter approved line or reserve more gap; never slice the waveform |
| Soundtrack | Score/SFX remain present and intelligible under dialogue | Check the separation stem and adjust mix/ducking; do not discard the original soundtrack |
| Output | Video, selected audio, and English subtitles play in VLC | Read `release_qc.json`, then test a dialogue-dense and a music-heavy scene manually |

## Antigravity handoff prompt

Copy the following prompt into Antigravity **after** uploading only this repository and your own private configuration/ledger locally. Do not upload copyrighted films or private voice recordings to a public repository.

```text
You are extending a private, personal-use movie accessibility dubbing kit. Read README.md before writing code. Preserve the current safety contract:

1. Treat approved_dialogue_ledger.json as immutable human-approved source. Do not replace, compact, fragment, translate, or re-time its tts_text automatically.
2. Do not guess male/female voices per cue. Voice routing must come only from a stable, manually reviewed speaker_id → voice_map mapping. Uncertain cues must block or enter a review list.
3. Never cut waveform tails, phonemes, words, or use fragment fallback to fit a cue. Use complete-line TTS. If it cannot fit under max_tempo (hard ceiling 1.50×), stop and request a shorter human-approved rewrite at a word boundary or a timeline decision.
4. Preserve original music/effects by mixing the dubbed dialogue with the supplied no-vocals stem using ducking. Do not overwrite source footage or original delivered artifacts.
5. Create English-only viewer subtitles. The TTS may use Devanagari, but the subtitle stream must remain English text.
6. Keep all work resumable: separate source-review/ledger, TTS renders, timing manifest, mix, mux, and release QC. Do not rerun valid upstream stages when only a downstream step changes.
7. Use the provided CLI and add tests for any behavior change. Do not build a public upload-and-dub service, user accounts, or distribution feature.

First task: inspect src/dubkit.py and examples. Then propose the smallest isolated improvement, its tests, and the specific files you will edit. Do not implement changes until the plan is explicit.
```

## Scope and limitations

This code is the reusable **renderer and quality gate**, not a solved end-to-end movie-dubbing system. Automatic source recovery from a film mix, cross-language translation, diarization, speaker identity, emotion transfer, and lip sync remain distinct hard problems. Professional products such as [Sarvam Dub][2] and [NeuralGarage VisualDub][3] are actively working on timing, voice identity, and visual localization at a far deeper scale. This kit is most useful for small, personally reviewed scenes where clarity and honest evaluation matter more than automation.

## License and responsible use

The included code is released under the MIT License. You are responsible for ensuring that you have the rights or permission required to process any media, model, voice, and subtitle content. Keep testing private. Do not impersonate real people, publish derivative dubs, or present experimental output as an official translation.

## References

[1] [Demucs — source separation project][1].

[2] [Sarvam Dub — Indian-language dubbing and timing control][2].

[3] [VisualDub by NeuralGarage — visual dubbing and cinematic lip sync][3].

[1]: https://github.com/facebookresearch/demucs "Demucs"
[2]: https://www.sarvam.ai/blogs/sarvam-dub "Sarvam Dub"
[3]: https://visualdub.ai/ "VisualDub"
