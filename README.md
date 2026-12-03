# ViralClip AI

A local-first, open-source starter app for turning videos you own or are authorized to edit into Instagram-ready vertical clips.

## What works in this MVP
- Browser UI served locally by FastAPI
- Upload a local video file or submit an authorized YouTube URL via yt-dlp
- Optional transcription with faster-whisper (runs locally)
- Heuristic highlight selection from transcript segments
- Vertical 9:16 clip rendering with FFmpeg
- Burned-in subtitles, normalized audio, and MP4 exports
- Per-clip hook, caption, and hashtag suggestions
- Windows desktop wrapper option using pywebview

## Important limits
- Free Render mode is a temporary demo, not durable production hosting. It limits uploads to 80 MB, videos to 5 minutes, jobs to 5 clips (up to 60 seconds each), and output to the selected resolution up to 1080p; it uses standard Whisper word timestamps, CRF 19 video encoding, 256 kbps audio, and loudness normalization. Processing may take longer on Render Free. Download each result immediately: Render Free has an ephemeral filesystem and deletes local uploads, SQLite records, and outputs after restart, redeploy, or spin-down. Free web services sleep after 15 minutes without inbound traffic and cannot attach persistent disks. For reliable free personal use, run the app on your own computer; processing, uploads, SQLite, and outputs then stay on your computer. Do not promise permanent cloud storage or uninterrupted processing to users on the free hosted tier.
- Use uploads or media you own / have permission to download and edit.
- YouTube URL input uses yt-dlp for videos you own or are authorized to download/edit. It does not bypass DRM, private-video permissions, or access controls. YouTube terms and copyright still apply; if a URL cannot be downloaded, use your own authorized video export and upload it.
- 4K output is only possible when the source has enough resolution. Rendering 4K from a low-resolution source does not create real detail.
- Whisper model downloads require internet on first use; `tiny` is the default lightweight model, especially for constrained cloud instances. For better transcription use `small` or `medium` if your hardware can handle it.
- Hook/caption/hashtag suggestions are local templates, not guaranteed viral performance.

## Requirements
- Python 3.10+
- FFmpeg installed and available on PATH (`ffmpeg` and `ffprobe`)
- Windows, macOS, or Linux
- 8 GB RAM recommended; more helps with larger Whisper models

## Run the web app
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```
Open http://127.0.0.1:8000

## Run as desktop app
Install the optional wrapper:
```bash
pip install pywebview
python desktop_app.py
```
It starts the same local app and opens it in a native window. If pywebview is not installed, use the browser mode.

## Better transcription and NVIDIA GPU

Local mode defaults to the `small` Whisper model with CPU INT8. This is the reliable setting for an 8 GB PC with an older GeForce GT 730: GT 730 cards have multiple hardware variants, and this generation may not work with the current CUDA 12/cuDNN 9 stack required by current faster-whisper/CTranslate2 releases. The GT 730 can still drive the display; do not assume its 4 GB VRAM means it can accelerate Whisper.

For Windows PowerShell:
```powershell
$env:WHISPER_MODEL="small"
$env:WHISPER_DEVICE="cpu"
python run.py
```

Model options: tiny, base, small, medium, large-v3. On 8 GB system RAM, use `small` first and close other heavy applications while processing. If memory pressure or paging makes the PC unresponsive, use `base`. Do not select `medium` or `large-v3` on this machine as a default. Current faster-whisper GPU inference requires NVIDIA CUDA 12 cuBLAS and cuDNN 9 runtime libraries; see the [faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu).

## Processing notes
- Video processing runs locally on your computer.
- Uploads, generated files, and SQLite job records are stored under `VIRALCLIP_DATA_DIR` when set, otherwise under `workspace/`. Local mode keeps these files on your computer. Render Free mode is temporary and must not be used as permanent storage.
- Do not close the app while a job is running.
- For very long videos, ensure sufficient disk space.


## Free Render setup
The app detects Render's `RENDER` environment variable and enables a resource-limited mode automatically. To make this explicit in Render → your Web Service → Environment, set:
- `VIRALCLIP_FREE_MODE=1`
- `WHISPER_MODEL=tiny`

The hosted free mode is best-effort only. If processing a clip restarts the free instance, retry with a shorter/smaller video or run locally. A Render Free service cannot provide permanent file storage. Do not add a paid disk or paid database if your budget must remain zero.

## Free personal-use setup
Run `python run.py` on your Windows computer and open `http://127.0.0.1:8000`. Install FFmpeg and the Python requirements once. Your computer supplies the CPU, memory, and disk space, so video files and results do not disappear when the Render website sleeps. Keep the app running while processing.

## Quality-priority settings for Render Free
- The hosted free mode keeps standard Whisper word-level timestamps, 1080p Full HD output, CRF 19 video encoding, 256 kbps audio, and loudness normalization.
- The Whisper model is cached between jobs to avoid repeated model loading, without reducing transcription decoding quality.
- Processing will take longer on Render Free and may time out or restart on longer/heavier videos. For the most reliable quality and longer projects, run locally on your computer.
