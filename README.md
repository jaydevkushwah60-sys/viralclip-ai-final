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
- This is an MVP, not a cloud-scale production service. For hosted persistence, create a Render persistent disk mounted at `/var/data` and set `VIRALCLIP_DATA_DIR=/var/data`; without that disk, jobs, uploads, and outputs can be lost on restart. Render free instances may sleep, run out of memory, or time out during video processing. BackgroundTasks are process-local; interrupted jobs are marked failed on restart. Durable queue workers and object storage are needed before production-scale use.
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

## Better transcription
Set environment variable before launch:
```bash
# Windows PowerShell
$env:WHISPER_MODEL="small"
python run.py

# macOS/Linux
WHISPER_MODEL=small python run.py
```
Model options: tiny, base, small, medium, large-v3. Choose according to RAM/GPU.

## Processing notes
- Video processing runs locally on your computer.
- Uploads, generated files, and SQLite job records are stored under `VIRALCLIP_DATA_DIR` when set, otherwise under `workspace/`.
- Do not close the app while a job is running.
- For very long videos, ensure sufficient disk space.
