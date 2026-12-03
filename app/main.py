import os, re, json, uuid, shutil, subprocess, threading, sqlite3
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent.parent
# Set VIRALCLIP_DATA_DIR to a mounted persistent disk path on hosted deployments.
WORK = Path(os.getenv("VIRALCLIP_DATA_DIR", str(BASE / "workspace"))).expanduser()
# Render's free filesystem is temporary. Keep cloud jobs deliberately small;
# use the local desktop app for longer videos and full-resolution exports.
FREE_MODE = os.getenv("VIRALCLIP_FREE_MODE", "1" if os.getenv("RENDER") else "0").lower() in ("1", "true", "yes")
MAX_UPLOAD_BYTES = 80 * 1024 * 1024 if FREE_MODE else 2 * 1024 * 1024 * 1024
MAX_VIDEO_SECONDS = 300 if FREE_MODE else 6 * 60 * 60
UPLOADS = WORK / "uploads"
OUTPUTS = WORK / "outputs"
for p in (UPLOADS, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ViralClip AI", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(BASE / "app" / "static")), name="static")
DB_PATH = WORK / "jobs.sqlite3"

def init_job_store():
    # SQLite is shared by app workers, unlike a process-local Python dictionary.
    with sqlite3.connect(str(DB_PATH), timeout=30) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                data TEXT NOT NULL
            )
        """)

def save_job_record(job_id, data):
    with sqlite3.connect(str(DB_PATH), timeout=30) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO jobs (id, data) VALUES (?, ?)",
            (job_id, json.dumps(data, ensure_ascii=False))
        )

def update_job(job_id, **fields):
    with sqlite3.connect(str(DB_PATH), timeout=30) as conn:
        row = conn.execute("SELECT data FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return
        data = json.loads(row[0])
        data.update(fields)
        conn.execute("UPDATE jobs SET data = ? WHERE id = ?",
                     (json.dumps(data, ensure_ascii=False), job_id))

def read_job(job_id):
    with sqlite3.connect(str(DB_PATH), timeout=30) as conn:
        row = conn.execute("SELECT data FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return json.loads(row[0]) if row else None

init_job_store()

# BackgroundTasks cannot survive a server restart. Mark interrupted work clearly.
def mark_interrupted_jobs():
    active = ("Queued", "Checking video", "Transcribing audio", "Downloading authorized video")
    with sqlite3.connect(str(DB_PATH), timeout=30) as conn:
        for job_id, raw in conn.execute("SELECT id, data FROM jobs").fetchall():
            data = json.loads(raw)
            status = str(data.get("status", ""))
            if status in active or status.startswith("Rendering clip "):
                data.update(status="Error", error="Processing was interrupted by a server restart. Please submit the video again.")
                conn.execute("UPDATE jobs SET data = ? WHERE id = ?",
                             (json.dumps(data, ensure_ascii=False), job_id))

mark_interrupted_jobs()

def run_cmd(args):
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2500:] or "Command failed")
    return proc.stdout

def ffmpeg_check():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg/ffprobe not found. Install FFmpeg and add it to PATH.")

def video_info(path):
    raw = run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=width,height", "-of", "json", str(path)])
    data = json.loads(raw)
    duration = float(data.get("format", {}).get("duration", 0))
    video = next((s for s in data.get("streams", []) if s.get("width")), {})
    return duration, int(video.get("width", 0)), int(video.get("height", 0))

_WHISPER_MODEL = None
_WHISPER_MODEL_NAME = None
_WHISPER_MODEL_DEVICE = None
_WHISPER_LOCK = threading.Lock()

def transcribe(path):
    global _WHISPER_MODEL, _WHISPER_MODEL_NAME, _WHISPER_MODEL_DEVICE
    # Local use defaults to the better small model; Render Free stays on tiny
    # to reduce the chance of exhausting its limited memory.
    model_name = os.getenv("WHISPER_MODEL", "tiny" if FREE_MODE else "small")
    device_pref = os.getenv("WHISPER_DEVICE", "auto").lower()
    try:
        from faster_whisper import WhisperModel
        # Cache the model between jobs. In auto mode, prefer NVIDIA CUDA FP16,
        # but fall back to CPU INT8 if CUDA/cuDNN is unavailable or VRAM is low.
        with _WHISPER_LOCK:
            if (_WHISPER_MODEL is None or _WHISPER_MODEL_NAME != model_name
                    or (_WHISPER_MODEL_DEVICE is None)):
                _WHISPER_MODEL = None
                _WHISPER_MODEL_NAME = None
                _WHISPER_MODEL_DEVICE = None
                attempts = ([("cuda", "float16"), ("cpu", "int8")]
                            if device_pref == "auto"
                            else [(device_pref, "float16" if device_pref == "cuda" else "int8")])
                last_error = None
                for device, compute_type in attempts:
                    try:
                        _WHISPER_MODEL = WhisperModel(
                            model_name, device=device, compute_type=compute_type,
                            cpu_threads=max(1, os.cpu_count() or 1),
                            num_workers=1
                        )
                        _WHISPER_MODEL_NAME = model_name
                        _WHISPER_MODEL_DEVICE = device
                        break
                    except Exception as load_error:
                        last_error = load_error
                if _WHISPER_MODEL is None:
                    raise RuntimeError(f"Could not load Whisper on {device_pref}: {last_error}")
            model = _WHISPER_MODEL
            actual_device = _WHISPER_MODEL_DEVICE
        segments, _ = model.transcribe(
            str(path), vad_filter=True, word_timestamps=True
        )
        result = []
        for s in segments:
            words = []
            if s.words:
                words = [{"word": w.word, "start": float(w.start), "end": float(w.end)} for w in s.words]
            result.append({"start": float(s.start), "end": float(s.end), "text": s.text.strip(), "words": words})
        return result, f"{model_name} ({actual_device})"
    except ImportError:
        return [], "not-installed"
    except Exception as e:
        return [], "error: " + str(e)

def split_sentences(segments):
    # Join Whisper segments into sentence-like units, retaining time bounds.
    units, buf = [], None
    for seg in segments:
        if buf is None:
            buf = {"start": seg["start"], "end": seg["end"], "text": seg["text"], "words": list(seg.get("words", []))}
        else:
            buf["end"] = seg["end"]
            buf["text"] += " " + seg["text"]
            buf["words"].extend(seg.get("words", []))
        if re.search(r"""[.!?…]["']?$""", seg["text"].strip()) and buf:
            units.append(buf); buf = None
    if buf: units.append(buf)
    return units

def score_text(text):
    t = text.lower()
    score = min(len(t) / 90, 2.0)
    if "?" in text: score += 1.1
    if "!" in text: score += 0.8
    cues = ["secret", "mistake", "never", "always", "why", "how", "because", "important", "truth", "actually",
            "best", "worst", "learn", "remember", "imagine", "problem", "solution", "first", "finally", "stop"]
    score += sum(0.35 for w in cues if re.search(r"\b"+re.escape(w)+r"\b", t))
    return score

def choose_clips(segments, target=40, max_clips=10, duration=0):
    units = split_sentences(segments)
    candidates = []
    for i, u in enumerate(units):
        start, end = u["start"], u["end"]
        # Expand to a useful short-form window by adding adjacent transcript units.
        left, right = max(0, i-1), min(len(units), i+3)
        s, e = units[left]["start"], units[right-1]["end"]
        if e-s < 12:
            continue
        if e-s > 90:
            e = s + 90
        text = " ".join(x["text"] for x in units[left:right])
        if len(text.split()) < 18:
            continue
        candidates.append({"start": max(0, s), "end": min(e, s+target+25), "text": text, "score": score_text(text)})
    candidates.sort(key=lambda x: x["score"], reverse=True)
    picked = []
    for c in candidates:
        if all(c["end"] <= p["start"]-8 or c["start"] >= p["end"]+8 for p in picked):
            picked.append(c)
        if len(picked) >= max_clips: break
    if not picked and duration > 0:
        # Fallback: evenly spaced windows when speech could not be transcribed.
        n = min(max_clips, max(1, int(duration // target)))
        for i in range(n):
            s = max(0, min(duration-target, i * max(1, (duration-target)//max(1,n-1))))
            picked.append({"start": s, "end": min(duration, s+target), "text": "Highlight moment", "score": 0.1})
    return sorted(picked, key=lambda x: x["start"])

def make_copy(text, index):
    clean = re.sub(r"\s+", " ", text).strip()
    first = clean[:100].rstrip(" ,.;:")
    hook = first if len(first) > 12 else f"Wait until you hear this: {first}"
    caption = f"{first}... Save this and share it with someone who needs to hear it."
    tags = "#reels #instagramreels #viralvideo #contentcreator #shortform #mustwatch #learnontiktok"
    return {"hook": hook, "caption": caption, "hashtags": tags}

def srt_time(seconds):
    ms = int(max(0, seconds) * 1000)
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def make_srt(segments, start, end, out):
    lines, idx = [], 1
    for seg in segments:
        a, b = max(start, seg["start"]), min(end, seg["end"])
        if b <= a: continue
        txt = seg["text"].replace("-->", "→").strip()
        if not txt: continue
        lines += [str(idx), f"{srt_time(a-start)} --> {srt_time(b-start)}", txt, ""]
        idx += 1
    # Do not create an empty SRT: FFmpeg's subtitles filter cannot parse it.
    if idx == 1:
        return False
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    return True

def render_clip(source, clip, segments, outdir, idx, quality, captions=True):
    start, end = clip["start"], clip["end"]
    duration = max(1, end-start)
    srt = outdir / f"clip_{idx:02d}.srt"
    has_subtitles = captions and make_srt(segments, start, end, srt)
    # Scale/crop always; add subtitles only when a valid SRT was generated.
    if quality == "4K" and not FREE_MODE:
        vf = "scale=2160:3840:force_original_aspect_ratio=increase,crop=2160:3840"
    elif quality == "720p":
        vf = "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280"
    else:
        vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    if has_subtitles:
        subtitle_path = str(srt).replace(chr(92), "/").replace(":", r"\\:")
        vf += f",subtitles='{subtitle_path}'"
    out = outdir / f"reel_{idx:02d}.mp4"
    run_cmd(["ffmpeg", "-y", "-threads", "0", "-ss", str(start), "-i", str(source), "-t", str(duration),
             "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
             "-c:a", "aac", "-b:a", "256k", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
             "-movflags", "+faststart", str(out)])
    return out, srt if has_subtitles else None

def download_authorized_youtube(url, job_id):
    from urllib.parse import urlparse
    host = (urlparse(url).hostname or "").lower()
    allowed = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtube-nocookie.com"}
    if host not in allowed:
        raise RuntimeError("Please provide a valid YouTube URL.")
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError("yt-dlp is not installed. Run: pip install -r requirements.txt")
    outtmpl = str(UPLOADS / f"{job_id}.%(ext)s")
    opts = {"outtmpl": outtmpl, "format": "bv*+ba/b", "merge_output_format": "mp4",
            "noplaylist": True, "quiet": True, "no_warnings": True}
    if FREE_MODE:
        opts["max_filesize"] = MAX_UPLOAD_BYTES
        opts["match_filter"] = lambda info, *, incomplete: (
            "Free hosted mode supports videos up to 5 minutes."
            if info.get("duration") and info["duration"] > MAX_VIDEO_SECONDS else None
        )
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        prepared = ydl.prepare_filename(info)
    candidates = [Path(prepared), Path(str(Path(prepared).with_suffix(".mp4")))]
    source = next((x for x in candidates if x.exists()), None)
    if source is None:
        matches = list(UPLOADS.glob(f"{job_id}.*"))
        source = matches[0] if matches else None
    if source is None:
        raise RuntimeError("Download completed but the video file could not be located.")
    return source

def process_job(job_id, source, max_clips, clip_seconds, quality, captions=True):
    try:
        update_job(job_id, status="Checking video")
        ffmpeg_check()
        duration, width, height = video_info(source)
        if FREE_MODE and duration > MAX_VIDEO_SECONDS:
            raise RuntimeError("Free hosted mode supports videos up to 5 minutes. Run ViralClip AI on your computer for longer videos.")
        update_job(job_id, status="Transcribing audio", duration=duration, source_resolution=f"{width}x{height}")
        segments, model = transcribe(source)
        clips = choose_clips(segments, target=clip_seconds, max_clips=max_clips, duration=duration)
        if not clips:
            raise RuntimeError("Could not find usable sections. Try another video or install faster-whisper.")
        outdir = OUTPUTS / job_id
        outdir.mkdir(parents=True, exist_ok=True)
        results = []
        for i, clip in enumerate(clips, 1):
            update_job(job_id, status=f"Rendering clip {i}/{len(clips)}")
            out, srt = render_clip(source, clip, segments, outdir, i, quality, captions)
            copy = make_copy(clip["text"], i)
            results.append({"file": f"/download/{job_id}/{out.name}", "subtitle": f"/download/{job_id}/{srt.name}" if srt else None,
                            "start": round(clip["start"],1), "end": round(clip["end"],1), "text":clip["text"],
                            "score":round(clip["score"],2), **copy})
        (outdir / "clips.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        update_job(job_id, status="Complete", clips=results, model=model, error=None)
    except Exception as e:
        update_job(job_id, status="Error", error=str(e))

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE / "app" / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
def health():
    try:
        WORK.mkdir(parents=True, exist_ok=True)
        probe = WORK / ".write-check"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        storage_writable = True
    except Exception:
        storage_writable = False
    return {"ok":storage_writable, "ffmpeg":bool(shutil.which("ffmpeg")),
            "whisper_installed":__import__("importlib").util.find_spec("faster_whisper") is not None,
            "storage_writable":storage_writable, "free_mode":FREE_MODE,
            "max_upload_mb":MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_video_seconds":MAX_VIDEO_SECONDS,
            "quality_mode":True,
            "max_clips":5 if FREE_MODE else 30,
            "max_clip_seconds":60 if FREE_MODE else 90,
            "transcription_decode":"standard accuracy with word timestamps",
            "persistent_storage_configured":os.getenv("VIRALCLIP_DATA_DIR") == "/var/data" and os.path.ismount(str(WORK)),
            "storage_note":"Temporary storage: download finished clips before the service sleeps or restarts." if FREE_MODE else "Local storage path.",
            "data_dir":str(WORK)}

@app.post("/api/jobs")
async def create_job(background_tasks: BackgroundTasks, video: UploadFile = File(...),
                     clips: int = Form(10), clip_seconds: int = Form(40), quality: str = Form("1080p"),
                     captions: bool = Form(True)):
    if not video.filename:
        raise HTTPException(400, "Choose a video file")
    ext = Path(video.filename).suffix.lower()
    if ext not in [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"]:
        raise HTTPException(400, "Unsupported video format")
    video.file.seek(0, os.SEEK_END)
    upload_size = video.file.tell()
    video.file.seek(0)
    if upload_size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Maximum upload size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB in this mode.")
    job_id = uuid.uuid4().hex[:10]
    dest = UPLOADS / f"{job_id}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(video.file, f)
    save_job_record(job_id, {"id":job_id, "status":"Queued", "clips":[], "error":None})
    background_tasks.add_task(process_job, job_id, dest,
                              max(1, min(clips, 5 if FREE_MODE else 30)),
                              max(15, min(clip_seconds, 60 if FREE_MODE else 90)),
                              "720p" if FREE_MODE else ("4K" if quality=="4K" else "1080p"), captions)
    return {"id":job_id}

@app.post("/api/jobs/url")
async def create_url_job(background_tasks: BackgroundTasks, url: str = Form(...),
                         clips: int = Form(10), clip_seconds: int = Form(40), quality: str = Form("1080p"),
                         captions: bool = Form(True)):
    job_id = uuid.uuid4().hex[:10]
    save_job_record(job_id, {"id": job_id, "status": "Downloading authorized video", "clips": [], "error": None})
    def download_then_process():
        try:
            source = download_authorized_youtube(url.strip(), job_id)
            process_job(job_id, source,
                        max(1, min(clips, 5 if FREE_MODE else 30)),
                        max(15, min(clip_seconds, 60 if FREE_MODE else 90)),
                        "720p" if FREE_MODE else ("4K" if quality == "4K" else "1080p"), captions)
        except Exception as e:
            update_job(job_id, status="Error", error=str(e))
    background_tasks.add_task(download_then_process)
    return {"id": job_id}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    data = read_job(job_id)
    if not data: raise HTTPException(404, "Job not found. Please start a new clip job.")
    return data

@app.get("/download/{job_id}/{filename}")
def download(job_id: str, filename: str):
    if ".." in filename or "/" in filename or "\\\\" in filename: raise HTTPException(400, "Invalid filename")
    path = OUTPUTS / job_id / filename
    if not path.exists(): raise HTTPException(404, "File not found")
    return FileResponse(path, filename=filename)
