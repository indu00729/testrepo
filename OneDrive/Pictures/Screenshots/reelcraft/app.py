"""ReelCraft web app.

  python app.py          -> opens http://127.0.0.1:8000

Upload a photo or video, wait for the pipeline, preview the reel and download the
package (reel.mp4 + caption + cover + post guide with trending music suggestions) as a zip.
"""
from __future__ import annotations

import shutil
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from werkzeug.utils import secure_filename

from reel_agent.config import settings
from reel_agent.tools import media
from reel_agent.nodes import LANGUAGES
from reel_agent.tools.voice import LANGUAGES as VOICE_LANGS

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024

CAPTION_LANGS = {"auto", *LANGUAGES}
VOICEOVER = {"off", *VOICE_LANGS}
ALLOWED = (media.VIDEO_EXT | media.IMAGE_EXT) - {".heic"}  # ffmpeg builds often lack HEIC

STEPS = [
    ("analyze_media", "Understanding your media"),
    ("fetch_trends", "Checking trends"),
    ("plan_content", "Writing caption, hashtags, reach tips"),
    ("suggest_music", "Matching trending music"),
    ("make_voiceover", "Voiceover"),
    ("render_reel", "Rendering 1080x1920 reel"),
    ("save_package", "Packaging download"),
]

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
POOL = ThreadPoolExecutor(max_workers=1)  # ffmpeg is heavy: one reel at a time, others queue
_graph = None


def graph():
    global _graph
    if _graph is None:
        from reel_agent.graph import build_graph
        _graph = build_graph()
    return _graph


def _set(job_id: str, **kw) -> None:
    with LOCK:
        JOBS[job_id].update(kw)


def _step_states(done: int, running: bool = True) -> list[dict]:
    return [
        {"id": sid, "label": label,
         "state": "done" if i < done else ("running" if i == done and running else "pending")}
        for i, (sid, label) in enumerate(STEPS)
    ]


def _run(job_id: str) -> None:
    job = JOBS[job_id]
    state = dict(job["input"])
    _set(job_id, status="running", steps=_step_states(0))
    done = 0
    try:
        for chunk in graph().stream(state, stream_mode="updates"):
            for node, update in chunk.items():
                state.update(update or {})
                done = max(done, [s[0] for s in STEPS].index(node) + 1) if node in dict(STEPS) else done
                _set(job_id, steps=_step_states(done, running=done < len(STEPS)),
                     notes=list(state.get("notes", [])))
        _set(job_id, status="done", steps=_step_states(len(STEPS), running=False), result={
            "caption": state.get("caption", ""),
            "caption_variants": state.get("caption_variants", []),
            "hashtags": state.get("hashtags", []),
            "mood": state.get("mood"),
            "music": state.get("music"),
            "reach": state.get("reach"),
            "voiceover": {"language": state.get("voiceover", "off"), "script": state.get("voiceover_script", ""),
                          "ok": bool(state.get("voiceover_path"))},
            "full_caption": _read(state, "caption.txt"),
            "best_post_time": state.get("best_post_time", ""),
            "media_type": state.get("media_type"),
            "files": {"reel": state["reel_path"], "cover": state["cover_path"], "zip": state["zip_path"]},
            "zip_name": Path(state["zip_path"]).name,
        })
    except Exception as e:  # surface a readable message in the UI
        print(f"[job {job_id}] failed: {e}")
        _set(job_id, status="error", error=str(e)[-1200:],
             steps=_step_states(done, running=False))


def _read(state: dict, name: str) -> str:
    try:
        return (Path(state["work_dir"]) / name).read_text(encoding="utf-8")
    except Exception:
        return ""


# ───────────────────────── routes ─────────────────────────
def _choice(field: str, allowed: set[str], default: str) -> str:
    v = (request.form.get(field) or "").strip().lower()
    return v if v in allowed else (default if default in allowed else "auto")


@app.get("/")
def index():
    return send_file(Path(__file__).parent / "templates" / "index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "ffmpeg": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
        "groq_key": bool(settings.groq_api_key),
        "models": {"text": settings.groq_text_model, "vision": settings.groq_vision_model,
                   "whisper": settings.groq_whisper_model},
        "default_niche": settings.default_niche,
        "languages": LANGUAGES,
        "voiceover_languages": sorted(VOICE_LANGS),
        "max_upload_mb": settings.max_upload_mb,
    })


@app.post("/api/jobs")
def create_job():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Choose a photo or video first."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify(error=f"Unsupported file type '{ext}'. Use MP4/MOV/WEBM or JPG/PNG/WEBP."), 400
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return jsonify(error="ffmpeg is not installed or not on PATH. Install it and restart the app."), 500
    if not settings.groq_api_key:
        return jsonify(error="GROQ_API_KEY is missing. Add it to .env and restart the app."), 500

    job_id = uuid.uuid4().hex
    settings.input_dir.mkdir(parents=True, exist_ok=True)
    original = secure_filename(f.filename) or f"upload{ext}"
    dest = settings.input_dir / f"{job_id[:8]}_{original}"
    f.save(dest)

    JOBS[job_id] = {
        "id": job_id, "status": "queued", "created": time.time(), "notes": [],
        "steps": _step_states(0, running=False), "error": None, "result": None,
        "input": {
            "input_path": str(dest),
            "job_name": Path(original).stem,
            "niche": (request.form.get("niche") or "").strip() or settings.default_niche,
            "topic_hint": (request.form.get("topic") or "").strip(),
            "voiceover": _choice("voiceover", VOICEOVER, "off"),
            "voice_gender": _choice("voice_gender", {"female", "male"}, "female"),
            "caption_language": _choice("caption_language", CAPTION_LANGS, settings.default_caption_language),
            "notes": [],
        },
    }
    POOL.submit(_run, job_id)
    return jsonify(id=job_id), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        abort(404)
    with LOCK:
        view = {k: job[k] for k in ("id", "status", "steps", "notes", "error", "result")}
    if view["result"]:  # don't leak server paths to the browser
        view["result"] = {k: v for k, v in view["result"].items() if k != "files"}
    return jsonify(view)


@app.get("/files/<job_id>/<kind>")
def job_file(job_id: str, kind: str):
    job = JOBS.get(job_id)
    if not job or not job.get("result") or kind not in ("reel", "cover", "zip"):
        abort(404)
    path = Path(job["result"]["files"][kind])
    if not path.exists():
        abort(404)
    if kind == "zip":
        return send_file(path, as_attachment=True, download_name=job["result"]["zip_name"])
    if request.args.get("download"):
        return send_file(path, as_attachment=True, download_name=f"reel{path.suffix}")
    return send_file(path, conditional=True)  # conditional => HTTP range support for <video>


def main() -> None:
    for d in (settings.input_dir, settings.output_dir, settings.data_dir):
        d.mkdir(parents=True, exist_ok=True)
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        print("WARNING: ffmpeg/ffprobe not found on PATH - install ffmpeg first.")
    if not settings.groq_api_key:
        print("WARNING: GROQ_API_KEY is empty - add it to .env.")
    url = f"http://{settings.web_host}:{settings.web_port}"
    print(f"ReelCraft running at {url}   (Ctrl+C to stop)")
    if not settings.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=settings.web_host, port=settings.web_port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
