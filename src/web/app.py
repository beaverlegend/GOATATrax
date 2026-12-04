"""
GOATATrax web app.

Run it (from the project folder, with the venv switched on):
    python src/web/app.py
then open http://127.0.0.1:5000 in your browser.

How a clip flows through the app:
  1. Browser uploads a clip            -> POST /api/upload  (returns a job id)
  2. A background thread converts it to MP4, then tracks + scores every frame
  3. Browser asks "how far along?"     -> GET /api/jobs/<id>  (every half second)
  4. When done, browser opens          -> /results/<id>
     which loads the video             -> /media/<id>/video.mp4
     and the per-frame data            -> /api/results/<id>
"""
import json
import re
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

# Let Python find config.py (project root) and our packages in src/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import config  # noqa: E402
from web import analysis, video  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
# Re-read HTML templates when they change, so page edits show up on refresh
# without restarting the server. (Python changes still need a restart.)
app.config["TEMPLATES_AUTO_RELOAD"] = True

# Progress of jobs that are running right now, e.g.
#   {"3f2a...": {"state": "analyzing", "progress": 0.42, "error": None}}
# Finished jobs are also saved to disk, so results survive a restart.
jobs = {}

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def job_dir(job_id):
    """Folder for one job. Rejects anything that isn't a job id we made,
    so nobody can ask for e.g. ../../secret.txt."""
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        abort(404)
    return config.DATA_DIR / job_id


@app.context_processor
def add_app_name():
    """Makes {{ app_name }} available in every HTML template."""
    return {"app_name": config.APP_NAME}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def recent_clips(limit=10):
    """The most recently processed clips, newest first, for the upload page."""
    clips = []
    for meta_file in config.DATA_DIR.glob("*/meta.json"):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["id"] = meta_file.parent.name
        meta["when"] = datetime.fromtimestamp(meta["created"]).strftime("%b %d, %H:%M")
        clips.append(meta)
    clips.sort(key=lambda m: m["created"], reverse=True)
    return clips[:limit]


@app.get("/")
def index():
    return render_template("index.html", max_seconds=config.MAX_CLIP_SECONDS,
                           max_mb=config.MAX_UPLOAD_MB, recent=recent_clips())


@app.get("/results/<job_id>")
def results_page(job_id):
    if not (job_dir(job_id) / "result.json").exists():
        abort(404)
    return render_template("results.html", job_id=job_id)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
def process(job_id, original, fps):
    """Runs in a background thread: convert, then track + score."""
    folder = job_dir(job_id)
    job = jobs[job_id]
    try:
        job["state"] = "converting"
        video.convert_to_mp4(original, folder / "video.mp4", fps, config.MAX_VIDEO_SIDE)
        original.unlink()  # the converted copy is all we need now

        job["state"] = "analyzing"

        def on_progress(fraction):
            job["progress"] = fraction

        results = analysis.analyze_video(folder / "video.mp4", on_progress)
        results["clip_name"] = job["name"]  # the uploaded file's name, for the page title
        (folder / "result.json").write_text(json.dumps(results), encoding="utf-8")
        # A tiny summary for the "Recent clips" list, so the upload page
        # doesn't have to read every full results file
        scored = [f["overall"] for f in results["frames"] if f["overall"] is not None]
        meta = {
            "name": job["name"],
            "duration": results["video"]["duration"],
            "created": time.time(),
            "average": round(sum(scored) / len(scored)) if scored else None,
            "flags": len(results["flags"]),
        }
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        job["state"], job["progress"] = "done", 1.0
    except Exception as error:  # show any failure on the page instead of hanging
        job["state"], job["error"] = "error", str(error)


@app.post("/api/upload")
def upload():
    file = request.files.get("video")
    if file is None or not file.filename:
        return jsonify(error="No file was uploaded."), 400
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify(error=f"{ext or 'That file type'} isn't supported. "
                             "Try an .mp4 or .mov clip."), 400

    job_id = uuid.uuid4().hex
    folder = config.DATA_DIR / job_id
    folder.mkdir(parents=True)
    original = folder / f"original{ext}"
    file.save(original)

    # Check the length now, so the user hears about it straight away
    try:
        info = video.probe(original)
    except ValueError as error:
        original.unlink()
        folder.rmdir()
        return jsonify(error=str(error)), 400
    if info["duration"] > config.MAX_CLIP_SECONDS + 0.5:
        original.unlink()
        folder.rmdir()
        return jsonify(error=f"That clip is {info['duration']:.0f} s long. "
                             f"The limit is {config.MAX_CLIP_SECONDS} s; "
                             "trim it and try again."), 400

    # Fixed frame rate for the converted copy: the original's, rounded
    # (29.89 -> 30). daemon=True means the thread won't stop Flask from quitting.
    fps = max(1, round(info["fps"]))
    jobs[job_id] = {"state": "queued", "progress": 0.0, "error": None,
                    "name": file.filename}
    threading.Thread(target=process, args=(job_id, original, fps), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    if job_id in jobs:
        return jsonify(jobs[job_id])
    if (job_dir(job_id) / "result.json").exists():  # finished before a restart
        return jsonify(state="done", progress=1.0, error=None)
    abort(404)


@app.get("/api/results/<job_id>")
def results_json(job_id):
    return send_from_directory(job_dir(job_id), "result.json")


@app.get("/media/<job_id>/video.mp4")
def media(job_id):
    # send_from_directory supports "range requests", which is what lets
    # the browser jump to any point in the video without downloading it all
    return send_from_directory(job_dir(job_id), "video.mp4")


@app.errorhandler(413)
def too_big(_error):
    return jsonify(error=f"That file is over {config.MAX_UPLOAD_MB} MB."), 413


if __name__ == "__main__":
    print(f"{config.APP_NAME} running at http://127.0.0.1:{config.PORT}")
    # debug=False: the auto-reloader would restart the server (and kill any
    # running job) every time a file is saved.
    app.run(host="127.0.0.1", port=config.PORT, debug=False, threaded=True)
