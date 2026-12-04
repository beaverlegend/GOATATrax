"""
Run the existing pose tracking + GOATA scoring on a whole video, and
return the results as plain data (dicts and lists) ready to send as JSON.

Nothing here does new maths. It reuses:
  - pose.engines            -> the same pose model the desktop tracker uses
  - scorer.score_frame()    -> the GOATA scores for one frame
  - scorer.measure_*()      -> the numbers the overlay labels show
so the web app and the desktop tracker always agree.
"""
import threading
import time

import cv2

import config
from goata import scorer
from pose.engines import create_engine

# Only process one video at a time: two at once would just make both
# slower on a laptop CPU.
_lock = threading.Lock()

# Labels shown in the app, in display order
CHECKS = [
    {"id": "bow_load", "label": "Bow load"},
    {"id": "heel_away", "label": "Heel flick"},
    {"id": "iabh", "label": "IABH"},
]


def r(value, digits=4):
    """Round a float so the JSON file stays small (None passes through)."""
    return None if value is None else round(float(value), digits)


def percent(measure, pts, outward, check):
    """A heel/IABH measurement as % of leg length, or None if the model
    doesn't have the points it needs."""
    if not scorer.can_measure(check, pts):
        return None
    return r(measure(pts, outward) * 100, 1)


def analyze_frame(engine, frame):
    """Track + score ONE frame. Returns a small dict for the JSON."""
    landmarks = engine.detect(frame)
    if landmarks is None:
        return {"kp": None, "overall": None}

    h, w = frame.shape[:2]
    layout = engine.LANDMARKS
    scores = scorer.score_frame(landmarks, w, h, layout=layout)
    view, outward = scorer.detect_view(landmarks, w, h, layout)

    legs = {}
    for side in ("left", "right"):
        pts = scorer.leg_points(landmarks, side, w, h, layout)
        checks = dict(scores[side])
        composite = checks.pop("composite")
        legs[side] = {
            "outward": outward[side],    # which side of the leg the labels go
            "composite": composite,
            "checks": checks,            # each check's score / pass / reason
            # Raw measurements for the overlay labels (same as the desktop tracker)
            "bow_deg": r(scorer.measure_bow_load(pts, outward[side]), 2),  # None = leg bent
            "heel_pct": percent(scorer.measure_heel_away, pts, outward[side], "heel_away"),
            "iabh_pct": percent(scorer.measure_iabh, pts, outward[side], "iabh"),
        }

    return {
        # [x, y, confidence] per landmark; x and y are 0-1 fractions of the frame
        "kp": [[r(p.x), r(p.y), r(p.conf, 2)] for p in landmarks],
        "view": view,
        "overall": scores["overall"],
        "legs": legs,
    }


def find_flags(frames, fps):
    """Find stretches where the GOATA score stays below the pass mark.

    Frames with no score (no pose, or both legs bent) are skipped over:
    they neither start nor end a stretch.
    Returns a list like [{"start": 7.5, "end": 12.0, "avg": 4,
                          "lowest": 0, "lowest_t": 9.03}, ...]
    """
    flags = []
    current = None  # the stretch we're inside right now, if any

    def close(stretch):
        if stretch["end_i"] - stretch["start_i"] + 1 >= config.FLAG_MIN_SECONDS * fps:
            flags.append({
                "start": r(stretch["start_i"] / fps, 2),
                "end": r((stretch["end_i"] + 1) / fps, 2),
                "avg": round(sum(stretch["scores"]) / len(stretch["scores"])),
                "lowest": stretch["lowest"],
                "lowest_t": r(stretch["lowest_i"] / fps, 2),
            })

    for i, frame in enumerate(frames):
        score = frame["overall"]
        if score is None:
            continue
        if score < config.FLAG_BELOW_SCORE:
            if current is None:
                current = {"start_i": i, "scores": [], "lowest": score, "lowest_i": i}
            current["end_i"] = i
            current["scores"].append(score)
            if score < current["lowest"]:
                current["lowest"], current["lowest_i"] = score, i
        elif current is not None:
            close(current)
            current = None
    if current is not None:
        close(current)
    return flags


def analyze_video(path, on_progress=None):
    """Process every frame of a (converted, fixed-frame-rate) video.

    on_progress - optional function called as on_progress(0.0 ... 1.0)
    Returns the full results dict (see README for the format).
    """
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    started = time.perf_counter()
    frames = []
    with _lock:
        # A fresh engine per video: MediaPipe follows the athlete from frame
        # to frame, so it must start clean for each new clip.
        engine = create_engine(config.POSE_ENGINE, fps)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(analyze_frame(engine, frame))
                if on_progress and len(frames) % 5 == 0:
                    on_progress(min(len(frames) / total, 1.0))
        finally:
            engine.close()
            cap.release()

    return {
        "app_name": config.APP_NAME,
        "video": {"fps": fps, "frame_count": len(frames), "width": width,
                  "height": height, "duration": r(len(frames) / fps, 3)},
        "checks": CHECKS,
        # Which checks this pose model can score at all (YOLO has no feet yet)
        "available": {name: scorer.can_measure(name, engine.LANDMARKS["left"])
                      for name in scorer.CHECKS},
        "pass_score": config.FLAG_BELOW_SCORE,
        # How to draw this model's skeleton (the overlay copies the desktop tracker)
        "skeleton": {
            "engine": engine.NAME,
            "connections": engine.CONNECTIONS,
            "lower_body": engine.LOWER_BODY,
            "head": engine.HEAD_CONTROL,
            "legs": engine.LANDMARKS,
            "min_confidence": engine.MIN_CONFIDENCE,
        },
        "frames": frames,
        "flags": find_flags(frames, fps),
        "processing_seconds": r(time.perf_counter() - started, 1),
    }
