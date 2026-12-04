<div align="center">

# GOATATrax

**Upload a basketball clip. See exactly how the athlete moves, frame by frame, scored against GOATA.**

A computer vision tool that tracks athlete movement, scores it against GOATA biomechanical principles,<br>
and works toward predicting non-contact ACL tear risk.

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-0097A7?style=flat-square&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3-000000?style=flat-square&logo=flask&logoColor=white)

<img src="docs/images/demo.gif" width="420" alt="Skeleton overlay tracking an athlete's legs, with bow load, heel flick and IABH measurements updating live">

[Features](#features) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Roadmap](#roadmap)

</div>

---

## Why

Non-contact ACL tears are one of the most devastating injuries in sports. They end seasons, derail careers, and in many cases, change athletes forever. The frustrating truth is that most of them are preventable.

**GOATA** (Greatest of All Time Actions) is a biomechanics system that studies how the healthiest, most pain-free athletes in the world actually move — from elite performers to indigenous populations to toddlers who have never been told how to walk wrong. It identifies universal movement laws that protect joints, distribute force efficiently, and keep the body resilient under stress.

**GOATATrax makes those principles measurable.** No expensive equipment. No lab. Just a video and an answer, for coaches, athletes, physios, scouts and sports scientists.

---

## Features

<img src="docs/images/results.png" alt="GOATATrax results page: video player with skeleton overlay, per-frame scores, score timeline and flagged moments">

- 🎯 **Frame-accurate skeleton overlay**: drawn on the video and kept in sync while playing, paused or scrubbing.
- ▶️ **A real video player**: play/pause, seek, 0.25× / 0.5× / 1× speed, frame-by-frame stepping, fullscreen, and YouTube's keyboard shortcuts.
- 📈 **Score timeline**: the GOATA score across the whole clip. Click anywhere to jump there.
- 📊 **Live score panel**: bow load, heel flick, IABH and the combined score for each leg, on the frame you're looking at.
- 🚩 **Flagged moments**: every stretch where the score dropped under the pass mark, one click away.
- 🗂️ **Recent clips**: reopen past analyses without uploading again.
- 💻 **Runs locally**: your footage never leaves your computer.

### A closer look

<table>
  <tr>
    <td width="62%"><img src="docs/images/overlay.png" alt="Close-up of the overlay: bow angle, heel and IABH measurements on each leg"></td>
    <td width="38%"><img src="docs/images/panel.png" alt="Score panel for the current frame, per leg"></td>
  </tr>
  <tr>
    <td><b>The overlay</b> shows exactly what's being measured: the shin's lean (magenta) against straight up (yellow), the heel (cyan) and the ankle height (orange).</td>
    <td><b>The panel</b> scores each leg 0–100. Red means below the pass mark; <i>n/a</i> means that check can't be judged on this frame.</td>
  </tr>
</table>

<img src="docs/images/timeline.png" alt="GOATA score over time, with the pass mark and flagged stretches">

<table>
  <tr>
    <td width="50%"><img src="docs/images/upload.png" alt="Upload page with drag and drop and recent clips"></td>
    <td width="50%"><img src="docs/images/flags.png" alt="List of flagged moments with timestamps"></td>
  </tr>
  <tr>
    <td><b>Drag and drop</b> a clip, with a progress bar while it's processed.</td>
    <td><b>Flagged moments</b> with the average and lowest score of each.</td>
  </tr>
</table>

---

## What it measures

Each leg gets a 0–100 score on every frame. The scores are combined per leg, then averaged into one **GOATA score**.

| Check | What it looks for | How it's measured |
|---|---|---|
| **Bow load** | The `( )` leg shape: feet narrow, knees outward of the ankles | Shin tilt from vertical, in degrees. Bent, swinging legs are skipped. |
| **Heel flick** | The heel lifting as the foot leaves the ground | Heel height above the ankle, as % of leg length |
| **IABH** | Inside ankle bone high: the arch isn't collapsing | Ankle height above the toe, as % of leg length |
| Columns | | *Not built yet* |
| Head position | | *Not built yet* |

Measurements are divided by leg length, or are angles, so they mean the same thing whether the athlete is close to the camera or far away. It works from the **front or the back**; side-on views are flagged as unreliable.

---

## Quick start

```powershell
git clone https://github.com/beaverlegend/GOATATrax.git
cd GOATATrax

python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python test.py                      # checks everything is installed

python src/web/app.py
```

Then open **http://127.0.0.1:5000** and drop in a clip (MP4 or MOV, up to 60 s).

> The pose model is included in the repo, and ffmpeg comes bundled with `imageio-ffmpeg`, so there's nothing else to install.

<details>
<summary><b>Keyboard shortcuts</b></summary>

| Key | Action |
|---|---|
| `Space` / `K` | Play / pause |
| `,` / `.` | Previous / next frame |
| `←` / `→` | Back / forward 5 s |
| `J` / `L` | Back / forward 10 s |
| `<` / `>` | Slower / faster |
| `0`–`9` | Jump to 0–90% |
| `Home` / `End` | Start / end |
| `F` | Fullscreen |
| `O` | Overlay on / off |
| `M` | Measurements on / off |

</details>

<details>
<summary><b>Desktop tracker (webcam or video, in an OpenCV window)</b></summary>

```powershell
python src/pose/tracker.py                     # webcam
python src/pose/tracker.py clips/my-clip.mp4   # video file
```

Keys: `q` quit · `space` pause · `m` measurements on / off.

</details>

---

## How it works

```mermaid
flowchart LR
    A[Upload clip] --> B[Convert to H.264 MP4<br>fixed frame rate]
    B --> C[Pose model<br>33 landmarks per frame]
    C --> D[GOATA scorer<br>bow · heel · IABH]
    D --> E[(result.json)]
    B --> F[Browser plays video]
    E --> G[Overlay · panel · timeline<br>redrawn on every frame]
    F --> G
```

1. **Convert:** every upload becomes an H.264 MP4 at a fixed frame rate. Every browser can play it, and phones' variable frame rates can't make the overlay drift.
2. **Track:** [MediaPipe Pose Landmarker](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) finds 33 landmarks on each frame, including heels and toes, and follows the athlete smoothly from frame to frame.
3. **Score:** the same scorer the desktop tracker uses turns those landmarks into GOATA scores and finds the flagged stretches.
4. **Play:** the browser redraws the overlay, panel and timeline every time a new frame appears on screen (`requestVideoFrameCallback`), so they always match the picture.

Processing runs at about **0.6× the clip's length** on a laptop CPU (a 60-second iPhone clip takes about 40 seconds).

---

## Settings

Everything you're likely to change lives in [`config.py`](config.py):

| Setting | What it does |
|---|---|
| `APP_NAME` | The app's name everywhere in the web app |
| `POSE_ENGINE` | `"mediapipe"` (default) or `"yolo"` (YOLO26: no heel/toe points yet, so only bow load is scored) |
| `MAX_CLIP_SECONDS`, `MAX_UPLOAD_MB` | Upload limits |
| `FLAG_BELOW_SCORE`, `FLAG_MIN_SECONDS` | What counts as a flagged moment |
| `PORT` | The web app's port |

The scoring thresholds (when each check scores 0 and 100, the pass marks and the weights) are in `DEFAULT_CONFIG` in [`src/goata/scorer.py`](src/goata/scorer.py).

<details>
<summary><b>Project structure</b></summary>

```
config.py               all settings
src/goata/scorer.py     GOATA scoring (pure maths, no video code)
src/pose/engines.py     the pose models (MediaPipe / YOLO) behind one interface
src/pose/tracker.py     desktop tracker (OpenCV window)
src/web/app.py          web server: pages, upload, background processing
src/web/video.py        converts uploads to browser-friendly MP4
src/web/analysis.py     runs tracking + scoring on every frame -> JSON
src/web/templates/      HTML pages
src/web/static/         CSS + JavaScript (player, overlay, timeline)
models/                 pose model files
data/                   processed clips (one folder each; safe to delete)
```

</details>

---

## Roadmap

- [x] Pose tracking on webcam and video files
- [x] Bow load, heel flick and IABH checks
- [x] Web app: upload, player, synced overlay, timeline, flagged moments
- [ ] Columns and head control checks
- [ ] Tune scoring thresholds on more clips
- [ ] Train YOLO26 on foot points (heel, toe)
- [ ] ACL injury probability model
- [ ] Multi-person tracking for team analysis
- [ ] Export reports for coaches and physios

---

## About GOATA

The GOATA Movement System was developed in 2012 by Gary Scheffler, Ricky Stanzi, RJ Archibald, and José Boesch. It reverse-engineers natural human locomotion by studying slow-motion footage of toddlers, indigenous populations, animals, and pain-free elite athletes — identifying the movement patterns that protect joints and prevent injury. Learn more at [goatamovement.com](https://goatamovement.com).

GOATATrax is an independent project and isn't affiliated with GOATA.

## Author

**Kerry Li** — GitHub · LinkedIn
