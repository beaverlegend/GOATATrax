"""
App-wide settings for GOATATrax (the desktop tracker and the web app).
Change things here, not in the code.
"""
from pathlib import Path

# The app's name, shown in the browser tab and page header.
# Renaming the project? This is the only line you need to change.
APP_NAME = "GOATATrax"

PROJECT_ROOT = Path(__file__).resolve().parent

# Which pose model to use, for both the desktop tracker and the web app:
#   "mediapipe" - smoother tracking, has heels and toes, so all three GOATA
#                 checks (bow load, heel flick, IABH) are scored.
#   "yolo"      - YOLO26-pose. No heel/toe points yet, so only bow load is
#                 scored. Switch to it once it's trained on foot points.
POSE_ENGINE = "mediapipe"

# The site runs at http://127.0.0.1:<PORT>
PORT = 5000

# Every processed clip gets its own folder in here: data/<job id>/
# (converted video + results JSON). Safe to delete to free up space.
DATA_DIR = PROJECT_ROOT / "data"

# Upload limits. Processing runs at roughly 1.4x the clip's length on a
# laptop CPU, so 60 s keeps the wait under about a minute and a half.
MAX_CLIP_SECONDS = 60
MAX_UPLOAD_MB = 500

# Every upload is converted to an H.264 MP4 at a fixed frame rate before
# tracking, so the browser plays exactly the frames we analysed.
# The longest side is capped so 4K phone clips don't slow everything down.
MAX_VIDEO_SIDE = 1920

# Flagged moments: stretches where the GOATA score stays below
# FLAG_BELOW_SCORE for at least FLAG_MIN_SECONDS. Shorter dips are
# usually tracking noise, not real movement.
FLAG_BELOW_SCORE = 60
FLAG_MIN_SECONDS = 0.3
