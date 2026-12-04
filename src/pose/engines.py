"""
Pose engines: two different pose models behind ONE simple interface.

    engine = create_engine("mediapipe", fps=30)   # or "yolo"
    landmarks = engine.detect(frame)              # one BGR frame from OpenCV
    engine.close()

detect() returns a list of points (each with .x and .y as 0.0-1.0 fractions
of the frame, and .conf as 0.0-1.0 confidence), or None if nobody was found.

Each engine also says which points it has and how to draw them, so the
scorer, the desktop tracker and the website don't need to care which model
is running:
    engine.LANDMARKS      - which point is the hip/knee/ankle/heel/toe per leg
    engine.CONNECTIONS    - pairs of points joined by skeleton lines
    engine.LOWER_BODY     - points drawn teal (GOATA lower body)
    engine.HEAD_CONTROL   - points drawn yellow (head control)
    engine.MIN_CONFIDENCE - points below this confidence aren't drawn

Which engine to use is set by POSE_ENGINE in config.py.
"""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from goata import scorer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Longest side (in pixels) of the image we hand to the model.
# Smaller = faster detection.
DETECT_SIZE = 640


def scale_to_fit(frame, max_side):
    """Shrink a frame so its longest side is max_side, keeping its shape."""
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return frame  # already small enough, don't upscale
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


class MediaPipeEngine:
    """MediaPipe Pose Landmarker: 33 points, including heels and toes.

    Runs in VIDEO mode, which uses the previous frames to follow the
    athlete smoothly. That's why its points shake about half as much as
    YOLO's, which looks at every frame from scratch.
    """
    NAME = "mediapipe"
    MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker.task"
    LANDMARKS = scorer.LANDMARKS_MEDIAPIPE
    CONNECTIONS = (
        (11, 12),              # shoulders
        (11, 13), (13, 15),    # left arm
        (12, 14), (14, 16),    # right arm
        (11, 23), (12, 24),    # torso sides
        (23, 24),              # hips
        (23, 25), (25, 27), (27, 29), (27, 31),  # left leg (to heel and toe)
        (24, 26), (26, 28), (28, 30), (28, 32),  # right leg
    )
    LOWER_BODY = (23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
    HEAD_CONTROL = (0, 7, 8, 9, 10)
    MIN_CONFIDENCE = 0.0  # draw every point, like the original tracker did

    def __init__(self, fps):
        import mediapipe as mp  # imported here so YOLO users don't need it loaded
        if not self.MODEL_PATH.exists():
            raise SystemExit(f"Model not found: {self.MODEL_PATH}")
        self.mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self.fps = fps
        self.frame_index = 0

    def detect(self, frame):
        # Detect on a smaller copy for speed. MediaPipe wants RGB; OpenCV gives BGR.
        small = scale_to_fit(frame, DETECT_SIZE)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        # VIDEO mode needs a timestamp that always goes up. Derive it from the
        # frame count so it works the same for webcams and video files.
        timestamp_ms = int(self.frame_index * 1000 / self.fps)
        self.frame_index += 1
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        return [SimpleNamespace(x=lm.x, y=lm.y,
                                conf=lm.visibility if lm.visibility is not None else 1.0)
                for lm in result.pose_landmarks[0]]

    def close(self):
        self.landmarker.close()


class YoloEngine:
    """Ultralytics YOLO26-pose: 17 COCO points, no heels or toes.

    Heel flick and IABH can't be scored with it (they show "n/a") until
    it's trained on foot points.
    """
    NAME = "yolo"
    # If the file isn't there, Ultralytics downloads it the first time (about 8 MB)
    MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n-pose.pt"
    LANDMARKS = scorer.LANDMARKS_YOLO
    # 0 nose, 1/2 eyes, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists,
    # 11/12 hips, 13/14 knees, 15/16 ankles   (odd = left, even = right)
    CONNECTIONS = (
        (5, 6),               # shoulders
        (5, 7), (7, 9),       # left arm
        (6, 8), (8, 10),      # right arm
        (5, 11), (6, 12),     # torso sides
        (11, 12),             # hips
        (11, 13), (13, 15),   # left leg
        (12, 14), (14, 16),   # right leg
    )
    LOWER_BODY = (11, 12, 13, 14, 15, 16)
    HEAD_CONTROL = (0, 1, 2, 3, 4)
    # YOLO gives points it can't see (e.g. out of frame) a low score
    MIN_CONFIDENCE = 0.5

    def __init__(self, fps):
        from ultralytics import YOLO  # imported here: it's slow to load
        self.model = YOLO(str(self.MODEL_PATH))

    def detect(self, frame):
        result = self.model.predict(frame, imgsz=DETECT_SIZE, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return None
        # YOLO finds EVERY person; assume the athlete is the biggest box
        boxes = result.boxes.xywh.cpu().numpy()
        biggest = int(np.argmax(boxes[:, 2] * boxes[:, 3]))
        xy = result.keypoints.xyn[biggest].cpu().numpy()   # shape (17, 2)
        conf = result.keypoints.conf
        conf = conf[biggest].cpu().numpy() if conf is not None else np.ones(len(xy))
        return [SimpleNamespace(x=float(x), y=float(y), conf=float(c))
                for (x, y), c in zip(xy, conf)]

    def close(self):
        pass


ENGINES = {"mediapipe": MediaPipeEngine, "yolo": YoloEngine}


def create_engine(name, fps):
    """Make the engine called name ("mediapipe" or "yolo")."""
    if name not in ENGINES:
        raise SystemExit(f"Unknown POSE_ENGINE {name!r}. Use one of: {', '.join(ENGINES)}")
    return ENGINES[name](fps)
