"""
GOATATrax pose tracker (desktop window).

Usage (run from anywhere):
    python src/pose/tracker.py                  # live webcam
    python src/pose/tracker.py clips/jump.mp4   # video file (e.g. filmed on your phone)

Controls:
    q      quit
    space  pause / resume (video files only)
    m      show / hide the measurement drawing (takes effect on the next frame)

The pose model (MediaPipe or YOLO26) is chosen by POSE_ENGINE in config.py.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

# When you run "python src/pose/tracker.py", Python only looks for imports
# inside src/pose. Adding the project folder and src/ to the search path
# lets us import config.py and our own packages (goata, pose).
# tracker.py -> pose -> src -> GOATATrax
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import config  # noqa: E402  (imports must come after the path fix)
from goata import scorer  # noqa: E402
from pose.engines import create_engine, scale_to_fit  # noqa: E402

# Longest side of the preview window, so a 4K phone clip fits on screen.
DISPLAY_SIZE = 960


def draw_pose(frame, landmarks, engine):
    """Draw the skeleton and GOATA landmarks onto the frame (in place)."""
    # Use the frame's real size. Landmarks are 0.0-1.0 fractions of it.
    h, w = frame.shape[:2]
    relevant = set(engine.LOWER_BODY) | set(engine.HEAD_CONTROL)

    # Skeleton lines first, so the dots sit on top
    for start_idx, end_idx in engine.CONNECTIONS:
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        if min(start.conf, end.conf) < engine.MIN_CONFIDENCE:
            continue  # one end isn't visible; skip the line
        x1, y1 = int(start.x * w), int(start.y * h)
        x2, y2 = int(end.x * w), int(end.y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    # Dots for the landmarks GOATA cares about
    for idx, landmark in enumerate(landmarks):
        if idx not in relevant or landmark.conf < engine.MIN_CONFIDENCE:
            continue
        x, y = int(landmark.x * w), int(landmark.y * h)
        color = (255, 200, 0) if idx in engine.LOWER_BODY else (0, 255, 255)  # teal / yellow
        cv2.circle(frame, (x, y), 5, color, -1)


PASS_COLOR = (0, 200, 0)    # green (OpenCV colors are BGR, not RGB)
FAIL_COLOR = (0, 0, 255)    # red
TEXT_COLOR = (255, 255, 255)
SKIP_COLOR = (150, 150, 150)  # grey
CHECK_LABELS = {"heel_away": "Heel flick", "iabh": "IABH", "bow_load": "Bow load"}


def draw_scores(frame, scores):
    """Draw the GOATA score panel in the top-left corner (in place).

    scores is the dict from score_frame(), or None if no pose was found.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_h = 22

    # Build the list of (text, color) lines first so we know how tall
    # the background box needs to be.
    if scores is None:
        lines = [("No pose detected", FAIL_COLOR)]
    else:
        overall = scores["overall"] if scores["overall"] is not None else "n/a"
        lines = [(f"GOATA overall: {overall}", TEXT_COLOR)]
        if scores["view"] == "side":
            lines.append(("SIDE VIEW - don't trust", FAIL_COLOR))
        else:
            lines.append((f"View: {scores['view']}", TEXT_COLOR))
        for side in ("left", "right"):
            leg = scores[side]
            composite = leg["composite"] if leg["composite"] is not None else "n/a"
            lines.append((f"{side.upper()}  composite {composite}", TEXT_COLOR))
            for check, label in CHECK_LABELS.items():
                result = leg[check]
                if result["score"] is None:
                    # Skipped: the scorer says why (no foot points, leg bent...)
                    lines.append((f"  {label}: n/a ({result['reason']})", SKIP_COLOR))
                    continue
                verdict = "PASS" if result["pass"] else "FAIL"
                color = PASS_COLOR if result["pass"] else FAIL_COLOR
                lines.append((f"  {label}: {result['score']} {verdict}", color))

    # Semi-transparent dark box so the text is readable over any video:
    # draw a solid box on a copy, then blend the copy 60/40 with the frame.
    box_w, box_h = 260, line_h * len(lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)

    for i, (text, color) in enumerate(lines):
        y = 24 + i * line_h
        cv2.putText(frame, text, (10, y), font, 0.55, color, 1, cv2.LINE_AA)


BOW_LINE_COLOR = (0, 255, 255)   # yellow: straight-up line from the ankle
BOW_COLOR = (255, 0, 255)        # magenta: the shin (ankle -> knee)
HEEL_COLOR = (255, 255, 0)       # cyan: heel's height above the ankle
IABH_COLOR = (0, 165, 255)       # orange: ankle height above toe


def to_px(point):
    """OpenCV drawing needs whole-number pixel positions."""
    return int(round(point[0])), int(round(point[1]))


def draw_measurements(frame, landmarks, layout):
    """Draw exactly what the scorer measures, on each leg (in place).

    Uses the scorer's own measure_ functions, so the numbers on screen are
    the same numbers that get turned into scores.
    """
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, outward_dirs = scorer.detect_view(landmarks, w, h, layout)

    for side in ("left", "right"):
        outward = outward_dirs[side]
        pts = scorer.leg_points(landmarks, side, w, h, layout)
        hip, knee, ankle = pts["hip"], pts["knee"], pts["ankle"]

        # BOW LOAD: shin tilt. Yellow = straight up from the ankle to knee
        # height, magenta = the actual shin. The angle between them is the bow.
        bow = scorer.measure_bow_load(pts, outward)
        if bow is None:
            values = [("bow n/a (bent)", SKIP_COLOR, knee)]
        else:
            cv2.line(frame, to_px(ankle), to_px((ankle[0], knee[1])), BOW_LINE_COLOR, 2)
            cv2.line(frame, to_px(ankle), to_px(knee), BOW_COLOR, 3)
            # OpenCV's font has no degree symbol, so write "deg"
            values = [(f"bow {bow:+.1f} deg", BOW_COLOR, knee)]

        # HEEL FLICK and IABH need heel/toe points (MediaPipe has them,
        # YOLO26 doesn't yet), so they only draw when the model provides them.
        if scorer.can_measure("heel_away", pts):
            heel = pts["heel"]
            # from the ankle's height up/down to the heel
            cv2.arrowedLine(frame, to_px((heel[0], ankle[1])), to_px(heel), HEEL_COLOR, 2, tipLength=0.4)
            values.append((f"heel {scorer.measure_heel_away(pts, outward) * 100:+.1f}%", HEEL_COLOR, heel))
        if scorer.can_measure("iabh", pts):
            toe = pts["toe"]
            # straight down from the ankle to the toe's height
            cv2.line(frame, to_px(ankle), to_px((ankle[0], toe[1])), IABH_COLOR, 2)
            cv2.line(frame, to_px((ankle[0] - 8, toe[1])), to_px((ankle[0] + 8, toe[1])), IABH_COLOR, 2)
            values.append((f"iabh {scorer.measure_iabh(pts, outward) * 100:+.1f}%", IABH_COLOR, ankle))
        for text, color, anchor in values:
            # Put each leg's labels on its outer side so they don't overlap
            (tw, _), _ = cv2.getTextSize(text, font, 0.5, 1)
            x = anchor[0] - tw - 15 if outward < 0 else anchor[0] + 15
            cv2.putText(frame, text, to_px((x, anchor[1])), font, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, to_px((x, anchor[1])), font, 0.5, color, 1, cv2.LINE_AA)

        # Mark which leg the model thinks is which
        cv2.putText(frame, side[0].upper(), to_px((hip[0] - 5, hip[1] - 10)),
                    font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def format_time(seconds):
    """Turn seconds into a stopwatch string, e.g. 83.456 -> "01:23.45"."""
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:05.2f}"


def draw_timer(frame, text):
    """Draw the timer in the top-right corner, on a dark box (in place)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.7, 2)
    w = frame.shape[1]
    x, y = w - tw - 15, 15 + th  # 15 px in from the right and top edges

    # Same see-through box trick as the score panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 10, 5), (w - 5, y + 12), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)
    cv2.putText(frame, text, (x, y), font, 0.7, TEXT_COLOR, 2, cv2.LINE_AA)


def run(source):
    """Track pose on a webcam (source=0) or a video file (source=path)."""
    is_file = isinstance(source, str)
    if is_file and not Path(source).exists():
        raise SystemExit(f"Video not found: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")

    # Frames per second. Some webcams report 0, so fall back to 30.
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if is_file:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Loaded {source}: {total} frames at {fps:.0f} fps")
        total_time = format_time(total / fps)  # whole video length, for the timer

    engine = create_engine(config.POSE_ENGINE, fps)
    print(f"Pose engine: {engine.NAME}")

    # Timer:
    #  - Video file: count frames and divide by fps. That's the time INSIDE
    #    the video, so it stays correct even if tracking makes playback run
    #    slower than real life, and it freezes while paused.
    #  - Webcam: there's no "video time", so use the real clock instead.
    frame_index = 0
    start_time = time.perf_counter()

    paused = False
    show_measurements = True  # press m to hide/show the measurement drawing

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break  # end of video (or camera disconnected)

            landmarks = engine.detect(frame)

            scores = None
            if landmarks is not None:
                draw_pose(frame, landmarks, engine)
                h, w = frame.shape[:2]
                scores = scorer.score_frame(landmarks, w, h, layout=engine.LANDMARKS)

            display = scale_to_fit(frame, DISPLAY_SIZE)
            # Draw text AFTER shrinking, so it stays readable
            # (text drawn on a 4K frame would shrink to a tiny size).
            if show_measurements and landmarks is not None:
                draw_measurements(display, landmarks, engine.LANDMARKS)
            draw_scores(display, scores)

            if is_file:
                timer_text = f"{format_time(frame_index / fps)} / {total_time}"
            else:
                timer_text = format_time(time.perf_counter() - start_time)
            draw_timer(display, timer_text)
            frame_index += 1

        cv2.imshow("GOATATrax - Pose Test", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and is_file:
            paused = not paused
        if key == ord("m"):
            show_measurements = not show_measurements

    engine.close()
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="GOATATrax pose tracker")
    parser.add_argument(
        "video",
        nargs="?",
        help="path to a video file; leave out to use the webcam",
    )
    args = parser.parse_args()
    run(args.video if args.video else 0)


if __name__ == "__main__":
    main()
