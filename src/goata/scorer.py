"""
GOATA biomechanics scorer.

Takes the pose landmarks found in ONE frame and scores the GOATA movement
checks for each leg:

    heel_away  - heel flick: heel lifted above the ankle
    iabh       - inside ankle bone high (the arch is not collapsing)
    bow_load   - shin leans with the knee outward of the ankle ( ) shape

Each check gets a score from 0 to 100 and a pass/fail. The three scores are
combined into a weighted composite per leg, and the two legs are averaged
into an overall score.

Works from the FRONT or the BACK: each frame, detect_view() works out which
way the athlete is facing, so "outward" always means away from the body.
Side-on views can't be scored reliably and are flagged as "side".

Works with either pose model (see src/pose/engines.py). Pass the model's
point layout as `layout`: MediaPipe has heels and toes, so all three checks
are scored. YOLO26 stops at the ankle, so checks that need a heel or toe
are skipped (score None) until it's trained on foot points.

Usage:
    from goata.scorer import score_frame, LANDMARKS_MEDIAPIPE
    result = score_frame(landmarks, w, h, layout=LANDMARKS_MEDIAPIPE)
    # landmarks: list of objects with .x and .y (0.0-1.0 fractions of the frame)

    # Override some settings (anything you leave out keeps its default):
    result = score_frame(landmarks, w, h, config={"bow_load": {"pass_score": 70}})
"""
import numpy as np

# ---------------------------------------------------------------------------
# Which landmark number is which body part, for each pose model.
# "left" and "right" mean the ATHLETE'S left and right, not the image's.
# ---------------------------------------------------------------------------
# MediaPipe Pose Landmarker (33 points, from its docs). "toe" = foot index.
LANDMARKS_MEDIAPIPE = {
    "left": {"hip": 23, "knee": 25, "ankle": 27, "heel": 29, "toe": 31},
    "right": {"hip": 24, "knee": 26, "ankle": 28, "heel": 30, "toe": 32},
}
# YOLO26-pose (17 COCO points). COCO has no heel or toe, so they're left out.
LANDMARKS_YOLO = {
    "left": {"hip": 11, "knee": 13, "ankle": 15},
    "right": {"hip": 12, "knee": 14, "ankle": 16},
}
# Used when no layout is passed in
LANDMARKS = LANDMARKS_MEDIAPIPE

# If the hips are closer together than this (as a fraction of leg length),
# the athlete is probably turned side-on to the camera and the left/right
# measurements stop meaning anything.
SIDE_VIEW_HIP_RATIO = 0.08

# Knee angle (hip-knee-ankle, in degrees) below which the leg counts as BENT.
# A straight leg is about 180. A bent leg is usually swinging through the air
# (not carrying weight), and from the front or back a bent leg always looks
# like a big bow, so bow_load skips it instead of giving a fake score.
BENT_KNEE_ANGLE = 160

# ---------------------------------------------------------------------------
# Settings. Every number here is a STARTING GUESS to be tuned on real clips.
#
# heel_away and iabh are divided by leg length (hip-to-ankle distance), so
# they mean the same thing whether the athlete is near the camera or far
# away. 0.04 means "4% of the athlete's leg length".
# bow_load is an ANGLE in degrees, which doesn't depend on size anyway.
# Its numbers were picked from GoataEX1.mp4: the "GOATA 10/10" stretch
# (13-15s) measured about +1.5 to +5.6 deg, the "too wide" stretch (8-12s)
# measured about -1 to -14 deg.
#
#   zero_at    - a measurement at or below this scores 0
#   full_at    - a measurement at or above this scores 100
#                (anything in between is scaled in a straight line)
#   pass_score - the score needed to pass
#   weight     - how much this check counts toward the composite
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "heel_away": {"zero_at": 0.00, "full_at": 0.08, "pass_score": 60, "weight": 0.25},
    "iabh": {"zero_at": 0.03, "full_at": 0.10, "pass_score": 60, "weight": 0.375},
    "bow_load": {"zero_at": -1.0, "full_at": 3.0, "pass_score": 60, "weight": 0.375},  # degrees
}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def calculate_angle(a, b, c):
    """Angle at point b (in degrees) formed by points a-b-c.

    Used for the knee angle (hip-knee-ankle): about 180 = straight leg.
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.clip(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc)), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def get_coords(landmarks, idx, w, h):
    """Turn one landmark's 0.0-1.0 position into pixel coordinates.

    We use pixels because normalized x and y have different scales when the
    frame isn't square. On a 1920x1080 frame, 0.1 in x is 192 px but 0.1 in
    y is only 108 px. Distances only make sense once both are in pixels.
    """
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)


def detect_view(landmarks, w, h, layout=None):
    """Work out which way the athlete faces, and which way is "outward" per leg.

    Trick: pose models label hips by the ATHLETE'S left/right.
      - From BEHIND, their left hip shows up on the image's left  (left x < right x).
      - From the FRONT, it's mirrored: their left hip is on image right.
    Either way, "outward" for a leg is simply "away from the other hip",
    so we don't need to know the view to get the direction right.

    Returns (view, outward) where view is "back", "front" or "side" and
    outward = {"left": -1 or +1, "right": -1 or +1} in image x.
    """
    layout = layout or LANDMARKS
    left_hip = np.array(get_coords(landmarks, layout["left"]["hip"], w, h))
    right_hip = np.array(get_coords(landmarks, layout["right"]["hip"], w, h))
    left_ankle = np.array(get_coords(landmarks, layout["left"]["ankle"], w, h))
    right_ankle = np.array(get_coords(landmarks, layout["right"]["ankle"], w, h))

    hip_gap_x = left_hip[0] - right_hip[0]
    left_is_outward_positive = 1 if hip_gap_x > 0 else -1
    outward = {"left": left_is_outward_positive, "right": -left_is_outward_positive}

    avg_leg = (np.linalg.norm(left_hip - left_ankle) + np.linalg.norm(right_hip - right_ankle)) / 2
    if abs(hip_gap_x) < SIDE_VIEW_HIP_RATIO * max(avg_leg, 1e-6):
        view = "side"
    else:
        view = "back" if hip_gap_x < 0 else "front"
    return view, outward


def to_score(value, zero_at, full_at):
    """Scale a measurement onto 0-100 in a straight line, clamped at both ends."""
    fraction = (value - zero_at) / (full_at - zero_at)
    return int(round(np.clip(fraction, 0.0, 1.0) * 100))


# ---------------------------------------------------------------------------
# The checks.
#
# Each one takes:
#   pts     - dict of this leg's points in pixels, e.g. pts["knee"] = (x, y)
#   outward - -1 or +1: which image-x direction points AWAY from the body
#             for this leg (from detect_view)
# and returns ONE number (bigger = better for every check, so they can all
# share to_score()), or None if this frame can't be judged.
# ---------------------------------------------------------------------------
def leg_length(pts):
    """Hip-to-ankle distance in pixels, used to make measurements size-independent."""
    return max(np.linalg.norm(np.array(pts["hip"]) - np.array(pts["ankle"])), 1e-6)


def measure_heel_away(pts, outward):
    """How high the heel is lifted above the ankle.
    
    During a heel flick, the heel kicks UP behind the body.
    ankle.y - heel.y: positive = heel is above ankle (good).
    In image coordinates, smaller y = higher on screen.
    """
    vertical_lift = pts["ankle"][1] - pts["heel"][1]
    return vertical_lift / leg_length(pts)


def measure_iabh(pts, outward):
    """How high the ankle sits above the toe (foot index).

    Image y grows DOWNWARD, so "ankle above toe" means ankle.y < toe.y,
    which is why we take toe - ankle. If the arch collapses, the ankle drops
    toward the toe's height and this number shrinks toward 0.
    """
    height = pts["toe"][1] - pts["ankle"][1]
    return height / leg_length(pts)


def knee_angle(pts):
    """Hip-knee-ankle angle in degrees. About 180 = straight leg."""
    return calculate_angle(pts["hip"], pts["knee"], pts["ankle"])


def shin_tilt(pts, outward):
    """How many degrees the shin leans with the knee OUTWARD of the ankle.

          knee ●            sideways = how far the knee sits outward of
               |\\                     the ankle (in pixels)
          down | \\  shin   down     = shin height (in pixels)
               |  \\
               |   ● ankle  tilt = angle between the shin and straight up
               sideways

    arctan2(sideways, down) turns those two lengths into that angle.
    Multiplying by outward makes "knee outward" positive on BOTH legs.
    """
    knee_x, knee_y = pts["knee"]
    ankle_x, ankle_y = pts["ankle"]
    sideways = (knee_x - ankle_x) * outward
    down = ankle_y - knee_y  # image y grows downward, so this is positive
    return float(np.degrees(np.arctan2(sideways, down)))


def measure_bow_load(pts, outward):
    """Bow load = shin tilt in degrees.

    The bow is the ( ) shape of the legs: feet narrow, knees outward of the
    ankles. The leg can still be STRAIGHT (knee right on the hip-ankle line)
    and bowed, because the bow is in how the whole shin leans, not a bend
    at the knee. So we measure the lean.

    Positive = knee outward of the ankle (bow loaded, good).
    Negative = knee inward of the ankle (stance too wide, or knee caving in).
    None     = leg is bent, probably swinging, so we don't judge it.
    """
    if knee_angle(pts) < BENT_KNEE_ANGLE:
        return None
    return shin_tilt(pts, outward)


# To add a new check: write a measure_ function above, add it here (with the
# points it needs), and add its settings to DEFAULT_CONFIG.
# A check is skipped if the pose model doesn't give us all its points.
CHECKS = {
    "heel_away": (measure_heel_away, ("ankle", "heel")),
    "iabh": (measure_iabh, ("ankle", "toe")),
    "bow_load": (measure_bow_load, ("hip", "knee", "ankle")),
}


def can_measure(check, pts):
    """True if pts has every point this check needs."""
    _, needed = CHECKS[check]
    return all(name in pts for name in needed)


# ---------------------------------------------------------------------------
# Putting it all together
# ---------------------------------------------------------------------------
def merge_config(overrides):
    """Start from DEFAULT_CONFIG and replace only the values you passed in."""
    config = {name: dict(settings) for name, settings in DEFAULT_CONFIG.items()}
    for name, settings in (overrides or {}).items():
        config.setdefault(name, {}).update(settings)
    return config


def leg_points(landmarks, side, w, h, layout=None):
    """This leg's points in pixels, e.g. {"hip": (x, y), "knee": (x, y), ...}."""
    layout = layout or LANDMARKS
    return {name: get_coords(landmarks, idx, w, h) for name, idx in layout[side].items()}


def score_leg(landmarks, side, outward, w, h, config, layout=None):
    """Run every check on one leg and add the weighted composite."""
    pts = leg_points(landmarks, side, w, h, layout)

    results = {}
    weighted_total = 0.0
    weight_sum = 0.0
    for name, (measure, _) in CHECKS.items():
        if not can_measure(name, pts):
            # The pose model can't see the points this check needs
            results[name] = {"score": None, "pass": None, "reason": "no foot pts"}
            continue
        value = measure(pts, outward)
        if value is None:
            # The check decided this frame can't be judged (e.g. leg bent)
            results[name] = {"score": None, "pass": None, "reason": "leg bent"}
            continue
        settings = config[name]
        score = to_score(value, settings["zero_at"], settings["full_at"])
        # bool() so we return a plain Python True/False, not a numpy bool
        results[name] = {"score": score, "pass": bool(score >= settings["pass_score"])}
        weighted_total += score * settings["weight"]
        weight_sum += settings["weight"]

    # Dividing by weight_sum means the weights don't have to add up to exactly 1.
    # It also means skipped checks don't drag the composite down.
    # If NOTHING could be scored on this leg, the composite is None.
    results["composite"] = int(round(weighted_total / weight_sum)) if weight_sum else None
    return results


def score_frame(landmarks, w, h, config=None, layout=None):
    """Score one frame.

    landmarks - one person's landmarks (objects with .x and .y, 0.0-1.0)
    w, h      - frame width and height in pixels
    config    - optional overrides for DEFAULT_CONFIG
    layout    - which landmark is which body part (LANDMARKS_MEDIAPIPE or
                LANDMARKS_YOLO); defaults to MediaPipe's

    Returns a dict like:
        {"left":  {"bow_load": {"score": 85, "pass": True},
                   "heel_away": {"score": None, "pass": None},   # skipped
                   ..., "composite": 72},
         "right": {...},
         "overall": 71,
         "view": "back"}      # "back", "front" or "side" (side = don't trust it)
    """
    config = merge_config(config)
    view, outward = detect_view(landmarks, w, h, layout)
    left = score_leg(landmarks, "left", outward["left"], w, h, config, layout)
    right = score_leg(landmarks, "right", outward["right"], w, h, config, layout)
    # Average the legs that could be scored (e.g. just the standing leg
    # mid-stride). None if neither leg could be scored this frame.
    scored = [leg["composite"] for leg in (left, right) if leg["composite"] is not None]
    return {
        "left": left,
        "right": right,
        "overall": int(round(sum(scored) / len(scored))) if scored else None,
        "view": view,
    }


# ---------------------------------------------------------------------------
# Quick self-test with made-up landmarks:  python src/goata/scorer.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pprint import pprint
    from types import SimpleNamespace

    # Back view of a standing athlete on a 1000x1000 frame, using YOLO's
    # 17-point numbering (so heel/IABH show as skipped).
    # Left leg is on image LEFT. Both knees bow outward.
    fake = [SimpleNamespace(x=0.5, y=0.5) for _ in range(17)]
    positions = {
        11: (0.45, 0.50), 12: (0.55, 0.50),  # hips
        13: (0.42, 0.70), 14: (0.58, 0.70),  # knees, bowed outward
        15: (0.44, 0.90), 16: (0.56, 0.90),  # ankles
    }
    for idx, (x, y) in positions.items():
        fake[idx] = SimpleNamespace(x=x, y=y)

    print("Good posture:")
    pprint(score_frame(fake, 1000, 1000, layout=LANDMARKS_YOLO), sort_dicts=False)

    # Now cave the LEFT knee inward (toward image right) and check it fails
    fake[13] = SimpleNamespace(x=0.47, y=0.70)
    print("\nLeft knee caving in:")
    pprint(score_frame(fake, 1000, 1000, layout=LANDMARKS_YOLO), sort_dicts=False)
