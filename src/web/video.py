"""
Video helpers: check an upload, and convert it to a browser-friendly MP4.

Why convert at all?
  - Phones often record HEVC (H.265) or .mov files, which many browsers
    can't play. H.264 in an .mp4 plays everywhere.
  - iPhones record at a VARIABLE frame rate (29.89 fps one second, 30.02
    the next). If we tracked the original file, our frame numbers would
    slowly drift away from what the browser shows, and the skeleton
    would slide off the body. Converting to a FIXED frame rate first,
    then tracking the converted file, means frame 412 in our results is
    exactly frame 412 in the browser.
"""
import subprocess

import cv2
import imageio_ffmpeg  # a pip package that ships its own copy of ffmpeg


def probe(path):
    """Read basic info about a video with OpenCV. Returns a dict."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("That file couldn't be opened as a video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {
        "fps": fps,
        "frame_count": frames,
        "duration": frames / fps,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def convert_to_mp4(src, dst, fps, max_side):
    """Convert any video to an H.264 MP4 at a fixed frame rate.

    src, dst - file paths
    fps      - the fixed frame rate to output (we round the original's)
    max_side - longest side in pixels; bigger videos are shrunk to fit
    """
    # Shrink so the longest side is at most max_side (never enlarge).
    # "-2" means "pick the size that keeps the shape, rounded to an even
    # number", which H.264 requires.
    scale = (f"scale='if(gt(iw,ih),min({max_side},iw),-2)'"
             f":'if(gt(iw,ih),-2,min({max_side},ih))'")

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",                      # overwrite dst if it exists
        "-i", str(src),
        "-vf", f"{scale},fps={fps}",   # resize, then force a fixed frame rate
        "-c:v", "libx264",         # H.264: plays in every browser
        "-preset", "veryfast",     # encode quickly; file is a bit bigger
        "-crf", "20",              # quality (lower = better, 18-23 is typical)
        # A "keyframe" is a full picture the browser can jump straight to;
        # frames in between are stored as changes from it. One every half
        # second makes scrubbing and stepping backwards feel instant
        # (the default is one every ~8 s). Costs a little file size.
        "-g", str(max(1, fps // 2)),
        "-pix_fmt", "yuv420p",     # the colour format browsers expect
        "-movflags", "+faststart", # put the index at the start so seeking works right away
        "-an",                     # drop audio (the player has no sound controls)
        str(dst),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        # ffmpeg prints its errors to stderr; the last few lines say what went wrong
        last_lines = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"Video conversion failed:\n{last_lines}")
