"""Quick setup check: python test.py"""
from importlib.metadata import version

import cv2
import imageio_ffmpeg
import mediapipe

import config

print("OpenCV version:", cv2.__version__)
print("MediaPipe version:", mediapipe.__version__)
print("Flask version:", version("flask"))
print("ffmpeg:", imageio_ffmpeg.get_ffmpeg_exe())
print("Pose engine (config.py):", config.POSE_ENGINE)
if config.POSE_ENGINE == "yolo":
    from ultralytics import YOLO
    YOLO("models/yolo26n-pose.pt")  # downloads the model if it isn't there yet
    print("YOLO26 pose model loaded")
print("All good - ready to run GOATATrax!")
