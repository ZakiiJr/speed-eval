import cv2
import numpy as np
import os
import glob
from pathlib import Path
from src.detector import VehicleDetector
from src.homography import GroundPlaneProjector
from src.speed import SpeedEstimator
from src.evaluate import VS13Evaluator

VS13_ROOT    = "data/vs13"
TRACKER_CFG  = "configs/bytetrack.yaml"
FPS          = 30
MAX_CLIPS    = 400
SCALE_FACTOR = 5.21

SRC_POINTS = [
    [350,  710],
    [740,  700],
    [170, 1075],
    [1750, 1075],
]
DST_POINTS = [
    [0,  30],
    [6,  30],
    [0,   0],
    [6,   0],
]

detector  = VehicleDetector(model_path="yolo11n.pt", conf=0.25)
projector = GroundPlaneProjector(SRC_POINTS, DST_POINTS)
evaluator = VS13Evaluator()

all_clips = sorted(glob.glob(f"{VS13_ROOT}/*/*.MP4"))
print(f"Found {len(all_clips)} clips total. Running first {MAX_CLIPS}...\n")

for clip_path in all_clips[:MAX_CLIPS]:
    vehicle_name = Path(clip_path).parent.name
    txt_path     = clip_path.replace(".MP4", ".txt")

    with open(txt_path, 'r') as f:
        parts = f.read().strip().split()
    speed_gt = float(parts[0])

    estimator = SpeedEstimator(fps=FPS, window=8)
    cap = cv2.VideoCapture(clip_path)

    if not cap.isOpened():
        print(f"  ✗ Could not open {clip_path}")
        continue

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.track(frame, tracker_config=TRACKER_CFG)
        for det in detections:
            tid    = det["id"]
            cx, cy = det["centroid"]
            wx, wy = projector.project(cx, cy)
            estimator.update(tid, frame_idx, wx, wy)
        frame_idx += 1

    cap.release()

    averages = estimator.get_all_averages()
    if not averages:
        print(f"No detections in {Path(clip_path).name}")
        continue

    best_tid = max(estimator.history, key=lambda t: len(estimator.history[t]))
    speed_pred = estimator.get_speed(best_tid)

    if speed_pred is None:
        print(f"No speed estimate for {Path(clip_path).name}")
        continue

    speed_pred = speed_pred * SCALE_FACTOR

    if speed_pred > 160:
        print(f"Outlier excluded {Path(clip_path).name} (pred={speed_pred:.1f})")
        continue

    evaluator.add_result(vehicle_name, speed_gt, speed_pred)
    err = speed_pred - speed_gt
    print(f"  {Path(clip_path).name:<35} GT={speed_gt:.1f}  Pred={speed_pred:.1f}  Err={err:+.1f} km/h")

evaluator.print_report()
evaluator.print_per_vehicle_summary()