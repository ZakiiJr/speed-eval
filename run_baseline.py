import cv2
import numpy as np
import glob
from pathlib import Path
from collections import defaultdict
from src.detector import VehicleDetector
from src.evaluate import VS13Evaluator

VS13_ROOT   = "data/vs13"
TRACKER_CFG = "configs/bytetrack.yaml"
FPS         = 30
MAX_CLIPS   = 400

PIXEL_SCALE = 0.05

detector  = VehicleDetector(model_path="yolo11n.pt", conf=0.25)
evaluator = VS13Evaluator()

all_clips = sorted(glob.glob(f"{VS13_ROOT}/*/*.MP4"))
print(f"Found {len(all_clips)} clips. Running baseline on {MAX_CLIPS}...\n")

for clip_path in all_clips[:MAX_CLIPS]:
    vehicle_name = Path(clip_path).parent.name
    txt_path     = clip_path.replace(".MP4", ".txt")

    with open(txt_path, 'r') as f:
        parts = f.read().strip().split()
    speed_gt = float(parts[0])

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        continue

    history = defaultdict(list)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.track(frame, tracker_config=TRACKER_CFG)
        for det in detections:
            tid    = det["id"]
            cx, cy = det["centroid"]
            history[tid].append((frame_idx, cx, cy))
        frame_idx += 1
    cap.release()

    if not history:
        continue

    best_tid = max(history, key=lambda t: len(history[t]))
    positions = history[best_tid]

    if len(positions) < 2:
        continue

    recent = positions[-10:]
    speeds = []
    for i in range(1, len(recent)):
        p1, p2 = recent[i-1], recent[i]
        dist_px = np.sqrt((p2[1]-p1[1])**2 + (p2[2]-p1[2])**2)
        time_s  = (p2[0]-p1[0]) / FPS
        if time_s <= 0:
            continue
        kmh = (dist_px * PIXEL_SCALE / time_s) * 3.6
        if 2 < kmh < 300:
            speeds.append(kmh)

    if not speeds:
        continue

    speed_pred = float(np.median(speeds))

    if speed_pred > 160:
        continue

    evaluator.add_result(vehicle_name, speed_gt, speed_pred)
    err = speed_pred - speed_gt
    print(f"  {Path(clip_path).name:<35} GT={speed_gt:.1f}  Pred={speed_pred:.1f}  Err={err:+.1f} km/h")

evaluator.print_report()
evaluator.print_per_vehicle_summary()