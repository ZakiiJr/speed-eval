import numpy as np
from collections import defaultdict

class SpeedEstimator:
    def __init__(self, fps=30, window=15, min_speed=2, max_speed=150):
        self.fps = fps
        self.window = window
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.history = defaultdict(list)

    def update(self, tid, frame_idx, wx, wy):
        self.history[tid].append((frame_idx, wx, wy))

    def get_speed(self, tid):
        positions = self.history[tid]
        if len(positions) < 2:
            return None
        recent = positions[-self.window:]
        speeds = []
        for i in range(1, len(recent)):
            p1, p2 = recent[i-1], recent[i]
            dist_m = np.sqrt((p2[1]-p1[1])**2 + (p2[2]-p1[2])**2)
            time_s = (p2[0]-p1[0]) / self.fps
            if time_s <= 0:
                continue
            kmh = (dist_m / time_s) * 3.6
            if self.min_speed < kmh < self.max_speed:
                speeds.append(kmh)
        if not speeds:
            return None
        return float(np.median(speeds))

    def get_all_averages(self):
        summary = {}
        for tid in self.history:
            speed = self.get_speed(tid)
            if speed is not None:
                summary[tid] = speed
        return summary