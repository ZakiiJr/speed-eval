import cv2
import numpy as np
import os
import re
from pathlib import Path
from collections import defaultdict

class VS13Evaluator:
    def __init__(self):
        self.results = []

    def load_annotation(self, txt_path):
        with open(txt_path, 'r') as f:
            parts = f.read().strip().split()
        speed_gt = float(parts[0])
        pass_by  = float(parts[1])
        return speed_gt, pass_by

    def speed_from_filename(self, filepath):
        name = Path(filepath).stem
        match = re.search(r'_(\d+)$', name)
        if match:
            return float(match.group(1))
        return None

    def add_result(self, vehicle_name, speed_gt, speed_pred):
        error = speed_pred - speed_gt
        self.results.append({
            "vehicle": vehicle_name,
            "gt":      speed_gt,
            "pred":    speed_pred,
            "error":   error,
            "abs_error": abs(error)
        })

    def compute_metrics(self):
        if not self.results:
            return None
        errors     = np.array([r["error"]     for r in self.results])
        abs_errors = np.array([r["abs_error"] for r in self.results])
        return {
            "n":    len(self.results),
            "MAE":  round(float(np.mean(abs_errors)), 2),
            "RMSE": round(float(np.sqrt(np.mean(errors**2))), 2),
            "ME":   round(float(np.mean(errors)), 2),
            "std":  round(float(np.std(errors)), 2),
        }

    def print_report(self):
        metrics = self.compute_metrics()
        if not metrics:
            print("No results yet.")
            return metrics
        print("\n── VS13 Evaluation Report ──")
        print(f"  Clips evaluated : {metrics['n']}")
        print(f"  MAE             : {metrics['MAE']:.2f} km/h")
        print(f"  RMSE            : {metrics['RMSE']:.2f} km/h")
        print(f"  Mean Error      : {metrics['ME']:.2f} km/h  (+ = overestimate)")
        print(f"  Std Dev         : {metrics['std']:.2f} km/h")
        return metrics

    def print_per_vehicle_summary(self):
        by_vehicle = defaultdict(list)
        for r in self.results:
            by_vehicle[r["vehicle"]].append(r["abs_error"])
        print("\n── Per-Vehicle MAE ──")
        for veh, errs in sorted(by_vehicle.items()):
            print(f"  {veh:<25}: MAE={np.mean(errs):.2f} km/h  (n={len(errs)})")