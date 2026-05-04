import cv2
import numpy as np

class GroundPlaneProjector:
    def __init__(self, src_points, dst_points_meters):
        self.H, _ = cv2.findHomography(
            np.float32(src_points),
            np.float32(dst_points_meters)
        )

    def project(self, px, py):
        pt = np.array([[[px, py]]], dtype=np.float32)
        world = cv2.perspectiveTransform(pt, self.H)
        return float(world[0][0][0]), float(world[0][0][1])

    def project_many(self, points):
        pts = np.array([[p] for p in points], dtype=np.float32)
        world = cv2.perspectiveTransform(pts, self.H)
        return [(float(w[0][0]), float(w[0][1])) for w in world]