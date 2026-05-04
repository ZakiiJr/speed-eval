from ultralytics import YOLO

VEHICLE_CLASSES = [2, 3, 5, 7]

class VehicleDetector:
    def __init__(self, model_path="yolo11n.pt", conf=0.3):
        self.model = YOLO(model_path)
        self.conf = conf

    def track(self, frame, tracker_config="configs/bytetrack.yaml"):
        results = self.model.track(
            frame,
            persist=True,
            classes=VEHICLE_CLASSES,
            conf=self.conf,
            tracker=tracker_config,
            verbose=False
        )
        detections = []
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids   = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            for box, tid, conf in zip(boxes, ids, confs):
                x1, y1, x2, y2 = box
                detections.append({
                    "id": tid,
                    "box": (x1, y1, x2, y2),
                    "centroid": ((x1 + x2) / 2, y2),
                    "conf": conf
                })
        return detections