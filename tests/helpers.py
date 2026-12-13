"""Small helpers: synthetic boxes/detections and a scripted YOLO stand-in."""

import numpy as np


class FakeBox:
    """Mimics one ``ultralytics`` box: ``conf``, ``cls`` and ``xyxy`` arrays."""

    def __init__(self, x1, y1, x2, y2, conf, cls_id):
        self.conf = np.array([conf], dtype=np.float32)
        self.cls = np.array([cls_id], dtype=np.float32)
        self.xyxy = np.array([[x1, y1, x2, y2]], dtype=np.float32)


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeYOLO:
    """Stand-in for ``ultralytics.YOLO``; returns ``FakeYOLO.script`` on each call."""

    script = []
    loaded_paths = []

    def __init__(self, model_path):
        FakeYOLO.loaded_paths.append(model_path)

    def __call__(self, frame, verbose=False):
        return [FakeResult(boxes) for boxes in FakeYOLO.script]


def box_at(cx, cy, w=40, h=80):
    """Axis-aligned box [x1, y1, x2, y2] (ints) whose bbox_center is (cx, cy)."""
    return [int(cx - w // 2), int(cy - h // 2), int(cx + w // 2), int(cy + h // 2)]


def det_at(cx, cy, w=40, h=80, conf=0.9, cls_id=0):
    """Detection row in the format the tracker consumes: [x1, y1, x2, y2, conf, cls]."""
    return box_at(cx, cy, w, h) + [conf, cls_id]
