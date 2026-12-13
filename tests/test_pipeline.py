"""Detector post-processing, drawing, and the main loop, all without model weights.

``ultralytics.YOLO`` is replaced by a scripted fake (see conftest.py), so the
tests check this repo's code around the detector, not YOLO itself.
"""

import importlib
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from helpers import FakeBox, det_at
from src.tracker import MultiObjectTracker
from src.visualizer import draw_detections, draw_tracks

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- detector


def test_detector_filters_by_confidence_and_class(detector_module, fake_ultralytics):
    fake_ultralytics.script = [
        [
            FakeBox(10.7, 20.2, 50.9, 120.5, 0.91, 0),  # person, kept
            FakeBox(0, 0, 5, 5, 0.29, 0),  # below threshold
            FakeBox(200, 200, 260, 330, 0.80, 2),  # car, filtered by class
            FakeBox(300, 40, 340, 140, 0.30, 0),  # exactly at threshold, kept
        ]
    ]
    det = detector_module.YOLODetector(model_path="w.pt", class_ids=[0], conf_thresh=0.3)
    out = det.detect(np.zeros((480, 640, 3), np.uint8))

    assert fake_ultralytics.loaded_paths == ["w.pt"]
    assert [d[:4] for d in out] == [[10, 20, 50, 120], [300, 40, 340, 140]]
    assert all(isinstance(v, int) for d in out for v in d[:4])
    assert out[0][4] == pytest.approx(0.91, abs=1e-6)
    assert [d[5] for d in out] == [0, 0]


def test_detector_without_class_filter_keeps_all_classes(detector_module, fake_ultralytics):
    fake_ultralytics.script = [[FakeBox(0, 0, 10, 10, 0.9, 0), FakeBox(0, 0, 10, 10, 0.9, 5)]]
    det = detector_module.YOLODetector(class_ids=None, conf_thresh=0.4)
    assert [d[5] for d in det.detect(None)] == [0, 5]


def test_detector_handles_result_without_boxes(detector_module, fake_ultralytics):
    fake_ultralytics.script = [None, [FakeBox(0, 0, 10, 10, 0.9, 0)]]
    det = detector_module.YOLODetector()
    assert len(det.detect(None)) == 1


# --------------------------------------------------------------------------- visualizer


def test_draw_tracks_paints_box_trajectory_and_prediction():
    mot = MultiObjectTracker(use_iou=False)
    for k in range(5):
        mot.update([det_at(100 + 10 * k, 200)])
    frame = np.zeros((400, 400, 3), np.uint8)
    out = draw_tracks(frame, mot.tracks)

    x1, y1, _, _ = mot.tracks[0].bbox
    assert tuple(out[y1 + 10, x1]) == (255, 0, 0)  # blue box edge (BGR)
    px, py = mot.tracks[0].predicted_center
    assert tuple(out[py, px]) == (0, 0, 255)  # red prediction dot
    assert out[:, :, 1].max() == 255  # yellow trajectory has a green channel


def test_draw_detections_with_class_names():
    frame = np.zeros((200, 200, 3), np.uint8)
    out = draw_detections(frame, [[20, 30, 80, 150, 0.9, 0]], class_names={0: "person"})
    assert tuple(out[30, 50]) == (0, 255, 0)


# --------------------------------------------------------------------------- main loop


class FakeCapture:
    def __init__(self, n_frames):
        self.n = n_frames
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.n == 0:
            return False, None
        self.n -= 1
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


def test_main_runs_detect_track_draw_loop_headless(fake_ultralytics, monkeypatch):
    fake_ultralytics.script = [[FakeBox(100, 100, 140, 180, 0.9, 0)]]
    main_mod = importlib.import_module("src.main")

    cap = FakeCapture(n_frames=4)
    shown = []
    monkeypatch.setattr(main_mod.cv2, "VideoCapture", lambda idx: cap)
    monkeypatch.setattr(main_mod.cv2, "imshow", lambda name, frame: shown.append(frame.copy()))
    monkeypatch.setattr(main_mod.cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(main_mod.cv2, "destroyAllWindows", lambda: None)

    main_mod.main()

    assert len(shown) == 4
    assert cap.released
    # The tracked box is drawn in blue on every displayed frame.
    assert all(tuple(f[120, 100]) == (255, 0, 0) for f in shown)


@pytest.mark.xfail(
    reason=(
        "README says `cd src && python main.py`, but main.py imports `src.detector`, "
        "which only resolves from the repository root (`python -m src.main`)."
    ),
    strict=True,
)
def test_readme_run_command_imports_from_src_dir():
    code = (
        "import sys, types; m = types.ModuleType('ultralytics'); m.YOLO = object; "
        "sys.modules['ultralytics'] = m; import main"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO / "src", capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr


def test_main_imports_from_repo_root():
    code = (
        "import sys, types; m = types.ModuleType('ultralytics'); m.YOLO = object; "
        "sys.modules['ultralytics'] = m; import src.main"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


def test_cv2_kalman_available():
    # Guards against an OpenCV build without the video module.
    assert hasattr(cv2, "KalmanFilter")
