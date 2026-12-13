# Multi-Object Tracker — Real-Time Tracking with Custom Data Association

[![CI](https://github.com/polagoni-m/multi-object-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/multi-object-tracker/actions/workflows/ci.yml)

> A from-scratch real-time multi-object tracking system: YOLOv8 detection + OpenCV Kalman filter (`cv2.KalmanFilter`) with a hand-set constant-velocity model + Hungarian algorithm assignment. No off-the-shelf trackers. **Throughput: 5.9 – 8.9 FPS on CPU.**

**Course:** CS 5330 — Pattern Recognition & Computer Vision (Spring 2026, Northeastern University)
**Authors:** Mayank Goud Polagoni · Kushwanth Vellanki

---

## What this project does

A complete tracking-by-detection pipeline running in real time on a webcam feed:

1. **Detect** people in the current frame using YOLOv8n
2. **Predict** where existing tracks should be using a Kalman Filter
3. **Associate** detections to tracks using the Hungarian algorithm with either IoU or Euclidean distance cost
4. **Update** matched tracks, create new tracks for unmatched detections, delete tracks that have been missing for too long
5. **Visualize** ID-stable bounding boxes, motion trajectories, and Kalman predictions overlaid on the live video

The instructor required an "original contribution" — so instead of using SORT or DeepSORT, we wrote the entire data association layer ourselves, and set up the constant-velocity motion model (state, transition, measurement and noise matrices) for OpenCV's `cv2.KalmanFilter`.

---

## Architecture

```
                ┌──────────────────────────────────────────────────┐
                │              Live Webcam Frame                    │
                └────────────────────┬─────────────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────────────┐
                │  YOLOv8n Detector  (detector.py)                 │
                │  → person bounding boxes (x1, y1, x2, y2, conf)  │
                └────────────────────┬─────────────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────────────┐
                │  Multi-Object Tracker  (tracker.py)              │
                │                                                  │
                │   1. Kalman predict() for each existing track    │
                │   2. Build cost matrix (IoU or L2 distance)      │
                │   3. Hungarian assignment                        │
                │   4. Kalman update() for matched detections      │
                │   5. Spawn new tracks / delete stale tracks      │
                └────────────────────┬─────────────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────────────┐
                │  Visualizer  (visualizer.py)                     │
                │  → boxes, IDs, trajectories, Kalman predictions  │
                └──────────────────────────────────────────────────┘
```

---

## Highlights

| Metric | Value |
|---|---|
| FPS (1 person) | **5.90 – 8.85** (mean ~7.5) |
| FPS (2 persons) | 6.14 – 7.57 (mean ~6.8) |
| Detector | YOLOv8n (nano variant for speed) |
| Cost functions supported | IoU **and** Euclidean distance |
| Built-from-scratch components | Hungarian-based association, track lifecycle, constant-velocity model for `cv2.KalmanFilter` |
| External tracker libraries used | **None** — no SORT, no DeepSORT |

---

## Repository layout

```
multi-object-tracker/
├── src/
│   ├── main.py            # Entry point — webcam capture + pipeline orchestration
│   ├── detector.py        # YOLOv8n detection wrapper, person filtering
│   ├── tracker.py         # Track class (Kalman) + MultiObjectTracker class (Hungarian)
│   └── visualizer.py      # Bbox, ID, trajectory, and prediction rendering
└── report/
    ├── Final_Project_Report.pdf
    └── Final_Project_Presentation.pdf
```

---

## Running the code

### Prerequisites

```bash
pip install ultralytics opencv-python numpy scipy
```

YOLOv8n weights are downloaded automatically by `ultralytics` on first run.

### Run the tracker

```bash
python -m src.main    # run from the repository root
```

Needs a webcam (device 0). A window appears with live tracking overlay. Press **`q`** to quit.

### Switch matching strategy

In `main.py`:

```python
tracker = MultiObjectTracker(..., use_iou=False)   # Euclidean distance-based matching (used in main.py)
tracker = MultiObjectTracker(..., use_iou=True)    # IoU-based matching
```

---

## Key hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| YOLO model | `yolov8n.pt` | Nano variant — best speed/accuracy tradeoff |
| Confidence threshold | 0.3 | Minimum YOLO detection confidence |
| Class filter | `[0]` | Person class only |
| `max_missed` | 20 frames | Track deleted after this many missed detections |
| IoU threshold | 0.3 | Minimum IoU for valid match |
| Distance threshold | 120 px | Maximum L2 distance for valid match |
| Kalman process noise | 0.03 | Motion model uncertainty |
| Kalman measurement noise | 0.5 | Detection measurement uncertainty |
| Trajectory history | 30 frames | Number of past centers stored per track |

---

## Experiments

| # | Experiment | Result |
|---|---|---|
| 1 | Single vs. multiple objects | IDs stable for 1 and 2 persons; no swap |
| 2 | Slow vs. fast motion | Kalman adapts well to both regimes |
| 3 | IoU vs. distance matching | Both work; IoU is marginally faster |
| 4 | Occlusion handling | Partial occlusion preserves ID; full exit + re-entry assigns new ID |
| 5 | Real-time FPS analysis | 5.9 – 8.9 FPS on CPU |

See `report/Final_Project_Report.pdf` for details.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest            # run from the repository root
```

The suite runs on CPU in a few seconds and needs no webcam or YOLO weights: the
detector is exercised through a scripted stand-in for `ultralytics`, so the
tests cover this repo's code downstream of the detector.

- `tests/test_geometry.py`: IoU and box centers (hand-computed overlaps, degenerate boxes)
- `tests/test_kalman.py`: the constant-velocity Kalman filter against hand-computed predict/update values and an independent NumPy reference filter
- `tests/test_association.py`: cost matrices, Hungarian assignment (including a case where greedy matching is wrong), IoU and distance gating, and track birth/deletion
- `tests/test_sequence.py`: synthetic multi-object sequences with known ground truth (occlusion, late entry and exit, crossing paths) checked for zero ID switches
- `tests/test_pipeline.py`: detector post-processing, drawing, and the main detect → track → draw loop with a fake camera

CI (GitHub Actions) runs `ruff` (error-level rules only) and `pytest` on Python 3.10 and 3.12.

---

## Limitations

- **No appearance-based re-identification.** Objects that fully exit the frame and return are assigned new IDs. This is by design — a re-ID module was out of scope.
- **CPU-only inference.** YOLOv8n is small enough that GPU isn't needed; on a CPU, throughput is bounded by detection time.
- **Person class only.** Easy to extend by changing the `class_ids` filter in `detector.py`.

---

## Author

**Mayank Goud Polagoni**
M.S. Robotics, Northeastern University
[mayankpolagoni.space](https://mayankpolagoni.space) · [linkedin.com/in/mayank-goud](https://linkedin.com/in/mayank-goud) · polagoni.m@northeastern.edu

Co-author: **Kushwanth Vellanki** (vellanki.ku@northeastern.edu)
