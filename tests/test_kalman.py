"""Kalman filter inside ``Track``: hand-computed values and a reference implementation.

Model: state [cx, cy, vx, vy], constant velocity with dt = 1 frame,
position-only measurements, Q = 0.03 I, R = 0.5 I, P0 = I.
"""

import numpy as np
import pytest

from helpers import box_at
from src.tracker import Track

F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
Q = 0.03 * np.eye(4)
R = 0.5 * np.eye(2)


class ReferenceKF:
    """Textbook linear Kalman filter in float64, independent of OpenCV."""

    def __init__(self, cx, cy):
        self.x = np.array([cx, cy, 0.0, 0.0])
        self.P = np.eye(4)

    def predict(self):
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:2]

    def update(self, z):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, dtype=float) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P


def test_new_track_initial_state():
    t = Track(7, box_at(120, 140))
    assert t.track_id == 7
    assert t.age == 0 and t.missed == 0
    assert t.predicted_center == (120, 140)
    assert t.history == [(120, 140)]
    np.testing.assert_allclose(t.kf.statePost.ravel(), [120, 140, 0, 0])


def test_matrices_match_documented_hyperparameters():
    t = Track(0, box_at(0, 0))
    np.testing.assert_allclose(t.kf.transitionMatrix, F)
    np.testing.assert_allclose(t.kf.measurementMatrix, H)
    np.testing.assert_allclose(t.kf.processNoiseCov, Q, rtol=1e-6)
    np.testing.assert_allclose(t.kf.measurementNoiseCov, R, rtol=1e-6)


def test_first_predict_with_zero_velocity_stays_put():
    t = Track(0, box_at(120, 140))
    assert t.predict() == (120, 140)
    # P_pred = F I F^T + Q  ->  x/vx block [[2.03, 1], [1, 1.03]]
    P = t.kf.errorCovPre
    assert P[0, 0] == pytest.approx(2.03, rel=1e-5)
    assert P[0, 2] == pytest.approx(1.0, rel=1e-5)
    assert P[2, 2] == pytest.approx(1.03, rel=1e-5)


def test_predict_update_hand_computed():
    """One predict + correct step worked out by hand.

    Innovation in x is 10 px. S = 2.03 + 0.5 = 2.53, gain K = [2.03, 1] / 2.53.
      x  = 120 + 10 * 2.03 / 2.53 = 128.0237
      vx = 10 / 2.53              = 3.9526
      P_xx = 2.03 - 2.03^2 / 2.53 = 0.40119
    Next predict: 128.0237 + 3.9526 = 131.976 -> truncated to 131.
    """
    t = Track(0, box_at(120, 140))
    t.predict()
    t.update(box_at(130, 140))

    x, y, vx, vy = t.kf.statePost.ravel()
    assert x == pytest.approx(120 + 10 * 2.03 / 2.53, abs=1e-3)
    assert vx == pytest.approx(10 / 2.53, abs=1e-3)
    assert y == pytest.approx(140, abs=1e-4)
    assert vy == pytest.approx(0, abs=1e-4)
    assert t.kf.errorCovPost[0, 0] == pytest.approx(2.03 - 2.03**2 / 2.53, rel=1e-4)

    assert t.predict() == (131, 140)


def test_matches_reference_filter_over_noisy_sequence():
    rng = np.random.default_rng(0)
    track = Track(0, box_at(200, 200))
    ref = ReferenceKF(200, 200)

    true = np.array([200.0, 200.0])
    vel = np.array([3.0, -2.0])
    for _ in range(25):
        true += vel
        cx, cy = (true + rng.normal(0, 2.0, 2)).round().astype(int)
        track.predict()
        ref.predict()
        track.update(box_at(cx, cy))
        ref.update([cx, cy])
        np.testing.assert_allclose(track.kf.statePost.ravel(), ref.x, atol=1e-2)
        np.testing.assert_allclose(track.kf.errorCovPost, ref.P, atol=1e-4)


def test_constant_velocity_is_learned():
    track = Track(0, box_at(100, 300))
    for k in range(1, 21):
        track.predict()
        track.update(box_at(100 + 5 * k, 300 - 2 * k))
    _, _, vx, vy = track.kf.statePost.ravel()
    assert vx == pytest.approx(5.0, abs=0.3)
    assert vy == pytest.approx(-2.0, abs=0.3)
    px, py = track.predict()
    assert abs(px - (100 + 5 * 21)) <= 2
    assert abs(py - (300 - 2 * 21)) <= 2


def test_predict_without_update_extrapolates_through_occlusion():
    track = Track(0, box_at(100, 100))
    for k in range(1, 16):
        track.predict()
        track.update(box_at(100 + 4 * k, 100))
    # Three frames with no detection: the prediction keeps moving at ~4 px/frame.
    preds = []
    for _ in range(3):
        preds.append(track.predict()[0])
        track.mark_missed()
    assert preds[0] < preds[1] < preds[2]
    assert abs(preds[2] - (100 + 4 * 18)) <= 3
    assert track.missed == 3


def test_history_is_capped_at_30_points():
    track = Track(0, box_at(0, 0))
    for k in range(1, 50):
        track.predict()
        track.update(box_at(k, 0))
    assert len(track.history) == 30
    assert track.history[-1] == (49, 0)
    assert track.age == 49 and track.missed == 0
