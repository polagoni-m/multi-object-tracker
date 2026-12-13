"""Cost matrix, Hungarian assignment, gating, and track birth/death."""

import numpy as np
import pytest

from helpers import box_at, det_at
from src.tracker import MultiObjectTracker


def ids(tracks):
    return sorted(t.track_id for t in tracks)


def center_of(tracker, track_id):
    (t,) = [t for t in tracker.tracks if t.track_id == track_id]
    return t.history[-1]


# --------------------------------------------------------------------------- cost matrix


def test_iou_cost_matrix_is_one_minus_iou():
    mot = MultiObjectTracker(use_iou=True)
    mot.update([det_at(100, 100), det_at(400, 100)])
    cost = mot._compute_cost_matrix([det_at(100, 100), det_at(120, 100), det_at(400, 300)])
    assert cost.shape == (2, 3)
    assert cost[0, 0] == pytest.approx(0.0)
    # 40x80 boxes shifted 20 px: inter 20*80, union 2*3200 - 1600 -> IoU 1/3
    assert cost[0, 1] == pytest.approx(1 - 1 / 3, abs=1e-6)
    assert cost[0, 2] == pytest.approx(1.0)
    assert cost[1, 0] == pytest.approx(1.0)


def test_distance_cost_uses_kalman_predicted_center():
    mot = MultiObjectTracker(use_iou=False)
    mot.update([det_at(100, 100)])
    mot.tracks[0].predicted_center = (110, 100)  # pretend the filter predicted motion
    cost = mot._compute_cost_matrix([det_at(110, 100), det_at(100, 130)])
    assert cost[0, 0] == pytest.approx(0.0)
    assert cost[0, 1] == pytest.approx(np.hypot(10, 30))


# --------------------------------------------------------------------------- assignment


@pytest.mark.parametrize("use_iou", [True, False])
def test_ids_follow_objects_when_detection_order_changes(use_iou):
    mot = MultiObjectTracker(use_iou=use_iou)
    mot.update([det_at(100, 100), det_at(400, 100)])
    first = {center_of(mot, i): i for i in ids(mot.tracks)}

    mot.update([det_at(404, 100), det_at(104, 100)])  # reversed order, small motion
    assert ids(mot.tracks) == [0, 1]
    assert center_of(mot, first[(100, 100)]) == (104, 100)
    assert center_of(mot, first[(400, 100)]) == (404, 100)


def test_hungarian_beats_greedy_nearest_neighbour():
    """Tracks at x=100 and x=110, detections at x=106 and x=116.

    Greedy (cheapest pair first) takes 110->106 (cost 4) and then 100->116
    (cost 16), total 20. The optimal assignment is 100->106 and 110->116,
    total 12. The tracker must pick the optimal one.
    """
    mot = MultiObjectTracker(use_iou=False, distance_threshold=120)
    mot.update([det_at(100, 200), det_at(110, 200)])
    id_a = [t.track_id for t in mot.tracks if t.history[-1] == (100, 200)][0]
    id_b = [t.track_id for t in mot.tracks if t.history[-1] == (110, 200)][0]

    mot.update([det_at(116, 200), det_at(106, 200)])
    assert center_of(mot, id_a) == (106, 200)
    assert center_of(mot, id_b) == (116, 200)


def test_more_detections_than_tracks_spawns_extra():
    mot = MultiObjectTracker(use_iou=True)
    mot.update([det_at(100, 100)])
    mot.update([det_at(102, 100), det_at(500, 300), det_at(800, 300)])
    assert ids(mot.tracks) == [0, 1, 2]
    assert center_of(mot, 0) == (102, 100)


def test_more_tracks_than_detections_marks_rest_missed():
    mot = MultiObjectTracker(use_iou=True)
    mot.update([det_at(100, 100), det_at(500, 100)])
    mot.update([det_at(502, 100)])
    missed = {t.track_id: t.missed for t in mot.tracks}
    assert missed == {0: 1, 1: 0}


# --------------------------------------------------------------------------- gating


def test_iou_gate_rejects_low_overlap_and_spawns_new_track():
    mot = MultiObjectTracker(use_iou=True, iou_threshold=0.3)
    mot.update([det_at(100, 100)])
    # Shift 30 px on a 40 px wide box: IoU = 10/70 ~ 0.14 < 0.3
    mot.update([det_at(130, 100)])
    assert ids(mot.tracks) == [0, 1]
    by_id = {t.track_id: t for t in mot.tracks}
    assert by_id[0].missed == 1
    assert by_id[1].history == [(130, 100)]


def test_distance_gate_rejects_far_detection():
    mot = MultiObjectTracker(use_iou=False, distance_threshold=80)
    mot.update([det_at(100, 100)])
    mot.update([det_at(100, 181)])  # 81 px away
    assert ids(mot.tracks) == [0, 1]
    mot2 = MultiObjectTracker(use_iou=False, distance_threshold=80)
    mot2.update([det_at(100, 100)])
    mot2.update([det_at(100, 179)])  # 79 px away: matched
    assert ids(mot2.tracks) == [0]


# --------------------------------------------------------------------------- lifecycle


def test_first_frame_creates_one_track_per_detection():
    mot = MultiObjectTracker()
    tracks = mot.update([det_at(100, 100), det_at(300, 100), det_at(500, 100)])
    assert ids(tracks) == [0, 1, 2]
    assert mot.next_id == 3


def test_empty_frames_with_no_tracks_are_a_noop():
    mot = MultiObjectTracker()
    assert mot.update([]) == []
    assert mot.next_id == 0


@pytest.mark.parametrize("max_missed", [1, 3, 20])
def test_track_survives_max_missed_frames_and_is_deleted_after(max_missed):
    """A track is kept while ``missed <= max_missed`` and dropped on the next miss."""
    mot = MultiObjectTracker(max_missed=max_missed)
    mot.update([det_at(100, 100)])
    for k in range(1, max_missed + 1):
        mot.update([])
        assert ids(mot.tracks) == [0], f"deleted too early at miss {k}"
        assert mot.tracks[0].missed == k
    mot.update([])
    assert mot.tracks == []


def test_missed_counter_resets_on_reacquisition():
    mot = MultiObjectTracker(max_missed=5, use_iou=True)
    mot.update([det_at(100, 100)])
    mot.update([])
    mot.update([])
    assert mot.tracks[0].missed == 2
    mot.update([det_at(101, 100)])
    assert mot.tracks[0].missed == 0
    assert ids(mot.tracks) == [0]


def test_ids_are_never_reused():
    mot = MultiObjectTracker(max_missed=0)
    mot.update([det_at(100, 100)])
    mot.update([])  # track 0 deleted
    assert mot.tracks == []
    mot.update([det_at(100, 100)])
    assert ids(mot.tracks) == [1]


def test_detection_extra_fields_are_ignored_for_bbox():
    mot = MultiObjectTracker()
    mot.update([box_at(100, 100) + [0.42, 0]])
    assert mot.tracks[0].bbox == box_at(100, 100)
