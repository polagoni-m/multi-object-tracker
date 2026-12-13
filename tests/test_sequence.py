"""End-to-end tracking on synthetic sequences with known ground truth.

The detector is replaced by ground-truth boxes (optionally jittered and with
dropped frames), so these tests measure the association layer alone.
"""

import numpy as np
import pytest

from helpers import det_at
from src.tracker import MultiObjectTracker


def run_sequence(tracker, frames):
    """Feed frames of {gt_id: (cx, cy)} and return per-frame {gt_id: track_id}.

    Each detection is matched back to its ground-truth object by checking
    which track holds exactly that box after the update.
    """
    assignments = []
    for objects in frames:
        dets = {gt: det_at(cx, cy) for gt, (cx, cy) in objects.items()}
        tracker.update(list(dets.values()))
        frame_map = {}
        for gt, det in dets.items():
            owners = [t.track_id for t in tracker.tracks if t.bbox == det[:4] and t.missed == 0]
            assert len(owners) == 1, f"detection of object {gt} not owned by exactly one track"
            frame_map[gt] = owners[0]
        assignments.append(frame_map)
    return assignments


def id_switches(assignments):
    """Count changes of track id per ground-truth object across frames."""
    last, switches = {}, 0
    for frame in assignments:
        for gt, tid in frame.items():
            if gt in last and last[gt] != tid:
                switches += 1
            last[gt] = tid
    return switches


def three_object_scenario(jitter=0.0, seed=0):
    """A walks right, B walks left on a separate lane, C enters late and leaves.

    A is occluded (no detection) for frames 15-17.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(40):
        objs = {"A": (100 + 4 * k, 100), "B": (500 - 4 * k, 300)}
        if 10 <= k < 25:
            objs["C"] = (300, 500 + 2 * (k - 10))
        if 15 <= k <= 17:
            del objs["A"]
        if jitter:
            objs = {g: tuple(int(round(v + rng.normal(0, jitter))) for v in c) for g, c in objs.items()}
        frames.append(objs)
    return frames


@pytest.mark.parametrize("use_iou", [True, False])
@pytest.mark.parametrize("jitter", [0.0, 1.5])
def test_three_objects_with_occlusion_no_id_switches(use_iou, jitter):
    mot = MultiObjectTracker(max_missed=20, iou_threshold=0.3, distance_threshold=120, use_iou=use_iou)
    assignments = run_sequence(mot, three_object_scenario(jitter=jitter))

    assert id_switches(assignments) == 0
    # Exactly three identities were ever created: no fragmentation after the occlusion.
    assert mot.next_id == 3
    assert {gt: tid for gt, tid in assignments[-1].items()} == {"A": assignments[0]["A"], "B": assignments[0]["B"]}


def test_track_of_departed_object_is_deleted_after_max_missed():
    mot = MultiObjectTracker(max_missed=5, use_iou=False, distance_threshold=120)
    frames = three_object_scenario()
    run_sequence(mot, frames[:25])
    c_id = 2
    assert c_id in [t.track_id for t in mot.tracks]
    # C disappears at frame 25; it survives 5 misses and is removed on the 6th.
    for k, objs in enumerate(frames[25:31], start=1):
        mot.update([det_at(*c) for c in objs.values()])
        alive = c_id in [t.track_id for t in mot.tracks]
        assert alive == (k <= 5)


def test_crossing_objects_keep_ids_with_distance_matching():
    """Two objects cross paths 30 px apart vertically.

    With distance matching on Kalman-predicted centers, both identities survive
    the crossing.
    """
    frames = [{"A": (100 + 6 * k, 200), "B": (400 - 6 * k, 230)} for k in range(50)]
    mot = MultiObjectTracker(max_missed=20, distance_threshold=120, use_iou=False)
    assignments = run_sequence(mot, frames)
    assert id_switches(assignments) == 0
    assert mot.next_id == 2
