"""IoU and box-center helpers used by the association step."""

import pytest

from src.tracker import bbox_center, iou


def test_bbox_center_integer_midpoint():
    assert bbox_center([0, 0, 10, 20]) == (5, 10)
    # Centers are truncated to ints (they are used as pixel coordinates).
    assert bbox_center([0, 0, 5, 5]) == (2, 2)
    assert all(isinstance(v, int) for v in bbox_center([1.0, 2.0, 7.0, 9.0]))


def test_iou_identical_boxes_is_one():
    assert iou([10, 10, 50, 90], [10, 10, 50, 90]) == pytest.approx(1.0)


def test_iou_disjoint_and_touching_boxes_are_zero():
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    # Shared edge has zero area.
    assert iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0.0


def test_iou_half_shifted_box_hand_computed():
    # Intersection 5x10 = 50, union 100 + 100 - 50 = 150.
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_iou_contained_box():
    # Inner 2x2 box inside a 10x10 box: 4 / 100.
    assert iou([0, 0, 10, 10], [2, 2, 4, 4]) == pytest.approx(0.04)


def test_iou_is_symmetric():
    a, b = [3, 7, 40, 61], [12, 0, 55, 33]
    assert iou(a, b) == pytest.approx(iou(b, a))


def test_iou_degenerate_boxes_do_not_divide_by_zero():
    assert iou([5, 5, 5, 5], [5, 5, 5, 5]) == 0.0
    # Inverted box is treated as zero area.
    assert iou([10, 10, 0, 0], [0, 0, 10, 10]) == 0.0
