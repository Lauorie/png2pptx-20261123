"""Path commands as polylines, and how far points lie from them."""

import numpy as np

from full_recovery import handoff, stroke_geometry
from full_recovery.stroke_geometry import distances, strokes


def test_move_and_line_commands_become_one_polyline_per_subpath() -> None:
    found = strokes([['M', 0, 0], ['L', 10, 0], ['L', 10, 5], ['M', 20, 20], ['L', 30, 20]])
    assert [line.tolist() for line in found] == [[[0, 0], [10, 0], [10, 5]], [[20, 20], [30, 20]]]


def test_a_curve_is_sampled_and_ends_on_its_last_control_point() -> None:
    (line,) = strokes([['M', 0, 0], ['C', 0, 10, 10, 10, 10, 0]], samples=5)
    assert len(line) == 5
    assert line[-1].tolist() == [10, 0]
    assert line[2].tolist() == [5, 7.5]  # the midpoint of this symmetric curve


def test_distance_is_measured_to_the_nearest_point_of_any_segment() -> None:
    lines = [np.array([[0.0, 0.0], [10.0, 0.0]])]
    points = np.array([[5.0, 3.0], [-4.0, 0.0], [12.0, 5.0]])
    assert np.allclose(distances(points, lines), [3.0, 4.0, np.hypot(2, 5)])


def test_distance_to_nothing_is_infinite() -> None:
    assert np.isinf(distances(np.array([[1.0, 1.0]]), [])).all()


def test_handoff_still_offers_both() -> None:
    assert handoff.strokes is stroke_geometry.strokes
    assert handoff.distances is stroke_geometry.distances
