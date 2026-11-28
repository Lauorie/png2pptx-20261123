"""A part's extent is what its bounding box spans, which for a straight stroke is a line."""

from shapely.geometry import box

from full_recovery.part_extent import part_extent

REGION = box(10, 10, 105, 90)


def test_a_horizontal_stroke_inside_a_region_is_covered_by_it() -> None:
    assert REGION.covers(part_extent([15, 25, 100, 25]))


def test_a_vertical_stroke_inside_a_region_is_covered_by_it() -> None:
    assert REGION.covers(part_extent([40, 20, 40, 80]))


def test_a_stroke_that_leaves_the_region_is_not_covered() -> None:
    assert not REGION.covers(part_extent([15, 25, 200, 25]))
    assert not REGION.covers(part_extent([5, 5, 5, 5]))


def test_a_single_point_inside_a_region_is_covered() -> None:
    assert REGION.covers(part_extent([50, 50, 50, 50]))


def test_an_ordinary_box_keeps_its_area() -> None:
    extent = part_extent([20, 30, 60, 50])
    assert extent.equals(box(20, 30, 60, 50)) and REGION.covers(extent)
    assert not REGION.covers(part_extent([0, 30, 60, 50]))
