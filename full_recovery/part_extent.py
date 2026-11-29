"""What a part's bounding box spans on the page.

A stroke that runs exactly along one axis has a bounding box of zero width or
height. As a polygon that box is empty, and no region covers an empty polygon,
so such a stroke was never "inside" anything. Its extent is a line.
"""

from typing import Sequence

from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry


def part_extent(bbox: Sequence[float]) -> BaseGeometry:
    """The geometry a bounding box [x0, y0, x1, y1] spans: a box, a line, or a point.

    Args:
        bbox: Left, top, right and bottom of the part in source coordinates.

    Returns:
        A polygon when the box has area, otherwise the line or point it collapses to.
    """
    left, top, right, bottom = bbox[:4]
    if left == right and top == bottom:
        return Point(left, top)
    if left == right or top == bottom:
        return LineString([(left, top), (right, bottom)])
    return box(left, top, right, bottom)
