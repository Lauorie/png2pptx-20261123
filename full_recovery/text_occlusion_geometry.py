"""Regions and strokes of the native parts a label may lie over."""

from typing import Any, Dict, List, Tuple

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, LineString, box
from shapely.ops import unary_union
from .handoff import strokes, arrow_strokes


def region(row):
    if row.get('background_box_px') is not None:
        return box(*row['background_box_px'])
    x, y, w, h = row['frame_px']
    return affinity.rotate(box(x, y, x + w, y + h), row.get('rotation_deg', 0), origin=(x + w / 2, y + h / 2))


def part_strokes(part: Dict[str, Any]) -> List[Any]:
    """Use the same surviving border segments as the native composition."""
    paths = strokes(part.get('commands', []), 64)
    suppressed = set(part.get('_composition_suppressed_segments', ()))
    if not suppressed:
        return paths
    commands = part.get('commands', [])
    if len(paths) != 1 or not commands or commands[-1] != ['Z'] or any(c[0] not in ('M', 'L', 'Z') for c in commands):
        raise ValueError('Segment ownership requires one linear closed contour')
    vertices = np.asarray([c[1:3] for c in commands if c[0] in ('M', 'L')], float)
    if len(vertices) > 1 and np.linalg.norm(vertices[0] - vertices[-1]) < 1e-5:
        vertices = vertices[:-1]
    return [vertices[[i, (i + 1) % len(vertices)]] for i in range(len(vertices)) if i not in suppressed]


def part_geometry(part: Dict[str, Any]) -> Tuple[Any, ...]:
    paths = strokes(part.get('commands', []), 64)
    lines = unary_union([LineString(p) for p in part_strokes(part) if len(p) > 1])
    closed = part.get('commands', [])[-1:] == [['Z']]
    poly = Polygon(paths[-1]) if closed and paths and len(paths[-1]) >= 4 else None
    return lines, poly if poly is not None and poly.is_valid else None


def frame_candidates(row: Dict[str, Any], scene: Dict[str, Any], styles: Dict[str, Any]) -> List[Any]:
    mask = region(row)
    result = []
    for key, part in scene['parts'].items():
        if part.get('status') != 'ok' or part.get('commands', [])[-1:] != [['Z']]:
            continue
        style = styles.get(key, {})
        if not style.get('stroke'):
            continue
        if len(strokes(part['commands'])) != 1:
            continue
        line, poly = part_geometry(part)
        if poly is None or mask.covers(poly):
            continue
        # Real boundary crossing, not text merely inside or adjacent to a panel.
        if line.intersection(mask).length > 1 and mask.intersection(poly).area > 1 and mask.difference(poly).area > 1:
            result.append(key)
    return result


def arrow_region(row):
    if row.get('kind') == 'block_arrow':
        polygons = [Polygon(p) for p in row.get('contours', []) if len(p) >= 3]
        # An older recovered filled contour can self-intersect. Only this
        # protective mask is conservatively enlarged; native arrow geometry
        # and its source artifact are never repaired or rewritten here.
        return unary_union([p if p.is_valid else p.convex_hull for p in polygons])
    lines = arrow_strokes(row)
    width = max(1.0, row.get('style', {}).get('width_px') or 1.0)
    protected = [LineString(p).buffer(width / 2 + 1) for p in lines if len(p) > 1]
    # Include the full native head envelope, not just the shaft endpoint.
    for i, end in enumerate(('start', 'end')):
        head = row.get('heads', ['none', 'none'])[i]
        style_head = row.get('style', {}).get(end)
        if head not in (None, 'none') or style_head:
            h = style_head if isinstance(style_head, dict) else {}
            factor = 6 if 'lg' in (h.get('width'), h.get('length')) else 4
            from shapely.geometry import Point

            protected.append(Point(row[end]).buffer(factor * width + 2))
    return unary_union(protected)


def stroke_candidates(
    row: Dict[str, Any], scene: Dict[str, Any], styles: Dict[str, Any], arrows: List[Any]
) -> Tuple[Any, ...]:
    """Nominate actual intersecting shafts as well as closed frame borders."""
    mask = region(row)
    shape_keys = []
    arrow_ids = []
    for key, part in scene['parts'].items():
        cs = part.get('commands', [])
        style = styles.get(key, {})
        if part.get('status') != 'ok' or not style.get('stroke') or not cs or cs[-1][0] == 'Z':
            continue
        line, _ = part_geometry(part)
        if line.intersection(mask).length > 1 and line.difference(mask).length > 2:
            shape_keys.append(key)
    for arrow in arrows:
        if arrow.get('kind') == 'block_arrow':
            continue
        line = unary_union([LineString(p) for p in arrow_strokes(arrow) if len(p) > 1])
        if line.intersection(mask).length > 1 and line.difference(mask).length > 2:
            arrow_ids.append(arrow['id'])
    return shape_keys, arrow_ids


def head_region(row):
    from shapely.geometry import Point

    width = max(1.0, row.get('style', {}).get('width_px') or 1.0)
    heads = []
    for i, end in enumerate(('start', 'end')):
        native = row.get('style', {}).get(end) or {}
        kind = native.get('type') if isinstance(native, dict) else native
        kind = kind or (row.get('heads') or ['none', 'none'])[i]
        if kind not in (None, 'none'):
            large = isinstance(native, dict) and 'lg' in (native.get('width'), native.get('length'))
            heads.append(Point(row[end]).buffer((6 if large else 4) * width + 2))
    return unary_union(heads)


def stroke_backing(
    row: Dict[str, Any],
    approved: List[Any],
    approved_arrows: List[Any],
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    arrows: List[Any],
) -> Dict[str, Any]:
    """Cover only approved ink inside the observed label, keeping nearby borders."""
    if not row.get('background_box_px'):
        return row
    supports = []
    for key in approved:
        width = styles.get(key, {}).get('width_px') or 1.0
        supports.extend(LineString(p).buffer(width / 2 + 1.0) for p in part_strokes(scene['parts'][key]) if len(p) > 1)
    for arrow in arrows:
        if arrow['id'] not in approved_arrows:
            continue
        width = arrow.get('style', {}).get('width_px') or 1.0
        supports.extend(LineString(p).buffer(width / 2 + 1.0) for p in arrow_strokes(arrow) if len(p) > 1)
    covered = region(row).intersection(unary_union(supports))
    return {**row, 'background_box_px': list(covered.bounds)} if not covered.is_empty else row
