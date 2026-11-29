"""Settle one duplicated arrow row: which copy is kept, and why."""

from typing import Any, Dict
import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from shapely.geometry import Polygon
from shapely.ops import unary_union
from .stroke_geometry import arrow_strokes, resample  # noqa: F401  older modules import them from here


def has_matching_heads(
    row: Dict[str, Any], part: Dict[str, Any], scene: Dict[str, Any], styles: Dict[str, Any]
) -> bool:
    ends = []
    for end, head in zip(('start', 'end'), row.get('heads', ['none', 'none'])):
        actual = row.get('style', {}).get(end)
        if actual:
            head = actual.get('type', head) if isinstance(actual, dict) else actual
        if head not in ('none', None):
            ends.append((np.asarray(row[end], float), head))
    if not ends:
        return True
    owner = part['object_id']
    commands = part['commands']
    # Open V heads can be additional pen strokes in the same shape path.
    branches = strokes(commands) if sum(c[0] == 'M' for c in commands) > 1 else []
    triangles = []
    for key, p in scene['parts'].items():
        if p.get('object_id') != owner or p.get('status') != 'ok' or not styles.get(key, {}).get('fill'):
            continue
        cs = p.get('commands', [])
        if p.get('kind') != 'path' or not cs or cs[-1][0] != 'Z':
            continue
        vertices = [c[1:3] for c in cs if c[0] in ('M', 'L')]
        unique = np.unique(vertices, axis=0)
        if len(unique) == 3:
            triangles.append(unique)
    width = max(
        styles.get(next((k for k, p in scene['parts'].items() if p is part), ''), {}).get('width_px', 1),
        row.get('style', {}).get('width_px') or 1,
    )
    reach = max(3.0, 4 * width)
    for end, head in ends:
        # Preserve endpoint dots/diamonds and other heads until their same
        # native geometry is demonstrated, rather than mistaking a nearby
        # triangle or node for an arbitrary endpoint marker.
        options = (
            triangles if head == 'triangle' else branches if head in ('open', 'open_arrow', 'open_triangle') else []
        )
        if not any(
            np.linalg.norm(p - end, axis=1).min() <= reach and np.ptp(p, axis=0).max() <= 3 * reach for p in options
        ):
            return False
    return True


def collect_fill_matches(
    *, matches: Any, polygon: Any, represented_image_parts: Any, row: Any, scene: Dict[str, Any], styles: Dict[str, Any]
) -> None:
    """Append every filled part of the arrow colour that covers the arrow polygon."""
    for key, p in {**scene['parts'], **(represented_image_parts or {})}.items():
        cs = p.get('commands', [])
        fill = styles.get(key, {}).get('fill')
        color = row.get('style', {}).get('color')
        if p.get('status') != 'ok' or not isinstance(fill, str) or not isinstance(color, str):
            continue
        if (
            fill.upper() != color.upper()
            and np.linalg.norm(
                np.array([int(fill[i : i + 2], 16) for i in (1, 3, 5)])
                - np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
            )
            > 24
        ):
            continue
        if not cs or cs[-1][0] != 'Z':
            continue
        paths = strokes(cs)
        if len(paths) != 1:
            continue
        target = Polygon(paths[0])
        if not target.is_valid or target.area <= 0:
            continue
        overlap = polygon.intersection(target).area
        coverage = min(overlap / polygon.area, overlap / target.area)
        if coverage >= 0.88:
            matches.append((coverage, key, p))


def settle_duplicate_row(
    *,
    audit: Any,
    candidates: Any,
    compatible: Any,
    drop: Any,
    represented_image_parts: Any,
    rgb: Any,
    row: Any,
    scene: Dict[str, Any],
    separate_parallel_sources: Any,
    single_source_stroke: Any,
    styles: Dict[str, Any],
) -> None:
    """One pass of duplicate_arrows: settle which copy of one duplicated arrow row is kept."""
    if row.get('kind') == 'block_arrow':
        # A second opaque contour paints over a shape's already ordered
        # children. Require mutual area coverage, never mere containment.
        contours = row.get('contours', [])
        polygons = [Polygon(c) for c in contours if len(c) >= 3]
        if not polygons or any(not p.is_valid for p in polygons):
            return
        # SAM may fragment one filled owner around labels/overlays. Match
        # its registered surface, not an arbitrary contour-list length.
        polygon = unary_union(polygons)
        if not polygon.is_valid or polygon.area <= 0:
            return
        matches = []
        collect_fill_matches(
            matches=matches,
            polygon=polygon,
            represented_image_parts=represented_image_parts,
            row=row,
            scene=scene,
            styles=styles,
        )
        if len(matches) == 1:
            coverage, key, p = matches[0]
            drop.append(row['id'])
            audit.append(
                {
                    'arrow': row['id'],
                    'shape_part': key,
                    'shape_owner': p['object_id'],
                    'mutual_area_coverage': coverage,
                    'reason': (
                        'same_filled_contour_represented_in_image'
                        if key in (represented_image_parts or {})
                        else 'same_filled_contour_already_ordered_in_shape'
                    ),
                }
            )
        return
    lines = arrow_strokes(row)
    q = resample(lines)
    if len(q) < 2:
        return
    matches = []
    for key, p, s, target, points in candidates:
        if not compatible(s, row.get('style', {})):
            continue
        tol = max(1.5, min(3.0, 1.25 * (s.get('width_px', 1) + (row.get('style', {}).get('width_px') or 1))))
        if np.any(q.max(0) < points.min(0) - tol) or np.any(q.min(0) > points.max(0) + tol):
            continue
        distance = distances(q, target)
        fraction = float(np.mean(distance <= tol))
        if fraction < 0.9 or not has_matching_heads(row, p, scene, styles):
            continue
        if (
            rgb is not None
            and len(lines) == len(target) == 1
            and len(lines[0]) == len(target[0]) == 2
            and separate_parallel_sources(rgb, target[0], lines[0], s['stroke'], tol)
        ):
            continue
        matches.append((float(np.quantile(distance, 0.9)), key, p, fraction))
    if matches and len({m[2]['object_id'] for m in matches}) == 1:
        distance, key, p, fraction = min(matches, key=lambda m: m[0])
        drop.append(row['id'])
        audit.append(
            {
                'arrow': row['id'],
                'shape_part': key,
                'shape_owner': p['object_id'],
                'supported_fraction': fraction,
                'distance_p90_px': distance,
                'reason': 'same_intrinsic_stroke_already_represented_by_shape',
            }
        )
        return
    # Independent fits often differ by a few pixels. Extend only for a
    # unique complete straight route with matching type/weight, matched
    # heads, endpoints and one observed source stroke between predictions.
    if rgb is None or len(lines) != 1 or len(lines[0]) != 2:
        return
    route = lines[0]
    length = np.linalg.norm(route[1] - route[0])
    wide = []
    for key, p, s, target, points in candidates:
        if len(target) != 1 or len(target[0]) != 2 or not compatible(s, row.get('style', {})):
            continue
        fitted = target[0]
        span = np.linalg.norm(fitted[1] - fitted[0])
        if not 0.8 <= length / max(span, 1e-9) <= 1.25:
            continue
        tol = max(4.0, min(12.0, 0.065 * min(length, span)))
        endpoint = min(
            max(np.linalg.norm(route[i] - fitted[i]) for i in (0, 1)),
            max(np.linalg.norm(route[i] - fitted[1 - i]) for i in (0, 1)),
        )
        if endpoint > 1.5 * tol:
            continue
        if np.quantile(distances(q, target), 0.9) > tol:
            continue
        if not has_matching_heads(row, p, scene, styles):
            continue
        score = single_source_stroke(
            rgb,
            fitted,
            route,
            s['stroke'],
            tol,
            max(s.get('width_px') or 1, row.get('style', {}).get('width_px') or 1),
        )
        if score >= 0.8:
            wide.append((endpoint, key, p, score))
    wide.sort(key=lambda m: m[0])
    if wide and (len(wide) == 1 or wide[1][0] - wide[0][0] > 2):
        endpoint, key, p, single = wide[0]
        drop.append(row['id'])
        audit.append(
            {
                'arrow': row['id'],
                'shape_part': key,
                'shape_owner': p['object_id'],
                'endpoint_error_px': float(endpoint),
                'single_source_stroke_fraction': single,
                'reason': 'same_complete_straight_route_confirmed_by_source',
            }
        )
