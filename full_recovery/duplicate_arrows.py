"""Remove arrows that two branches recovered twice, keeping the one the source supports."""

import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from PIL import Image
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from .stroke_geometry import arrow_strokes, resample  # noqa: F401  older modules import them from here


def duplicate_arrow_routes(arrows, source):
    """Remove only coincident straight routes when CLEAN shows one source stroke."""
    if source is None:
        return [], []
    from .line_identity import compatible, separate_parallel_sources, single_source_stroke

    with Image.open(source) as opened:
        rgb = np.asarray(opened.convert('RGB'))
    candidates = []
    for row in arrows:
        if row.get('kind') == 'block_arrow':
            continue
        lines = arrow_strokes(row)
        if len(lines) != 1 or len(lines[0]) < 2:
            continue
        points = lines[0]
        if np.quantile(distances(points, [points[[0, -1]]]), 0.95) > 1.0:
            continue
        length = float(np.linalg.norm(points[-1] - points[0]))
        style = row.get('style', {})
        color = style.get('color') or style.get('stroke')
        if length < 5 or not isinstance(color, str) or len(color) != 7 or not color.startswith('#'):
            continue
        try:
            int(color[1:], 16)
        except ValueError:
            continue
        candidates.append((row, points[[0, -1]], length, color, float(style.get('width_px') or 1.0)))

    drop = []
    audit = []
    dropped = set()
    for index, (a, pa, la, ca, wa) in enumerate(candidates):
        if a['id'] in dropped:
            continue
        sa = a.get('style', {})
        for b, pb, lb, cb, wb in candidates[index + 1 :]:
            if b['id'] in dropped or a.get('heads', ['none', 'none']) != b.get('heads', ['none', 'none']):
                continue
            sb = b.get('style', {})
            if any(sa.get(end) != sb.get(end) for end in ('start', 'end')):
                continue
            if not compatible(
                {'stroke': ca, 'width_px': wa, 'dash': sa.get('dash', 'solid')},
                {'color': cb, 'width_px': wb, 'dash': sb.get('dash', 'solid')},
            ):
                continue
            if not 0.95 <= min(la, lb) / max(la, lb):
                continue
            reverse = np.linalg.norm(pa[0] - pb[1]) + np.linalg.norm(pa[1] - pb[0]) < np.linalg.norm(
                pa[0] - pb[0]
            ) + np.linalg.norm(pa[1] - pb[1])
            other = pb[::-1] if reverse else pb
            endpoint = max(np.linalg.norm(pa[0] - other[0]), np.linalg.norm(pa[1] - other[1]))
            tolerance = max(1.5, 0.5 * min(wa, wb))
            if endpoint > tolerance:
                continue
            if (
                max(
                    float(np.quantile(distances(resample([pa]), [other]), 0.9)),
                    float(np.quantile(distances(resample([other]), [pa]), 0.9)),
                )
                > tolerance
            ):
                continue
            if separate_parallel_sources(rgb, pa, other, ca, tolerance, cb):
                continue
            score = max(single_source_stroke(rgb, pa, other, color, tolerance, max(wa, wb)) for color in {ca, cb})
            if score < 0.95:
                continue
            drop.append(b['id'])
            dropped.add(b['id'])
            audit.append(
                {
                    'arrow': b['id'],
                    'duplicate_of': a['id'],
                    'single_source_stroke_fraction': float(score),
                    'reason': 'same_complete_straight_route_confirmed_by_single_source_stroke',
                }
            )
    return sorted(set(drop)), audit


def has_matching_heads(row, part, scene, styles):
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


def duplicate_arrows(scene, styles, arrows, source=None, *, represented_image_parts=None):
    from .line_identity import compatible, single_source_stroke, node_pair, separate_parallel_sources

    rgb = None
    if source is not None:
        with Image.open(source) as opened:
            rgb = np.asarray(opened.convert('RGB'))
    candidates = []
    for key, p in scene['parts'].items():
        cs = p.get('commands', [])
        s = styles.get(key, {})
        if p.get('status') != 'ok' or not cs or cs[-1][0] == 'Z' or not s.get('stroke'):
            continue
        lines = strokes(cs)
        if lines:
            candidates.append((key, p, s, lines, np.concatenate(lines)))
    drop = []
    audit = []
    for row in arrows:
        if row.get('kind') == 'block_arrow':
            # A second opaque contour paints over a shape's already ordered
            # children. Require mutual area coverage, never mere containment.
            contours = row.get('contours', [])
            polygons = [Polygon(c) for c in contours if len(c) >= 3]
            if not polygons or any(not p.is_valid for p in polygons):
                continue
            # SAM may fragment one filled owner around labels/overlays. Match
            # its registered surface, not an arbitrary contour-list length.
            polygon = unary_union(polygons)
            if not polygon.is_valid or polygon.area <= 0:
                continue
            matches = []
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
            continue
        lines = arrow_strokes(row)
        q = resample(lines)
        if len(q) < 2:
            continue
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
            continue
        # Independent fits often differ by a few pixels. Extend only for a
        # unique complete straight route with matching type/weight, matched
        # heads, endpoints and one observed source stroke between predictions.
        if rgb is None or len(lines) != 1 or len(lines[0]) != 2:
            continue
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
    # Intrinsic networks supply a stronger identity than pixel proximity:
    # the same two independently recovered nodes joined by one unique edge.
    # Require one-to-one correspondence in BOTH branches. Parallel multi-edges,
    # unmatched heads and different source styles remain separate.
    if source is not None:
        nodes = []
        for key, p in scene['parts'].items():
            if p.get('status') != 'ok' or p.get('kind') != 'ellipse':
                continue
            b = np.asarray(p.get('bbox_2d', []), float)
            if b.shape != (4,):
                continue
            radius = (b[2:] - b[:2]) / 2
            if min(radius) <= 1 or max(radius) > 1.6 * min(radius):
                continue
            nodes.append((key, (b[:2] + b[2:]) / 2, radius))
        graph = {}
        routes = {}
        for candidate in candidates:
            key, p, s, target, points = candidate
            if len(target) != 1 or len(target[0]) != 2:
                continue
            owned = [node for node in nodes if scene['parts'][node[0]].get('object_id') == p['object_id']]
            pair = node_pair(target[0], owned)
            if pair:
                graph.setdefault(pair, []).append(candidate)
        for row in arrows:
            if row.get('kind') == 'block_arrow':
                continue
            target = arrow_strokes(row)
            if len(target) != 1 or len(target[0]) != 2:
                continue
            pair = node_pair(target[0], nodes)
            if pair:
                routes.setdefault(pair, []).append(row)
        for pair, registered in graph.items():
            linked = routes.get(pair, [])
            if len(registered) != 1 or len(linked) != 1:
                continue
            row = linked[0]
            if row['id'] in drop:
                continue
            key, p, s, target, points = registered[0]
            route = arrow_strokes(row)[0]
            fitted = target[0]
            a = fitted[1] - fitted[0]
            b = route[1] - route[0]
            cosine = abs(float(a @ b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
            if (
                cosine < 0.97
                or not compatible(s, row.get('style', {}))
                or not has_matching_heads(row, p, scene, styles)
            ):
                continue
            if separate_parallel_sources(
                rgb, fitted, route, s['stroke'], max(4.0, min(12.0, 0.065 * np.linalg.norm(a)))
            ):
                continue
            if np.quantile(distances(resample([route]), target), 0.9) > max(12.0, 0.06 * np.linalg.norm(a)):
                continue
            drop.append(row['id'])
            audit.append(
                {
                    'arrow': row['id'],
                    'shape_part': key,
                    'shape_owner': p['object_id'],
                    'endpoint_node_keys': list(pair),
                    'shape_line_style': s,
                    'arrow_line_style': row.get('style', {}),
                    'reason': 'same_unique_node_pair_and_compatible_intrinsic_edge',
                }
            )
    return drop, audit
