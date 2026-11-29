"""Pieces a line candidate is assembled from: filled shafts, arrowheads and node ports."""

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import Polygon, LineString
from .handoff import resample, distances, json_part_id


def filled_terminals(
    scene: Dict[str, Any], styles: Dict[str, Any], key: str, ends: np.ndarray, width: float, pigments: List[Any]
) -> List[Any]:
    """Bind round terminal paint to its same-owner solid shaft for review."""
    owner = scene['parts'][key]['object_id']
    found = []
    for other, part in scene['parts'].items():
        paint = styles.get(other, {}).get('fill')
        if (
            other == key
            or part.get('object_id') != owner
            or part.get('status') != 'ok'
            or part.get('kind') != 'ellipse'
            or not isinstance(paint, str)
            or min(np.linalg.norm(colour(paint) - colour(c)) for c in pigments) > 55
        ):
            continue
        b = np.asarray(part['bbox_2d'], float)
        diameter = max(b[2:] - b[:2])
        center = (b[:2] + b[2:]) / 2
        if not 2 <= diameter <= max(10.0, 3 * width):
            continue
        side = int(np.linalg.norm(center - ends[0]) > np.linalg.norm(center - ends[1]))
        if np.linalg.norm(center - ends[side]) <= max(2.0, 0.75 * diameter):
            found.append((side, other, b))
    return [r for r in found if sum(q[0] == r[0] for q in found) == 1]


def filled_routes(scene: Dict[str, Any], styles: Dict[str, Any], arrow_rows: List[Any], claimed: Set[Any]) -> List[Any]:
    """Nominate filled shafts/silhouettes only against a real matching arrow.

    Ordinary faces stay outside line ownership. A small polygon alone is not
    an arrow: its colour, extent and painted corridor must match an existing
    straight arrow. Native geometry is never converted to this comparison axis.
    """
    result = []
    for key, p in scene['parts'].items():
        s = styles.get(key, {})
        fill = s.get('fill')
        pigments = (
            [fill]
            if isinstance(fill, str)
            else [fill.get('start_color'), fill.get('end_color')]
            if isinstance(fill, dict)
            else []
        )
        pigments = [v for v in pigments if isinstance(v, str)]
        if key in claimed or p.get('status') != 'ok' or p.get('kind') not in ('path', 'rectangle') or not pigments:
            continue
        if p.get('native_parameters_original') and p.get('kind') != 'rectangle':
            continue
        cs = p.get('commands', [])
        if not cs or cs[-1][0] != 'Z' or any(c[0] not in ('M', 'L', 'Z') for c in cs):
            continue
        vertices = np.asarray([c[1:3] for c in cs if c[0] in ('M', 'L')], float)
        if len(vertices) > 1 and np.linalg.norm(vertices[0] - vertices[-1]) < 1e-5:
            vertices = vertices[:-1]
        if not 3 <= len(vertices) <= 12:
            continue
        poly = Polygon(vertices)
        if not poly.is_valid or poly.area <= 0:
            continue
        matches = []
        for a in arrow_rows:
            pts = a['points']
            axis = pts[-1] - pts[0]
            length = np.linalg.norm(axis)
            paint = a['style'].get('color') or a['style'].get('stroke')
            if not isinstance(paint, str) or min(np.linalg.norm(colour(c) - colour(paint)) for c in pigments) > 100:
                continue
            if a.get('closed'):
                # A block arrow is a closed silhouette in both exporters.
                # Nominate the whole native object; never suppress its border
                # segments or turn an ordinary convex node/face into a route.
                other = Polygon(pts)
                if not other.is_valid or other.area <= 0 or poly.area >= 0.98 * poly.convex_hull.area:
                    continue
                if not 0.4 <= poly.area / other.area <= 2.5:
                    continue
                _, vectors = np.linalg.eigh(np.cov(vertices.T))
                axis = vectors[:, -1]
                _, other_vectors = np.linalg.eigh(np.cov(pts.T))
                if abs(float(axis @ other_vectors[:, -1])) < 0.9:
                    continue
                center = vertices.mean(0)
                along = (vertices - center) @ axis
                across = (vertices - center) @ np.array([-axis[1], axis[0]])
                span = float(np.ptp(along))
                width = float(np.ptp(across))
                if span < 4 or width > 0.8 * span:
                    continue
                # As with open shafts, tolerate an offset within the painted
                # width when nominating. The source comparison resolves which
                # paths really exist; overlap alone never deletes a candidate.
                other_width = float(np.ptp(pts @ np.array([-axis[1], axis[0]])))
                if (
                    poly.buffer(0.5 * min(width, other_width)).intersection(other).area / min(poly.area, other.area)
                    < 0.3
                ):
                    continue
                ends = center + np.outer([along.min(), along.max()], axis)
                matches.append((float(np.linalg.norm(center - pts.mean(0))), a['id'], ends, width))
                continue
            if length < 4:
                continue
            # A similar long-axis projection does not make a distant filled
            # native face a recovery of this shaft. Require contact with its
            # actual stroke footprint before opening whole-object selection.
            axis /= length
            normal = np.array([-axis[1], axis[0]])
            along = (vertices - pts[0]) @ axis
            across = (vertices - pts[0]) @ normal
            span = float(np.ptp(along))
            width = float(np.ptp(across))
            pad = max(3.0, 0.3 * length)
            if np.quantile(distances(pts, [pts[[0, -1]]]), 0.95) > 1.5:
                continue
            if not 0.55 * length <= span <= 1.65 * length or abs(along.min()) > pad or abs(along.max() - length) > pad:
                continue
            if width > max(5.0, 0.65 * span):
                continue
            # Wide solid rectangles are nodes/faces, not filled line shafts.
            start = pts[0] + along.min() * axis
            end = pts[0] + along.max() * axis
            terminals = filled_terminals(scene, styles, key, np.array([start, end]), width, pigments)
            stroke = a.get('style', {}).get('width_px') or 1.0
            # A compact convex face has no shaft topology. A pointed filled
            # glyph can instead compete with a directional arrow when the
            # corresponding end tapers to a tip. Containment alone is never
            # evidence that a face represents the enclosing node's edges.
            taper = False
            for side, head in enumerate(a.get('heads', ())):
                if head in (None, 'none', 'oval', 'diamond'):
                    continue
                terminal = along.min() if side == 0 else along.max()
                tip = across[np.abs(along - terminal) <= max(1.0, stroke)]
                if len(tip) and np.ptp(tip) <= max(2.0, 2 * stroke) and width > 2 * stroke:
                    taper = True
            if poly.area / poly.convex_hull.area > 0.85 and span / max(width, 1) < 6 and not (terminals or taper):
                continue
            if np.max(np.abs(across)) > max(4.0, 0.4 * length, width + 2 * stroke if taper else 0.0):
                continue
            paint_radius = max(2.0, stroke / 2, width / 2 if taper else 0.0)
            if poly.distance(LineString(pts)) > paint_radius:
                continue
            matches.append((float(np.mean(np.abs(across))), a['id'], np.array([start, end]), width))
        if not matches:
            continue
        _, _, ends, width = min(matches, key=lambda v: v[0])
        terminals = filled_terminals(scene, styles, key, ends, width, pigments)
        heads = ['none', 'none']
        for side, other, b in terminals:
            heads[side] = 'oval'
        refs = [p['object_id'] + '/' + json_part_id(key)] + [
            p['object_id'] + '/' + json_part_id(other) for side, other, b in terminals
        ]
        result.append(
            {
                'id': 'shape:' + key,
                'layer': 'shape',
                'owner': p['object_id'],
                'key': key,
                'keys': [key, *[other for side, other, b in terminals]],
                'refs': refs,
                'attachment_refs': refs[1:],
                'points': resample([ends]),
                'heads': heads,
                'style': {**s, 'stroke': pigments[0], 'width_px': width},
                'length': float(np.linalg.norm(ends[1] - ends[0])),
                'filled_route': True,
                'competing_arrows': [m[1] for m in matches],
                'attachment_bounds': [vertices.tolist(), *[b.reshape(2, 2).tolist() for side, other, b in terminals]],
            }
        )
    return result


def attach_heads(rows: List[Any], scene: Dict[str, Any], styles: Dict[str, Any]) -> List[Any]:
    """Bind triangular heads by geometry, independently of their possibly wrong paint.

    A head is a complete native object, including hollow or miscoloured heads.
    It must never also enter the face-border segment suppression path.
    """
    attached = set()
    shafts = [r for r in rows if r['layer'] == 'shape' and not r.get('closed') and 'segment' not in r]
    for key, part in scene['parts'].items():
        commands = part.get('commands', [])
        if (
            part.get('status') != 'ok'
            or part.get('native_parameters_original')
            or part.get('kind') != 'path'
            or not commands
            or commands[-1][0] != 'Z'
            or any(c[0] not in ('M', 'L', 'Z') for c in commands)
        ):
            continue
        vertices = np.unique([c[1:3] for c in commands if c[0] in ('M', 'L')], axis=0)
        if len(vertices) != 3:
            continue
        paint = styles.get(key, {})
        if not paint.get('fill') and not paint.get('stroke'):
            continue
        center = vertices.mean(0)
        diameter = float(np.ptp(vertices, axis=0).max())
        matches = []
        near_matches = []
        for row in shafts:
            if row['owner'] != part['object_id'] or not 2 <= diameter <= max(12.0, 0.8 * row['length']):
                continue
            points = row['points']
            side = int(np.linalg.norm(center - points[0]) > np.linalg.norm(center - points[-1]))
            end = points[-1 if side else 0]
            near = points[-2 if side else 1]
            direction = end - near
            norm = np.linalg.norm(direction)
            if norm < 1e-6 or np.linalg.norm(center - end) > 0.9 * diameter:
                continue
            direction /= norm
            width = row['style'].get('width_px') or 1
            offset_limit = max(2.0, 2 * width, 0.12 * diameter)
            if abs(float(np.cross(direction, center - end))) > max(offset_limit, 0.75 * diameter):
                continue
            axes = []
            for i, tip in enumerate(vertices):
                base = np.delete(vertices, i, axis=0).mean(0)
                axis = tip - base
                alignment = abs(float(axis @ direction)) / max(np.linalg.norm(axis), 1e-6)
                # The shaft crosses the base-to-tip axis, not a triangle corner.
                offset = abs(float(np.cross(direction, base - end)))
                if alignment > 0.92 and offset <= max(2.0, 2 * width, 0.75 * diameter):
                    axes.append((alignment, tip, offset))
            if not axes and diameter <= max(12.0, 4 * width):
                # Small fitted heads can be skewed. A shaft ending inside the
                # triangle (within one stroke) is physical attachment evidence;
                # its median need not align like an ideal symmetric arrowhead.
                edge = np.roll(vertices, -1, axis=0) - vertices
                signed = np.cross(edge, end - vertices) / np.maximum(np.linalg.norm(edge, axis=1), 1e-8)
                tolerance = max(1.0, width)
                if np.min(signed) >= -tolerance or np.max(signed) <= tolerance:
                    tip = vertices[np.argmax((vertices - end) @ direction)]
                    near_matches.append((float(np.linalg.norm(center - end)), row, side, tip))
            if axes:
                _, tip, offset = max(axes, key=lambda v: v[0])
                match = (float(np.linalg.norm(center - end)), row, side, tip)
                if (
                    offset <= max(2.0, 2 * width, 0.15 * diameter)
                    and abs(float(np.cross(direction, center - end))) <= offset_limit
                ):
                    matches.append(match)
                else:
                    near_matches.append(match)
        if not matches and near_matches:
            near_matches.sort(key=lambda v: v[0])
            # A misplaced head still belongs to its sole nearby shaft. Do not
            # broadcast this relaxed nomination to several parallel routes.
            if len(near_matches) == 1 or near_matches[1][0] - near_matches[0][0] > 0.25 * diameter:
                matches = near_matches[:1]
        if not matches:
            continue
        # Nearby converging routes are not users of the same physical head.
        # Share only an identical terminal; otherwise bind to the closest
        # aligned shaft so deleting that connection also deletes its head.
        matches.sort(key=lambda v: v[0])
        best = matches[0]
        base = best[1]['points']
        base_end = base[-1 if best[2] else 0]
        base_dir = base[-1] - base[-2] if best[2] else base[0] - base[1]
        base_dir /= max(np.linalg.norm(base_dir), 1e-8)

        def same_terminal(match: Tuple[Any, ...]) -> bool:
            _, row, side, _ = match
            points = row['points']
            end = points[-1 if side else 0]
            direction = points[-1] - points[-2] if side else points[0] - points[1]
            direction /= max(np.linalg.norm(direction), 1e-8)
            tolerance = max(1.5, min(row['style'].get('width_px') or 1, best[1]['style'].get('width_px') or 1))
            return np.linalg.norm(end - base_end) <= tolerance and direction @ base_dir > 0.98

        matches = [best, *[m for m in matches[1:] if same_terminal(m)]]
        ref = part['object_id'] + '/' + json_part_id(key)
        for _, row, side, tip in matches:
            row['keys'].append(key)
            row['refs'].append(ref)
            row.setdefault('attachment_refs', []).append(ref)
            row['heads'][side] = 'triangle'
            row.setdefault('attachment_bounds', []).append(vertices.tolist())
            endpoints = row.get('node_endpoints', row['points'][[0, -1]].copy())
            outward = row['points'][-1] - row['points'][-2] if side else row['points'][0] - row['points'][1]
            if (tip - endpoints[side]) @ outward > 0:
                endpoints[side] = tip
            row['node_endpoints'] = endpoints
        attached.add(key)
    return [r for r in rows if r['key'] not in attached and r.get('parent_key') not in attached]


def port_node(
    point: np.ndarray, outward: np.ndarray, nodes: List[Any], boxes: List[Any], uncertainty: float = 2.0
) -> Optional[str]:
    """Nominate a node across a short visible gap, without extending the line.

    Direct attachment remains preferred. Allow raster/fit uncertainty at the
    node boundary before requiring a ray intersection across a larger gap.
    A node behind the ray or an ambiguous pair does not establish identity.
    """
    from shape_integration.fitting.connectivity import endpoint_node

    direct = endpoint_node(point, nodes, boxes)
    if direct is not None:
        return direct
    outward = np.asarray(outward, float)
    length = np.linalg.norm(outward)
    if length < 1e-8:
        return None
    outward /= length
    # Two independently fitted endpoints can miss a hard boundary by a pixel.
    # This only nominates a comparison; it never selects or deletes a route.
    expanded = [[(k, c, r + uncertainty) for k, c, r in group] for group in (nodes, boxes)]
    nearby = endpoint_node(point, *expanded)
    if nearby is not None:
        center = next(c for group in (nodes, boxes) for k, c, r in group if k == nearby)
        if (center - point) @ outward >= 0:
            return nearby
    for group in (nodes, boxes):
        scores = []
        for key, center, radius in group:
            p = (point - center) / radius
            v = outward / radius
            a = v @ v
            b = 2 * (p @ v)
            c = p @ p - 1
            disc = b * b - 4 * a * c
            if disc < 0:
                continue
            entry = (-b - np.sqrt(disc)) / (2 * a)
            if 0 <= entry <= 2 * min(radius):
                scores.append((entry / min(radius), key))
        scores.sort()
        if scores:
            return scores[0][1] if len(scores) == 1 or scores[1][0] - scores[0][0] >= 0.2 else None
    return None


def colour(value: str) -> np.ndarray:
    return np.array([int(value[i : i + 2], 16) for i in (1, 3, 5)], float)


def shared_native_span(a: np.ndarray, b: np.ndarray, tolerance: float) -> float:
    """Length of a shared linear section of two complete native routes.

    A common corner or a transverse crossing is not a shared section. This
    only nominates whole native objects for source review; neither the points
    nor a route's unmatched external sections are cut at the overlap.
    """

    def longest(points: np.ndarray, other: np.ndarray) -> float:
        delta = np.diff(points, axis=0)
        segments = np.diff(other, axis=0)
        centers = (points[:-1] + points[1:]) / 2
        lengths = np.linalg.norm(delta, axis=1)
        squared = np.maximum(np.sum(segments * segments, axis=1), 1e-12)
        position = np.clip(np.sum((centers[:, None] - other[None, :-1]) * segments[None], axis=2) / squared, 0, 1)
        offset = centers[:, None] - (other[None, :-1] + position[:, :, None] * segments[None])
        distance = np.sum(offset * offset, axis=2)
        nearest = distance.argmin(axis=1)
        tangent = segments[nearest]
        alignment = abs(np.sum(delta * tangent, axis=1)) / np.maximum(lengths * np.linalg.norm(tangent, axis=1), 1e-12)
        supported = (distance[np.arange(len(centers)), nearest] <= tolerance * tolerance) & (alignment >= 0.9)
        directions = delta / np.maximum(lengths[:, None], 1e-12)
        other_directions = tangent / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
        current = best = 0.0
        previous = None
        for matches, length, direction, other_direction in zip(supported, lengths, directions, other_directions):
            # Numeric collinearity identifies the original straight legs of
            # the resampled native path. Nearby ends of two different curves
            # cannot accumulate into a shared leg merely by touching a node.
            continuous = (
                previous is not None
                and np.allclose(direction, previous[0], atol=1e-7, rtol=0)
                and np.allclose(other_direction, previous[1], atol=1e-7, rtol=0)
            )
            current = (current + length if continuous else length) if matches else 0.0
            best = max(best, current)
            previous = (direction, other_direction) if matches else None
        return best

    return min(longest(a, b), longest(b, a))
