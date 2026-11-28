"""Remove arrows that two branches recovered twice, keeping the one the source supports."""

from pathlib import Path

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union
from .stroke_geometry import arrow_strokes, resample  # noqa: F401  older modules import them from here
from .duplicate_arrow_rows import has_matching_heads, settle_duplicate_row  # noqa: F401  older modules import them from here


def duplicate_arrow_routes(arrows: List[Any], source: Optional[Path]) -> Tuple[Any, ...]:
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


def duplicate_arrows(
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    arrows: List[Any],
    source: Optional[Path] = None,
    *,
    represented_image_parts: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, ...]:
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
        settle_duplicate_row(
            audit=audit,
            candidates=candidates,
            compatible=compatible,
            drop=drop,
            represented_image_parts=represented_image_parts,
            rgb=rgb,
            row=row,
            scene=scene,
            separate_parallel_sources=separate_parallel_sources,
            single_source_stroke=single_source_stroke,
            styles=styles,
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
