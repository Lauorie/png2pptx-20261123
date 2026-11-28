"""Text that also exists as drawn strokes: ellipses, operators, brackets and circled glyphs."""

from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path

import math
import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from PIL import Image


def duplicate_ellipsis_text(scene: Dict[str, Any], styles: Dict[str, Any], rows: List[Any]) -> Tuple[Any, ...]:
    """Three coincident filled dots own a standalone ellipsis, not nearby labels.

    Match the recovered geometry, with no pixel threshold or extra model pass.
    Missing dots, hollow nodes and punctuation inside an expression survive.
    """
    drop = []
    audit = []
    directions = {
        '...': np.array([1.0, 0.0]),
        '…': np.array([1.0, 0.0]),
        '⋯': np.array([1.0, 0.0]),
        '⋮': np.array([0.0, 1.0]),
        '⋱': np.array([1.0, 1.0]) / math.sqrt(2),
        '⋰': np.array([1.0, -1.0]) / math.sqrt(2),
    }
    for row in rows:
        value = ''.join(row.get('text', '').split())
        if value not in directions:
            continue
        b = np.asarray(row['bbox_2d'], float)
        size = b[2:] - b[:2]
        if min(size) <= 0:
            continue
        direction = directions[value]
        normal = np.array([-direction[1], direction[0]])
        extent = float(abs(direction) @ size)
        dots = []
        for key, p in scene['parts'].items():
            style = styles.get(key, {})
            if p.get('status') != 'ok' or p.get('kind') != 'ellipse' or not isinstance(style.get('fill'), str):
                continue
            bb = np.asarray(p['bbox_2d'], float)
            diam = bb[2:] - bb[:2]
            center = (bb[:2] + bb[2:]) / 2
            if min(diam) <= 0 or max(diam) > 1.5 * min(diam) or max(diam) > 0.3 * extent:
                continue
            # Text frames contain ascender space; dot centers, not full shape
            # boxes, must lie in the same occurrence with a small margin.
            if np.any(center < b[:2] - 0.15 * size) or np.any(center > b[2:] + 0.15 * size):
                continue
            # Independent paint recovery may disagree on colour for the same dots.
            dots.append((key, center, float(np.mean(diam))))
        if len(dots) != 3:
            continue
        dots.sort(key=lambda d: float(d[1] @ direction))
        centers = np.array([d[1] for d in dots])
        diameter = np.array([d[2] for d in dots])
        spacing = np.diff(centers @ direction)
        if max(diameter) > 1.8 * min(diameter) or min(spacing) < max(diameter):
            continue
        if max(spacing) > 1.7 * min(spacing) or np.ptp(centers @ normal) > 0.6 * max(diameter):
            continue
        span = float(np.ptp(centers @ direction) + np.mean(diameter))
        if not 0.5 * extent <= span <= 1.3 * extent:
            continue
        drop.append(row['id'])
        audit.append(
            {
                'text_id': row['id'],
                'text': row['text'],
                'shape_parts': [d[0] for d in dots],
                'reason': 'complete_three_dot_ellipsis_already_present',
            }
        )
    return drop, audit


def ellipsis_shape_ownership(
    scene: Dict[str, Any], styles: Dict[str, Any], rows: List[Any], source: Path, arrows: Sequence[Any] = ()
) -> Tuple[Any, ...]:
    """One source dot-group matcher shared with native text replacement."""
    from .source_dot_ownership import resolve

    return resolve(scene, styles, rows, source, arrows)


def duplicate_operator_text(scene: Dict[str, Any], styles: Dict[str, Any], rows: List[Any]) -> Tuple[Any, ...]:
    """Require the operator's actual strokes, not just an overlapping box."""
    drop = []
    audit = []
    for row in rows:
        value = row.get('text', '').strip()
        if value not in ('+', '−', '×', '⊕', '⊗'):
            continue
        box = row['bbox_2d']
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        w = max(box[2] - box[0], 1)
        h = max(box[3] - box[1], 1)
        c = np.array([cx, cy])
        horizontal = []
        vertical = []
        rising = []
        falling = []
        rings = []
        for key, p in scene['parts'].items():
            if p.get('status') != 'ok':
                continue
            s = styles.get(key, {})
            if not (s.get('stroke') or s.get('fill')):
                continue
            b = p['bbox_2d']
            center = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            if np.any(abs(center - c) > np.array([w, h]) * 0.35):
                continue
            if b[2] - b[0] > 1.6 * w or b[3] - b[1] > 1.6 * h:
                continue
            if p.get('kind') == 'ellipse' and min(b[2] - b[0], b[3] - b[1]) > 0.55 * min(w, h):
                rings.append(key)
            # A geometric plus/minus may use filled rectangular bars instead
            # of stroked paths. Treat both representations as the same glyph.
            if p.get('kind') == 'rectangle' and s.get('fill'):
                bw, bh = b[2] - b[0], b[3] - b[1]
                if bw > 4 * max(bh, 0.01) and bw > 0.4 * w:
                    horizontal.append(key)
                if bh > 4 * max(bw, 0.01) and bh > 0.4 * h:
                    vertical.append(key)
            for line in strokes(p['commands']):
                if len(line) != 2:
                    continue
                delta = line[1] - line[0]
                length = np.linalg.norm(delta)
                if length < 0.4 * min(w, h):
                    continue
                middle = (line[0] + line[1]) / 2
                if np.any(abs(middle - c) > np.array([w, h]) * 0.3):
                    continue
                angle = math.degrees(math.atan2(delta[1], delta[0])) % 180
                if min(angle, 180 - angle) < 12:
                    horizontal.append(key)
                elif abs(angle - 90) < 12:
                    vertical.append(key)
                elif 25 < angle < 65:
                    falling.append(key)
                elif 115 < angle < 155:
                    rising.append(key)
        cross = horizontal and vertical if value in ('+', '⊕') else rising and falling
        represented = bool(horizontal) if value == '−' else bool(cross)
        if value in ('⊕', '⊗'):
            represented = represented and bool(rings)
        if represented:
            drop.append(row['id'])
            audit.append(
                {
                    'text_id': row['id'],
                    'text': value,
                    'shape_parts': sorted(set(horizontal + vertical + rising + falling + rings)),
                    'reason': 'complete_geometric_operator_already_present',
                }
            )
    return drop, audit


def bracket_kind(commands: List[Any]) -> str:
    """Recognise a complete three-stroke square delimiter, never a box side."""
    if [c[0] for c in commands] != ['M', 'L', 'L', 'L']:
        return None
    q = np.asarray([c[1:3] for c in commands], float)
    d = np.diff(q, axis=0)
    h = abs(d[1, 1])
    w = max(abs(d[0, 0]), abs(d[2, 0]))
    if h <= 0 or not 0.03 * h <= w <= 0.5 * h:
        return None
    if abs(d[1, 0]) > 0.08 * h or max(abs(d[0, 1]), abs(d[2, 1])) > 0.15 * w:
        return None
    if d[0, 0] * d[2, 0] >= 0 or min(abs(d[0, 0]), abs(d[2, 0])) < 0.5 * w:
        return None
    return '[' if q[[0, 3], 0].mean() > q[[1, 2], 0].mean() else ']'


def duplicate_bracket_text(
    scene: Dict[str, Any], styles: Dict[str, Any], rows: List[Any], source: Optional[Path]
) -> Tuple[Any, ...]:
    """Resolve standalone delimiters only with one source-supported occurrence.

    Nearby boxes alone cannot prove duplication: nested formula delimiters must
    survive. Embedded formula text is never removed by this reconciliation.
    """
    if source is None:
        return [], []
    import cv2

    with Image.open(source) as opened:
        rgb = np.asarray(opened.convert('RGB')).astype(float)
    candidates = []
    for key, p in scene['parts'].items():
        s = styles.get(key, {})
        if p.get('status') != 'ok' or not s.get('stroke') or s.get('fill'):
            continue
        kind = bracket_kind(p.get('commands', []))
        if kind:
            candidates.append((key, p, s, kind))
    drop = []
    audit = []
    for row in rows:
        kind = row.get('text', '').strip()
        if kind not in ('[', ']'):
            continue
        b = np.asarray(row['bbox_2d'], float)
        w, h = b[2:] - b[:2]
        if min(w, h) <= 0:
            continue
        matches = []
        for key, p, s, value in candidates:
            if value != kind:
                continue
            a = np.asarray(p['bbox_2d'], float)
            pw, ph = a[2:] - a[:2]
            overlap = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            if not 0.5 <= ph / h <= 2 or overlap < 0.65 * min(ph, h):
                continue
            if abs((a[0] + a[2] - b[0] - b[2]) / 2) > max(w, pw, 0.5 * h):
                continue
            pigment = np.array([int(s['stroke'][i : i + 2], 16) for i in (1, 3, 5)])
            colour = row.get('color', '#000000')
            if (
                not isinstance(colour, str)
                or np.linalg.norm(pigment - np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)])) > 40
            ):
                continue
            lo = np.maximum(0, np.floor(np.minimum(a[:2], b[:2]) - 3)).astype(int)
            hi = np.minimum(rgb.shape[1::-1], np.ceil(np.maximum(a[2:], b[2:]) + 4)).astype(int)
            if np.any(hi <= lo):
                continue
            ink = (np.linalg.norm(rgb[lo[1] : hi[1], lo[0] : hi[0]] - pigment, axis=-1) < 60).astype('uint8')
            count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
            occurrences = []
            for index, (x, y, cw, ch, area) in enumerate(stats[1:], 1):
                if not 0.45 * h <= ch <= 1.6 * h or not 0.03 * ch <= cw <= 0.5 * ch or area < 8:
                    continue
                component = labels[y : y + ch, x : x + cw] == index
                # Both short arms and the middle spine are necessary. A
                # neighbouring cell border clipped by this ROI is incomplete.
                spine = component[:, : max(1, int(0.3 * cw))] if kind == '[' else component[:, int(0.7 * cw) :]
                arm = max(1, int(0.2 * ch))
                if (
                    spine.any(1).mean() < 0.65
                    or component[:arm].any(0).mean() < 0.65
                    or component[-arm:].any(0).mean() < 0.65
                ):
                    continue
                other = (
                    component[arm:-arm, int(0.7 * cw) :]
                    if kind == '['
                    else component[arm:-arm, : max(1, int(0.3 * cw))]
                )
                if other.size and other.any(1).mean() > 0.3:
                    continue
                occurrences.append(np.r_[lo + [x, y], lo + [x + cw - 1, y + ch - 1]].tolist())
            if len(occurrences) != 1:
                continue
            observed = np.asarray(occurrences[0], float)
            # Geometry must actually follow that source delimiter. A poor fit
            # cannot suppress a potentially better text reconstruction.
            tolerance = max(2.0, s.get('width_px') or 1.0)
            if np.max(abs(a - observed)) > tolerance:
                continue
            matches.append((key, p, occurrences[0]))
        if len(matches) == 1:
            key, p, observed = matches[0]
            drop.append(row['id'])
            audit.append(
                {
                    'text_id': row['id'],
                    'text': kind,
                    'shape_parts': [key],
                    'source_delimiter_bbox': observed,
                    'source_occurrences': 1,
                    'reason': 'standalone_delimiter_already_represented_by_source_aligned_geometry',
                }
            )
    return drop, audit


def enclosed_glyph_shapes(scene: Dict[str, Any], styles: Dict[str, Any], rows: List[Any]) -> Tuple[Any, ...]:
    """A circled Unicode glyph owns its ring at the same source occurrence."""
    import unicodedata

    dropped = []
    audit = []
    for row in rows:
        text = row.get('text', '').strip()
        if len(text) != 1 or not unicodedata.name(text, '').startswith('CIRCLED '):
            continue
        bounds = np.asarray(row.get('bbox_2d', []), float)
        if bounds.shape != (4,):
            continue
        span = bounds[2:] - bounds[:2]
        if min(span) <= 0:
            continue
        matches = []
        for key, part in scene['parts'].items():
            if part.get('kind') != 'ellipse' or part.get('status') != 'ok':
                continue
            style = styles.get(key, {})
            if style.get('fill') is not None or not style.get('stroke'):
                continue
            b = np.asarray(part.get('bbox_2d', []), float)
            if b.shape != (4,):
                continue
            size = b[2:] - b[:2]
            if (
                np.any(size < 0.65 * span)
                or np.any(size > 1.5 * span)
                or np.any(np.abs((b[:2] + b[2:] - bounds[:2] - bounds[2:]) / 2) > 0.3 * span)
            ):
                continue
            matches.append(key)
        if len(matches) == 1:
            dropped.extend(matches)
            audit.append(
                {'text_id': row['id'], 'shape_parts': matches, 'reason': 'circled_glyph_owns_same_source_ring'}
            )
    return dropped, audit
