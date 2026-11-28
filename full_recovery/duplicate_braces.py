"""A brace recovered both as one shape and as two headed strokes keeps one form."""

from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path

import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from PIL import Image
from .stroke_geometry import arrow_strokes, resample  # noqa: F401  older modules import them from here


def split_brace_duplicates(
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    arrows: List[Any],
    source: Optional[Path],
    excluded: Sequence[Any] = (),
) -> Tuple[Any, ...]:
    """One registered brace may also have been recovered as two headless arms.

    Require their shared physical owner, complete mutual contour coverage and
    one visible source stroke across normals. Parallel/nested braces survive.
    This only reconciles existing native objects; it never changes inference.
    """
    if source is None:
        return [], []
    owners = {}
    for row in arrows:
        owner = row.get('physical_target_id') or row.get('geometry_owner_id')
        if (
            row['id'] in excluded
            or not owner
            or row.get('kind') != 'curve'
            or any(h not in ('none', None) for h in row.get('heads', []))
        ):
            continue
        owners.setdefault(owner, []).append(row)
    braces = []
    for key, p in scene['parts'].items():
        candidate = scene.get('objects', {}).get(p.get('object_id'), {}).get('candidate', {})
        cs = p.get('commands', [])
        s = styles.get(key, {})
        if (
            'brace' not in candidate.get('kind', '').lower()
            or p.get('status') != 'ok'
            or not s.get('stroke')
            or not cs
            or cs[-1][0] == 'Z'
        ):
            continue
        lines = strokes(cs)
        if len(lines) == 1:
            braces.append((key, p, s, lines))
    if not braces or not any(len(rows) >= 2 for rows in owners.values()):
        return [], []
    with Image.open(source) as opened:
        rgb = np.asarray(opened.convert('RGB')).astype(float)
    drop = []
    audit = []

    def length(lines: List[Any]) -> float:
        return sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in lines)

    for owner, rows in owners.items():
        if len(rows) < 2:
            continue
        routes = [p for row in rows for p in arrow_strokes(row)]
        matches = []
        for key, p, s, lines in braces:
            tolerance = max(3.0, min(10.0, 2.5 * (s.get('width_px') or 1.0)))
            target = resample(lines, 140)
            ratio = length(routes) / max(length(lines), 1e-9)
            if not 0.8 <= ratio <= 1.25:
                continue
            if any(np.mean(distances(resample(arrow_strokes(r)), lines) <= tolerance) < 0.9 for r in rows):
                continue
            if np.mean(distances(target, routes) <= tolerance) < 0.9:
                continue
            # A broad tolerance is safe only when CLEAN contains one stroke,
            # not two nearby occurrences that the geometry happened to merge.
            tangent = np.gradient(target, axis=0)
            norm = np.linalg.norm(tangent, axis=1)
            normal = np.c_[-tangent[:, 1], tangent[:, 0]] / np.maximum(norm[:, None], 1e-9)
            offsets = np.arange(-int(np.ceil(tolerance)) - 2, int(np.ceil(tolerance)) + 3)
            xy = np.rint(target[:, None] + normal[:, None] * offsets[None, :, None]).astype(int)
            valid = (
                (xy[:, :, 0] >= 0) & (xy[:, :, 0] < rgb.shape[1]) & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < rgb.shape[0])
            ).all(1)
            xy[:, :, 0] = np.clip(xy[:, :, 0], 0, rgb.shape[1] - 1)
            xy[:, :, 1] = np.clip(xy[:, :, 1], 0, rgb.shape[0] - 1)
            pigment = np.array([int(s['stroke'][i : i + 2], 16) for i in (1, 3, 5)])
            ink = np.linalg.norm(rgb[xy[:, :, 1], xy[:, :, 0]] - pigment, axis=2) < 90
            runs = np.sum(np.diff(np.pad(ink.astype(int), ((0, 0), (1, 1))), axis=1) == 1, axis=1)
            single = float(np.mean(runs[valid] == 1)) if valid.sum() >= 30 else 0.0
            if single >= 0.85:
                matches.append((key, p, single))
        if len(matches) != 1:
            continue
        key, p, single = matches[0]
        drop.extend(r['id'] for r in rows)
        audit.append(
            {
                'arrows': [r['id'] for r in rows],
                'physical_target_id': owner,
                'shape_part': key,
                'shape_owner': p['object_id'],
                'single_source_stroke_fraction': single,
                'reason': 'split_headless_brace_already_represented_by_registered_shape',
            }
        )
    return drop, audit
