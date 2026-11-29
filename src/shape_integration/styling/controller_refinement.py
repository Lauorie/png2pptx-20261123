"""What a review round changes: which units to review again, and how a refinement is committed or rolled back."""

from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

import copy
import numpy as np
from PIL import Image
from shapely.geometry import box as shape_box
from .geometry import raster, bounds


def resolve_pattern_consensus(
    styles: Dict[str, Any], checks: Dict[str, Any], evidence: Dict[str, Any]
) -> Dict[str, Any]:
    """Use an existing measurement only when the last source review agrees."""
    changes = {}
    for key, check in checks.items():
        value = check.get('value') or {}
        expected = value.get('expected_line_pattern')
        line = evidence.get(key, {}).get('line', {})
        if (
            value.get('verdict') != 'revise'
            or value.get('affected_fields') != ['line_pattern']
            or expected not in ('dash', 'dot', 'dash_dot')
            or not line.get('dash_reliable')
            or line.get('dash') != expected
            or styles[key].get('dash') == expected
        ):
            continue
        lengths = line.get('dash_pattern_px', [])
        if len(lengths) != (4 if expected == 'dash_dot' else 2) or any(
            not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0 for v in lengths
        ):
            continue
        changes[key] = {
            'before': copy.deepcopy(styles[key]),
            'source_review': copy.deepcopy(value),
            'measured_pattern': expected,
            'measured_lengths': list(lengths),
        }
        styles[key].update(dash=expected, dash_pattern_px=list(lengths))
        changes[key]['after'] = copy.deepcopy(styles[key])
    return changes


def commit_refinement(
    previous: Dict[str, Any],
    proposed: Dict[str, Any],
    checks: Dict[str, Any],
    visibility_evidence: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, ...]:
    """A correction is provisional until the existing post-edit critic accepts it."""
    result = copy.deepcopy(proposed)
    rejected = []
    for key, old in previous.items():
        if old == proposed[key]:
            continue
        check = checks.get(key, {}).get('value') or {}
        # Changed-pixel MAE also measures contour displacement and newly exposed
        # neighbours. Keep it as diagnostics rather than a second paint judge.
        if (
            check.get('verdict') not in ('accept', 'revise')
            or check.get('verdict') == 'revise'
            and not check.get('affected_fields')
        ):
            result[key] = copy.deepcopy(old)
            rejected.append(key)
        elif check.get('verdict') == 'revise':
            fields = {
                'fill': ('fill', 'fill_opacity'),
                'gradient': ('fill', 'fill_opacity'),
                'stroke_presence': ('stroke', 'width_px', 'dash', 'dash_pattern_px'),
                'stroke_color': ('stroke',),
                'stroke_width': ('width_px',),
                'line_pattern': ('dash', 'dash_pattern_px'),
                'occlusion': (),
            }
            presence_accepted = (old.get('stroke') is None) != (
                proposed[key].get('stroke') is None
            ) and 'stroke_presence' not in check['affected_fields']
            for field in check['affected_fields']:
                # An outline that was accepted as newly present or newly absent
                # leaves the other style without a colour, width or pattern to
                # return to: a present outline of the old width 0 is not a style.
                if presence_accepted and field in ('stroke_color', 'stroke_width', 'line_pattern'):
                    continue
                # A confirmed category correction must not disappear because
                # its new dash/gap lengths still need refinement. The old
                # category's lengths cannot supply a valid numerical rollback.
                if (
                    field == 'line_pattern'
                    and (
                        check.get('expected_line_pattern') == proposed[key].get('dash')
                        or (
                            old.get('dash') == 'solid'
                            and check.get('expected_line_pattern') in ('dash', 'dot', 'dash_dot')
                            and proposed[key].get('dash') in ('dash', 'dot', 'dash_dot')
                        )
                    )
                    and old.get('dash') != proposed[key].get('dash')
                ):
                    # A dot/short-dash dispute still confirms visible gaps.
                    # Preserve that correction instead of reverting to the
                    # contradicted continuous line. The verdict stays revise.
                    continue
                for name in fields[field]:
                    if name in old:
                        result[key][name] = copy.deepcopy(old[name])
                    else:
                        result[key].pop(name, None)
            if result[key] != proposed[key]:
                rejected.append(key)
    return result, rejected


def visibility_changes(
    source: Path,
    before: Path,
    after: Path,
    previous: Dict[str, Any],
    proposed: Dict[str, Any],
    geometries: Dict[str, Any],
) -> Dict[str, Any]:
    """Report transparency-related pixel differences in existing renders.

    Only changed pixels inside a face whose opacity was reduced participate.
    This diagnostic includes contour errors and changes in exposed neighbours;
    the existing source critic decides whether the paint correction commits.
    """
    keys = [
        k
        for k, old in previous.items()
        if isinstance(old.get('fill'), str)
        and (proposed[k].get('fill') is None or proposed[k].get('fill_opacity', 1) < old.get('fill_opacity', 1))
    ]
    if not keys:
        return {}
    images = []
    for path in (source, before, after):
        with Image.open(path) as im:
            images.append(np.asarray(im.convert('RGB')))
    if any(im.shape != images[0].shape for im in images):
        raise ValueError('Visibility comparison grids differ')
    h, w = images[0].shape[:2]
    result = {}
    for key in keys:
        geom = geometries[key]
        if geom.is_empty or geom.area <= 0:
            continue
        b = geom.bounds
        x0, y0 = max(0, int(b[0])), max(0, int(b[1]))
        x1, y1 = min(w, int(np.ceil(b[2])) + 1), min(h, int(np.ceil(b[3])) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        clean, old, new = [im[y0:y1, x0:x1].astype(float) for im in images]
        inside = raster(geom, [x0, y0, x1, y1])
        changed = (np.linalg.norm(new - old, axis=2) > 24) & inside
        count = int(changed.sum())
        if count < 8:
            continue
        before_error = float(np.linalg.norm(old - clean, axis=2)[changed].mean())
        after_error = float(np.linalg.norm(new - clean, axis=2)[changed].mean())
        result[key] = {
            'changed_pixels': count,
            'before_error': before_error,
            'after_error': after_error,
            'regressed': after_error > before_error * 1.25 + 25,
        }
    return result


def affected_review_units(
    units: List[Any],
    table: Dict[str, Any],
    previous: Dict[str, Any],
    current: Dict[str, Any],
    previous_order: List[Any],
    current_order: List[Any],
) -> Tuple[Any, ...]:
    """Recheck changed targets and actual overlapping paint dependencies.

    Padded whole-object crops are context, not dependencies of every target.
    Keep that full context visible, but request only affected target decisions.
    Shared style groups remain jointly reviewed when any member is affected.
    """
    reordered = {key for index, key in enumerate(previous_order) if current_order[index] != key}
    changed = {key for key in table if previous[key] != current[key] or key in reordered}
    regions = {}
    for key, part in table.items():
        b = bounds(part)
        padding = 2 + max(previous[key].get('width_px') or 0, current[key].get('width_px') or 0) / 2
        regions[key] = shape_box(b[0] - padding, b[1] - padding, b[2] + padding, b[3] + padding)
    touched = changed | {key for key in table if any(regions[key].intersects(regions[peer]) for peer in changed)}
    result = []
    for unit in units:
        keys = [key for key in unit['keys'] if key in touched]
        if not keys:
            continue
        if unit['kind'] == 'shared_component_style':
            keys = list(unit['keys'])
        result.append({**unit, 'review_keys': keys})
    return result, changed, reordered


def order_feedback(key: str, value: Optional[Dict[str, Any]], order: List[Any]) -> Optional[Dict[str, Any]]:
    """Use the existing critic's explicit order, irrespective of style verdict."""
    if not value or value.get('verdict') == 'uncertain':
        return value
    rank = {k: i for i, k in enumerate(order)}
    pairs = [(key, p) for p in value.get('_behind_parts', ())] + [(p, key) for p in value.get('_front_parts', ())]
    if not any(a in rank and b in rank and rank[a] > rank[b] for a, b in pairs):
        return value
    return {
        **value,
        'verdict': 'revise',
        'affected_fields': list(dict.fromkeys([*value.get('affected_fields', []), 'occlusion'])),
        'rendered_difference': value.get('rendered_difference')
        or 'Explicit source order differs from the supplied PPT order.',
        'suggestion': value.get('suggestion') or 'Apply the named source order without changing geometry or colour.',
    }
