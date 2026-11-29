"""Steps of styling one figure: fit a style key, apply it, render the result."""

from typing import Any, Dict, Optional, Sequence

import copy
import time
from contextlib import nullcontext
from ..common import save, digest
from . import occlusion
from .export import export
from .live import publish
from .width_limit import limit as limit_width
from .stroke_fit import fit as fit_stroke


def observed_order(
    table: Dict[str, Any],
    geoms: Dict[str, Any],
    relations: Dict[str, Any],
    key: str,
    behind: Sequence[Any] = (),
    in_front_of: Sequence[Any] = (),
    origin: str = 'critic',
    *,
    scene: Optional[Dict[str, Any]] = None,
) -> bool:
    """Apply a part observation only to its named parts, including across owners."""
    before = copy.deepcopy((relations.get('internal_model_edges', []), relations.get('cross_part_model_edges', [])))
    edges = list(relations.get('internal_model_edges', []))
    for back, front in [(key, p) for p in behind] + [(p, key) for p in in_front_of]:
        if back == front or not geoms[back].intersects(geoms[front]):
            continue
        back_owner, front_owner = table[back]['object_id'], table[front]['object_id']
        if back_owner != front_owner:
            cross = [e for e in relations.get('cross_part_model_edges', []) if (e['back'], e['front']) != (front, back)]
            if not any((e['back'], e['front']) == (back, front) for e in cross):
                cross.append({'back': back, 'front': front, 'origin': origin})
            relations['cross_part_model_edges'] = cross
            continue
        enclosure = table[front]['kind'] in ('rectangle', 'rounded_rectangle', 'ellipse')
        if enclosure and geoms[front].area > geoms[back].area and geoms[front].covers(geoms[back]):
            relations.setdefault('rejected_internal_orders', []).append(
                {'back': back, 'front': front, 'origin': origin, 'reason': 'contained_part_behind_own_container'}
            )
            continue
        edges = [e for e in edges if (e['back'], e['front']) != (front, back)]
        if not any((e['back'], e['front']) == (back, front) for e in edges):
            edges.append({'back': back, 'front': front, 'origin': origin})
    relations['internal_model_edges'] = edges
    return before != (relations.get('internal_model_edges', []), relations.get('cross_part_model_edges', []))


def fit_style_key(
    key,
    value,
    feedback=None,
    *,
    confirmed_patterns,
    evidence,
    excluded,
    fitter,
    lookup,
    pixel_slots,
    source_patterns,
    styles,
    visual_pattern_feedback,
):
    """Fit the native style of one part against the source pixels."""
    feedback = list(feedback or [])
    if key in visual_pattern_feedback and not any(r.get('sam_visual_evidence') for r in feedback):
        feedback.append(visual_pattern_feedback[key])
    previous_confirmed = key in confirmed_patterns
    previous = confirmed_patterns.get(key, {'dash': 'solid'})
    value = {**value, 'dash': previous['dash']}
    value.pop('dash_pattern_px', None)
    if previous.get('dash_pattern_px'):
        value['dash_pattern_px'] = previous['dash_pattern_px']
    if feedback and value.get('width_px') is None and any(row.get('expected_stroke_width') for row in feedback):
        value['width_px'] = styles[key].get('width_px')
    with pixel_slots or nullcontext():
        hidden = excluded(key, styles)
        fitted, line = fitter.fit(
            key,
            value,
            feedback=feedback,
            excluded=lookup(hidden),
            visibility_id=digest(hidden.wkb_hex),
            source_pattern=source_patterns.get(key),
        )
    evidence[key]['line'] = line
    if line.get('dash_reliable') or line.get('pattern_origin') in (
        'critic_category_with_unknown_numeric_pattern',
        'glm_sam_rgb_visual_observation',
        'critic_source_render_observation',
        'source_style_with_conflicting_numeric_pattern',
    ):
        confirmed_patterns[key] = {
            field: copy.deepcopy(fitted[field]) for field in ('dash', 'dash_pattern_px') if field in fitted
        }
    line['pattern_prior_origin'] = 'confirmed_result' if previous_confirmed else 'unconfirmed_default'
    return fitted


def apply_style(
    unit,
    results,
    origin,
    feedback=None,
    *,
    excluded,
    fit_key,
    fitter,
    floor,
    geoms,
    lookup,
    pixel_slots,
    records,
    relations,
    scene,
    source_patterns,
    styles,
    table,
):
    """Shared semantics, independent per-member numerical fits."""
    before = {k: copy.deepcopy(styles[k]) for k in unit['keys']}
    previous_order = copy.deepcopy((relations.get('internal_model_edges', []), relations.get('edges', [])))
    for key, result in results.items():
        value = result['value']
        if value is None:
            continue
        value = copy.deepcopy(value)
        if origin in ('model_selection', 'model_refine') and value.get('dash') in (
            'solid',
            'dash',
            'dot',
            'dash_dot',
        ):
            source_patterns[key] = value['dash']
        behind = value.pop('_behind_parts', None)
        if behind is not None and origin == 'model_selection':
            observed_order(table, geoms, relations, key, behind=behind, origin=origin, scene=scene)
        if value.get('issue'):
            records[key].setdefault('issues', []).append(value['issue'])
        with pixel_slots or nullcontext():
            value, audit = fitter.supported_stroke_colour(
                [key], value, excluded=lookup(excluded(key, styles)), paint=styles
            )
        if audit:
            records[key]['history'].append({'stage': 'source_stroke_colour_validation', 'origin': origin, **audit})
        styles[key] = fit_key(key, value, (feedback or {}).get(key))
        records[key]['origin'] = origin
    floor(unit['keys'], origin)
    return any(before[k] != styles[k] for k in unit['keys']) or previous_order != (
        relations.get('internal_model_edges', []),
        relations.get('edges', []),
    )


def render_style(
    tag,
    *,
    elapsed,
    folder,
    geoms,
    image,
    options,
    records,
    relations,
    render_slots,
    scene,
    snapshots,
    source,
    styles,
    table,
):
    """Render the scene with the current styles and keep the snapshot under a name."""
    stage_start = time.monotonic()
    # Apply before both rendering and critic; the saved style is exactly
    # what PowerPoint displays. A cap leaves every thinner width untouched.
    for key in styles:
        styles[key], capped = limit_width(styles[key], image.width, options)
        if capped:
            records[key]['history'].append({'stage': 'maximum_stroke_width', 'revision': tag, **capped})
        styles[key], dropped = fit_stroke(styles[key], geoms[key].bounds)
        if dropped:
            records[key]['history'].append({'stage': 'outline_wider_than_part', 'revision': tag, **dropped})
    relations.update(
        occlusion.order_internal_by_paint(
            scene, table, relations, styles, geoms, options['geometry_tolerance_px'], source=image
        )
    )
    save(folder / 'occlusion.json', relations)
    snapshot = {
        'root': folder / 'snapshots' / f'snapshot_{len(snapshots):02d}_{tag}_{digest(styles)[:12]}',
        'styles': copy.deepcopy(styles),
        'order': list(relations['flat_order']),
        'internal_model_edges': copy.deepcopy(relations.get('internal_model_edges', [])),
    }
    save(snapshot['root'] / 'styles.json', snapshot['styles'])
    export(scene, snapshot['styles'], relations, snapshot['root'], source, options, render_slots)
    save(snapshot['root'] / 'calibration.json', {'enabled': False, 'reason': 'replaced_by_line_measurement'})
    publish(folder, snapshot['root'], len(snapshots))
    snapshots.append(snapshot)
    elapsed('render_' + tag, stage_start)
    return snapshot
