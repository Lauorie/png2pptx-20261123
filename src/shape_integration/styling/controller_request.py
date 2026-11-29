"""Ask the model for the style of one unit of parts: what it is shown, and how the reply is checked."""

from typing import Any, Dict, List

import copy
from contextlib import nullcontext
import numpy as np
from ..common import save, sha, digest
from . import rules, views, model
from .geometry import closed, raster, bounds
from .export import pattern
from .native_stroke import PROTOCOL as NATIVE_PROTOCOL
from .controller_findings import numeric_findings_only


def fixed_fields(line: Dict[str, Any]) -> List[Any]:
    # Ownership delegates computation; critic feedback can request refitting.
    return ['width_px', 'dash', 'dash_pattern_px']


def style_request(
    unit,
    mode,
    revision,
    snapshot,
    feedback_by_key=None,
    *,
    assets,
    evidence,
    excluded,
    fitter,
    folder,
    geoms,
    image,
    options,
    pixel_slots,
    relations,
    runtime,
    source,
    styles,
    supports,
    table,
):
    keys = unit.get('review_keys', unit['keys'])
    shared = unit['kind'] == 'shared_component_style'
    # Stable IDs for the whole compound: a batch owns its answers, but
    # may refer to a foreground face in another batch.
    mapping = {f'P{i}': k for i, k in enumerate(unit.get('context_keys', unit['keys']))}
    # Carry the existing relation decision into the style task that must
    # implement it. Show only intersecting neighbour parts, not an entire
    # large network that would shrink this target in the comparison.
    target_owners = {table[k]['object_id'] for k in keys}
    overlaps = [
        e
        for e in relations.get('effective_edges', [])
        if e['origin'] == 'model' and {e['back'], e['front']} & target_owners
    ]
    neighbours = {oid for e in overlaps for oid in (e['back'], e['front'])} - target_owners
    for k, p in table.items():
        if p['object_id'] in neighbours and any(geoms[k].intersects(geoms[t]) for t in keys):
            mapping.setdefault(f'P{len(mapping)}', k)
    # Batch repeated objects together, but never broadcast one member's
    # semantic colour/fill to its peers. Each displayed ID owns one answer.
    output_mapping = {a: [k] for a, k in mapping.items() if k in keys}
    if mode == 'refine':
        # Accepted neighbours remain visible context, never rewrite targets.
        # Numeric/order findings are handled by their existing owners below.
        output_mapping = {
            a: members
            for a, members in output_mapping.items()
            if members[0] in (feedback_by_key or {}) and not numeric_findings_only(feedback_by_key, members[0])
        }
    root = unit['root'] / revision / f'{mode}_000'
    native_pdf = snapshot['root'] / 'native.pdf' if snapshot else None
    base = snapshot['styles'] if snapshot else styles
    try:
        images, units, frame = views.prepare(
            source,
            table,
            mapping,
            root / 'input',
            options,
            native_pdf=native_pdf,
            assets=assets,
            with_stroke_reference=False,
            context_keys=unit.get('context_keys'),
        )
        focus = {a: m[0] for a, m in output_mapping.items()}
        detail, detail_targets = views.target_details(
            source, table, focus, root / 'detail', frame['source_to_crop_scale'], native_pdf=native_pdf
        )
        images.extend(detail)
        with pixel_slots or nullcontext():
            ranked = (
                rules.ranked_source_colors(
                    image,
                    {k: table[k] for k in keys},
                    lambda k: excluded(k, base),
                    options['color_candidate_limit'],
                    separate_roles=options.get('color_roles_enabled', False),
                )
                if mode == 'select'
                else None
            )
    except Exception as exc:
        save(root / 'input_error.json', {'mapping': mapping, 'error': str(exc)})
        return {
            k: {'value': None, 'error': 'input_error: ' + str(exc), 'path': str(root.relative_to(folder))} for k in keys
        }
    if ranked is not None:
        save(root / 'color_candidates.json', ranked)
    sam_views = {}
    if mode == 'critic' and options.get('sam_visual_pattern'):
        # Reuse existing tiles in the existing critic, not another model
        # round. Bound image count; remaining ambiguous parts retain the
        # existing conditional observation path.
        uncertain = [
            k
            for k in keys
            if base[k].get('stroke')
            and k in supports
            and (
                not evidence[k]['line'].get('dash_reliable') or evidence[k]['line'].get('pattern_sam_rgb_conflicts', 0)
            )
        ]
        for key in uncertain[:3]:
            alias = next(a for a, k in mapping.items() if k == key)
            extra, audit = views.sam_pattern_views(fitter.evidence, key, root / 'sam_views' / alias, limit=1)
            images.extend([(alias + ': ' + label, path) for label, path in extra])
            if audit:
                sam_views[key] = digest(audit)
    scale = frame['source_to_crop_scale']
    targets = []
    table_view = {a: table[k] for a, k in mapping.items()}
    for alias, members in output_mapping.items():
        key = members[0]
        line = evidence[key]['line']
        target = {
            'id': alias,
            'closed': closed(table[key]),
            'kind': table[key]['kind'],
            'contour': views.contour_identity(table[key]),
            'source_bbox': list(bounds(table[key])),
        }
        if alias in detail_targets:
            target['detail_card'] = detail_targets[alias]
        if table[key]['kind'] == 'cylinder':
            target['native_primitive'] = 'cylinder'
            target['native_geometry_scope'] = (
                'Complete body and top rim seam; a separate ellipse, if present, is the independently styled top face.'
            )
        if mode != 'critic' and target['closed'] and evidence[key].get('fill_candidates'):
            # References for selection/correction only. The critic judges
            # source/render pixels independently of this fallible sampler.
            target['source_interior_rgb'] = {
                'colors': evidence[key]['fill_candidates'][:3],
                'purity': evidence[key].get('evidence', {}).get('fill_purity'),
                'rule': 'Fallible samples inside fitted geometry, possibly including foreground '
                'or background. Decide fill from visible CLEAN regions of this part; '
                'neither RGB rank nor SAM mask overrides visual ownership.',
            }
        if ranked and key in ranked.get('part_colors', {}):
            target['source_color_roles'] = ranked['part_colors'][key]
        if shared:
            target['similar_components'] = [a for a in mapping if a != alias]
        if mode in ('select', 'refine'):
            fixed = fixed_fields(line)
            target['numeric_owner'] = {'method': NATIVE_PROTOCOL, 'fields': fixed, 'critic_can_request_refit': True}
            table_view[alias] = {**table[key], '_fixed': fixed}
        if mode == 'refine':
            shown = copy.deepcopy(base[key])
            effective = pattern(shown)
            if effective:
                shown['dash_pattern_px'] = effective
            target['previous_style'] = {k: shown[k] for k in ('fill', 'stroke')}
            if 'fill_opacity' in shown:
                target['previous_style']['fill_opacity'] = shown['fill_opacity']
            target['numeric_refit_feedback'] = (feedback_by_key or {}).get(key, [])
        if mode == 'critic':
            # Parameters without lengths: the critic judges pixels, not numbers.
            target['current_style'] = {k: base[key][k] for k in ('fill', 'stroke', 'dash')}
            if 'fill_opacity' in base[key]:
                target['current_style']['fill_opacity'] = base[key]['fill_opacity']
            # Sample agreement describes the estimator's source profiles,
            # not whether the PPT matches. Keep it in line diagnostics;
            # exposing it here caused visible defects to be dismissed.
        gradients = [f for f in evidence[key]['candidates']['fills'] if isinstance(f, dict)]
        if mode == 'select' and gradients:
            target['gradient_candidates'] = gradients
        targets.append(target)
    feedback = None
    if mode == 'refine':
        feedback = [
            {
                'id': alias,
                'problems': list({digest(p): p for k in members for p in (feedback_by_key or {}).get(k, [])}.values()),
            }
            for alias, members in output_mapping.items()
            if any((feedback_by_key or {}).get(k) for k in members)
        ]
    colors = [entry['color'] for entry in ranked['colors']] if ranked else []
    p = model.prompt(mode, targets, units, feedback=feedback, color_candidates=colors)
    p['overlap_context'] = [
        {
            'back': e['back'],
            'front': e['front'],
            'back_parts': [a for a, k in mapping.items() if table[k]['object_id'] == e['back']],
            'front_parts': [a for a, k in mapping.items() if table[k]['object_id'] == e['front']],
        }
        for e in overlaps
    ]
    p['context_ids'] = list(mapping)
    if mode == 'critic' and unit.get('review_keys') is not None:
        p['read_only_context_targets'] = [alias for alias, key in mapping.items() if key not in keys]
        p['context_rule'] = (
            'All original source and complete object geometry stay visible. Only targets need verdicts; other IDs remain read-only context.'
        )
    if sam_views:
        p['sam_visual_targets'] = [a for a, k in mapping.items() if k in sam_views]
    if ranked and 'fill_colors' in ranked:
        p['source_color_roles'] = {k: ranked[k] for k in ('fill_colors', 'stroke_colors', 'role_rule')}
    save(
        root / 'job.json',
        {
            'mapping': mapping,
            'output_mapping': output_mapping,
            'unit_kind': unit['kind'],
            'prompt': p,
            'geometry_digest': digest({k: table[k] for k in keys}),
            'render_snapshot': str(snapshot['root'].relative_to(folder)) if snapshot else None,
            'render_sha256': frame['rendered_source']['sha256'] if native_pdf else None,
            'rendered_source': frame['rendered_source'],
            'frame_sha256': sha(root / 'input/frame.json'),
        },
    )
    try:
        res = model.ask(
            runtime,
            root / 'calls',
            mode,
            p,
            images,
            list(output_mapping),
            table_view or {a: table[m[0]] for a, m in output_mapping.items()},
            options,
            source_to_crop_scale=scale,
        )
    except Exception as exc:
        res = {'valid': {}, 'errors': {a: str(exc) for a in output_mapping}}
    for alias, value in res['valid'].items():
        key = mapping[alias]
        if value.get('expected_line_pattern') and key in sam_views:
            value['sam_visual_evidence'] = sam_views[key]
        if 'behind' in value:
            value['_behind_parts'] = [mapping[a] for a in value.pop('behind')]
        if 'in_front_of' in value:
            value['_front_parts'] = [mapping[a] for a in value.pop('in_front_of')]
    return {
        k: {
            'value': copy.deepcopy(res['valid'].get(a)),
            'error': res['errors'].get(a),
            'path': str(root.relative_to(folder)),
        }
        for a, members in output_mapping.items()
        for k in members
    }


def style_lookup(geometry, *, image):
    if geometry.is_empty:
        return None
    b = [int(v) for v in geometry.bounds]
    box = [max(0, b[0] - 1), max(0, b[1] - 1), min(image.width, b[2] + 2), min(image.height, b[3] + 2)]
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    mask = raster(geometry, box)

    def blocked(xy: np.ndarray) -> np.ndarray:
        x = np.rint(xy[:, 0]).astype(int) - box[0]
        y = np.rint(xy[:, 1]).astype(int) - box[1]
        ok = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
        out = np.zeros(len(xy), bool)
        out[ok] = mask[y[ok], x[ok]]
        return out

    return blocked
