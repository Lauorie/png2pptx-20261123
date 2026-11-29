"""Source identities precede branch matching; native paths remain the edit units.

Only shape-led linework is in scope. Source inspection is cached independently
of predictions. A local batch replaces many pairwise votes, and every candidate
receives an explicit receipt, including those left outside the shape scope.
"""

from typing import Any, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .compose import selection_subset, subset, merge
from .handoff import json_part_id
from .source_inventory import bounds, scopes, summary, validate_inventory  # noqa: F401  older modules import them from here
from .source_mapping_validation import validate_mapping  # noqa: F401  older modules import them from here
from .source_mapping import detail_coordinates, merge_mapping_receipt, select_mapping  # noqa: F401  older modules import them from here
import functools
from .source_review_scope import PROTOCOL, review_scope, review_scope_safely  # noqa: F401  older modules import them from here


def review_scopes(*, assets: Any, clean: Any, image_contains: Any, rows: Any, scene: Dict[str, Any]) -> Tuple[Any, Any]:
    """Split the rows into the regions to review and the rows outside every shape or image scope."""
    regions, outside = scopes(rows, clean.size, scene)
    # Image replacement proposals are candidates, never a pre-review delete.
    # Review only the proposed native users; other arrow-only content remains
    # outside shape/image ownership and travels unchanged into the union.
    for asset_index, asset in enumerate(assets):
        if asset.get('role') == 'background':
            continue
        proposed = set(asset.get('replace_arrows', []))
        selected = [r for r in outside if r['key'] in proposed or image_contains(r, asset)]
        if not selected:
            continue
        b = np.array(asset['source_box_half_open'], float)
        rb = np.array([bounds(r) for r in selected])
        q = np.r_[
            np.maximum(0, np.minimum(b[:2], rb[:, :2].min(0)) - 16),
            np.minimum(clean.size, np.maximum(b[2:], rb[:, 2:].max(0)) + 17),
        ]
        regions.append({'id': 'image_scope_%03d' % asset_index, 'box': q, 'rows': selected, 'context_keys': set()})
        used = {r['id'] for r in selected}
        outside = [r for r in outside if r['id'] not in used]
    for region in regions:
        keys = {key for row in region['rows'] for key in row.get('endpoint_nodes', ()) if key in scene['parts']}
        region['context_keys'] = keys
        boxes = [np.asarray(scene['parts'][key]['bbox_2d'], float) for key in keys]
        if boxes:
            boxes = np.asarray(boxes)
            region['box'] = np.r_[
                np.maximum(0, np.minimum(region['box'][:2], boxes[:, :2].min(0) - 8)),
                np.minimum(clean.size, np.maximum(region['box'][2:], boxes[:, 2:].max(0) + 9)),
            ]
    return outside, regions


def review(scene, styles, rows, source, shape_pptx, arrow_pptx, folder, runtime, *, assets=(), texts=()):
    from shape_integration.common import save
    from shape_integration.styling.export import render_native
    from .quality_choice import apply_choices

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        clean = im.convert('RGB')
    from .source_ellipsis import observe as observe_punctuation

    punctuation = observe_punctuation(clean, texts)
    rows = [dict(r) for r in rows]
    for row in rows:
        context = []
        for mark in punctuation:
            xy = np.array([d['center'] for d in mark['dots']])
            diam = max(d['diameter'] for d in mark['dots'])
            for side, p in enumerate(row['points'][[0, -1]]):
                if np.all(p >= xy.min(0) - diam) and np.all(p <= xy.max(0) + diam):
                    context.append({'endpoint': side, 'role': 'source_punctuation', 'text_id': mark['text_id']})
        if context:
            row['source_endpoint_context'] = context
    from .source_line_bundles import resolve as resolve_pixel_bundles

    all_rows = rows
    from .image_line_scope import resolve as resolve_image_interiors, contained as image_contains

    image_interiors = resolve_image_interiors(rows, assets)
    save(
        folder / 'source_image_interiors.json',
        {**image_interiors, 'claimed_ids': sorted(image_interiors['claimed_ids'])},
    )
    rows = [r for r in rows if r['id'] not in image_interiors['claimed_ids']]
    from .source_straight_routes import resolve as resolve_straight_routes

    straight_routes = resolve_straight_routes(rows, clean)
    save(
        folder / 'source_straight_routes.json',
        {**straight_routes, 'claimed_ids': sorted(straight_routes['claimed_ids'])},
    )
    rows = [r for r in rows if r['id'] not in straight_routes['claimed_ids']]
    pixel_bundles = resolve_pixel_bundles(scene, rows, clean)
    save(folder / 'source_pixel_bundles.json', {**pixel_bundles, 'claimed_ids': sorted(pixel_bundles['claimed_ids'])})
    rows = [r for r in rows if r['id'] not in pixel_bundles['claimed_ids']]
    outside, regions = review_scopes(assets=assets, clean=clean, image_contains=image_contains, rows=rows, scene=scene)
    choices = [*image_interiors['choices'], *straight_routes['choices'], *pixel_bundles['choices']]
    receipts = [*image_interiors['receipts'], *straight_routes['receipts'], *pixel_bundles['receipts']]
    unresolved = [
        {
            **obj,
            'status': 'incomplete',
            'kind': 'native_source_alignment',
            'candidate_ids': [m['candidate_id'] for m in obj['selected_members']],
            'keep_ids': [m['candidate_id'] for m in obj['selected_members']],
            'reason': 'Source identity is known; the selected input geometry remains displaced',
        }
        for obj in pixel_bundles['source_objects']
        if obj['native_alignment_status'] != 'aligned'
    ]
    calls = 0
    assets = [a for a in assets if a.get('role') != 'background']
    shared_native = {}
    if regions:
        from .native_line_views import render as render_line_views

        try:
            shared_native = render_line_views(
                scene, styles, all_rows, shape_pptx, arrow_pptx, source, folder / 'shared_native_views', render_native
            )
        except (ValueError, RuntimeError) as exc:
            save(
                folder / 'shared_native_failure.json', {'error': str(exc), 'fallback': 'bounded_per_scope_native_views'}
            )
        save(
            folder / 'native_view_reuse.json',
            {
                'source_scopes': len(regions),
                'branch_renders': len(shared_native),
                'native_geometry_rebuilt': False,
                'source_led_node_context': True,
            },
        )

    work = functools.partial(
        review_scope,
        arrow_pptx=arrow_pptx,
        assets=assets,
        clean=clean,
        folder=folder,
        image_contains=image_contains,
        punctuation=punctuation,
        render_native=render_native,
        runtime=runtime,
        save=save,
        scene=scene,
        shape_pptx=shape_pptx,
        shared_native=shared_native,
        styles=styles,
    )

    workers = max(1, min(4, int(getattr(runtime, 'config', {}).get('source_scope_workers', 2))))

    safe_work = functools.partial(review_scope_safely, folder=folder, save=save, work=work)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for c, r, u, n in pool.map(safe_work, regions):
            choices.extend(c)
            receipts.extend(r)
            unresolved.extend(u)
            calls += n
    from .source_line_coverage import guard as guard_source_coverage

    native_arrays = {}
    for branch, path in shared_native.items():
        with Image.open(path) as opened:
            native_arrays[branch] = np.asarray(opened.convert('RGB'))
    choices, coverage_guards = guard_source_coverage(all_rows, choices, clean, native_views=native_arrays)
    unresolved.extend({**row, 'kind': 'replacement_coverage', 'status': 'incomplete'} for row in coverage_guards)
    result = apply_choices(all_rows, choices)
    accounted = {key for choice in choices for key in choice['candidate_ids']}
    live = {key for choice in choices for key in choice['keep_ids']}
    for receipt in receipts:
        key = receipt.get('candidate_id')
        if key in accounted:
            receipt['proposed_removed'] = receipt.get('removed')
            receipt['removed'] = key not in live
        if 'candidate_ids' in receipt and 'keep_ids' in receipt:
            receipt['proposed_keep_ids'] = list(receipt['keep_ids'])
            receipt['keep_ids'] = [key for key in receipt['candidate_ids'] if key in live]
    outside_receipts = [
        {'candidate_id': r['id'], 'classification': 'outside_shape_scope', 'removed': False} for r in outside
    ]
    outside_receipts += [
        {'candidate_id': r['id'], 'classification': 'face_boundary_context', 'removed': False}
        for r in rows
        if r['layer'] == 'shape' and 'segment' in r
    ]
    result.update(
        protocol=PROTOCOL,
        source_object_ownership=True,
        ordinary_line_owner='source_objects',
        branch_choices=choices,
        source_receipts=receipts + outside_receipts,
        source_only_candidates=[u for u in unresolved if 'id' in u and not u.get('candidate_ids')],
        unresolved_source_objects=unresolved,
        model_calls=calls,
        reviewed_pairs=0,
        line_ownership_complete=not unresolved and not outside,
        failed_components=[u for u in unresolved if u.get('kind') == 'scope_review_failed'],
        source_coverage_guards=coverage_guards,
        source_pixel_bundles=pixel_bundles['source_objects'],
        source_straight_routes=straight_routes['source_objects'],
        source_image_interiors=image_interiors['source_objects'],
        reviewed_arrow_names=sorted(
            {r['key'] for region in regions for r in region['rows'] if r['layer'] == 'arrows'}
            | {
                r['key']
                for r in all_rows
                if r['layer'] == 'arrows'
                and r['id']
                in pixel_bundles['claimed_ids'] | straight_routes['claimed_ids'] | image_interiors['claimed_ids']
            }
        ),
    )
    save(folder / 'audit.json', result)
    return result
