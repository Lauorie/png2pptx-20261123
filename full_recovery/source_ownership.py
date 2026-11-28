"""Source identities precede branch matching; native paths remain the edit units.

Only shape-led linework is in scope. Source inspection is cached independently
of predictions. A local batch replaces many pairwise votes, and every candidate
receives an explicit receipt, including those left outside the shape scope.
"""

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

PROTOCOL = 'source_object_native_ownership.15'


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

    def work(region):
        local = folder / region['id']
        local.mkdir(parents=True, exist_ok=True)
        box = tuple(np.rint(region['box']).astype(int))
        crop = clean.crop(box)
        factor = min(3.0, 1600 / max(crop.size))
        if max(crop.size) * factor < 900:
            factor = 900 / max(crop.size)
        size = tuple(max(2, round(v * factor)) for v in crop.size)
        scale = np.array(size) / np.array(crop.size)
        crop.resize(size, Image.Resampling.LANCZOS).save(local / 'source.png')
        asset_meta = []
        for asset in assets:
            b = np.asarray(asset['source_box_half_open'], float)
            if np.any(b[:2] > box[2:]) or np.any(np.asarray(box[:2]) > b[2:]):
                continue
            visible = np.clip((b - np.tile(box[:2], 2)) * np.tile(scale, 2), 0, np.tile(np.asarray(size) - 1, 2))
            asset_meta.append(
                {
                    'id': asset['id'],
                    'bbox': visible.round(2).tolist(),
                    'ownership_boundary': 'measured enclosure interior'
                    if asset.get('native_enclosure')
                    else 'registered source region',
                }
            )
        asset_ids = {a['id'] for a in asset_meta}
        source_kinds = 'line|arrow|bundle|frame|uncertain' + ('|image_content' if asset_ids else '')
        inventory_prompt = {
            'protocol': PROTOCOL,
            'task': 'Define physical SOURCE line/arrow objects in CLEAN before seeing any recovered geometry.',
            'coordinate_frame': {'size': list(size), 'convention': 'inclusive pixel centers'},
            'image_owned_regions': asset_meta,
            'confirmed_source_punctuation': [
                {
                    'id': m['text_id'],
                    'centers': [((np.array(d['center']) - box[:2] + 0.5) * scale - 0.5).tolist() for d in m['dots']],
                }
                for m in punctuation
                if any(
                    np.all(np.array(d['center']) >= box[:2]) and np.all(np.array(d['center']) <= box[2:])
                    for d in m['dots']
                )
            ],
            'rules': [
                (
                    'Image ownership is available only for the listed registered asset IDs.'
                    if asset_ids
                    else 'There are NO registered image-owned regions in this view. Allowed kinds are line, arrow, bundle, frame and uncertain. Native diagram pixels are not an image asset; never return image_content or an invented asset ID.'
                ),
                'Read original pixels only. Count and identify visible connections, their actual ends/heads, occlusion and genuinely parallel paths. Do not infer all-to-all links, symmetry or uniform spacing.',
                'Count only physically drawn connections. An ellipsis denotes omitted logical instances, not uncertainty about independently visible wires. Enumerate each visible member separately; one list item must describe one physical connection, never a whole group.',
                'A dashed stroke and visible pieces separated by opaque nodes still belong to their source connection. Crossing does not imply connection.',
                'A bundle contains parallel physical paths between the SAME two source attachments, with their exact visible_count and member order. Different endpoint pairs or different member counts need separate source IDs, even in a repeated network. Never invent uniform counts. Ordinary frames, face boundaries and punctuation are context.',
                'A line/arrow ID represents ONE physical connection. For an exact bundle enumerate members with concrete visible source descriptions. When crossings/occlusion prevent counting, return count_status=uncertain, visible_count=null and members=[]. Never derive a count by multiplying node counts, architectural expectation or symmetry.',
                'Image-owned internal linework stays inside its image asset; identify it as image_content with the supplied asset_id. External connections remain separate and must meet the actual source boundary.',
                'Confirmed punctuation is context, never an omitted neuron. Do not infer paths converging to it from network architecture; inspect whether the original actually has those paths.',
                'A bbox is a locator only. Describe source paths and attachments, not a fitted curve. Mark ambiguity instead of guessing.',
            ],
            'output': {
                'objects': [
                    {
                        'id': 'S1',
                        'kind': source_kinds,
                        'bbox': [0, 0, size[0] - 1, size[1] - 1],
                        'visible_count': 1,
                        'count_status': 'exact|uncertain',
                        'members': [],
                        'description': 'visible paths, direction, attachments and occlusion',
                        'asset_id': '',
                    }
                ],
                'uncertain': [],
            },
        }
        observer = runtime.for_stage(reasoning_effort='low') if hasattr(runtime, 'for_stage') else runtime
        inventory = observer.call(
            local / 'source_calls',
            'inventory',
            'Observe SOURCE before predictions. Return only the requested JSON.',
            inventory_prompt,
            [('CLEAN SOURCE: no recovered paths', local / 'source.png')],
            lambda d: validate_inventory(d, size, asset_ids, allow_partial=True),
            16384,
        )
        save(local / 'source_objects_initial.json', inventory)
        save(local / 'source_objects.json', inventory)
        members = sorted(region['rows'], key=lambda r: (r['layer'], r['id']))
        aliases = {f'C{i + 1}': row for i, row in enumerate(members)}
        context_keys = [
            k
            for k, p in scene['parts'].items()
            if p.get('status') == 'ok'
            and p.get('kind') in ('ellipse', 'rectangle', 'rounded_rectangle')
            and (styles.get(k, {}).get('fill') or k in region['context_keys'])
            and not (
                np.any(np.asarray(p['bbox_2d'])[:2] > box[2:])
                or np.any(np.asarray(box[:2]) > np.asarray(p['bbox_2d'])[2:])
            )
        ]
        context = None
        if context_keys:
            context = local / 'nodes.pptx'
            subset(shape_pptx, context, [scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in context_keys])
        images = [('Frozen CLEAN source objects', local / 'source.png')]
        for branch, pptx in [('shape', shape_pptx), ('arrows', arrow_pptx)]:
            selected = [r for r in members if r['layer'] == branch]
            if not selected:
                continue
            if branch in shared_native:
                preview = shared_native[branch]
            else:
                target = local / (branch + '.pptx')
                selection_subset(pptx, target, selected)
                if context is not None:
                    shown = local / (branch + '_with_nodes.pptx')
                    merge(target, [('same_nodes', context)], shown)
                    target = shown
                preview = render_native(target, local / (branch + '_render'), scene['source_size'], 180)
            with Image.open(preview) as im:
                native = im.convert('RGB').crop(box).resize(size, Image.Resampling.LANCZOS)
            native.save(local / (branch + '_native.png'))
            images.append(
                (branch.upper() + ': actual native paths with the same nodes', local / (branch + '_native.png'))
            )
            locator = native.copy()
            draw = ImageDraw.Draw(locator)
            for alias, row in aliases.items():
                if row['layer'] != branch:
                    continue
                point = (row['points'][len(row['points']) // 2] - box[:2] + 0.5) * scale - 0.5
                draw.text(tuple(point), alias, fill='#A00090', stroke_width=1, stroke_fill='white')
            locator.save(local / (branch + '_ids.png'))
            images.append(
                (
                    branch.upper() + ': same native image with candidate ID labels, annotations only',
                    local / (branch + '_ids.png'),
                )
            )
        prompt = {
            'protocol': PROTOCOL,
            'task': 'Match existing native content to each frozen SOURCE object and select its best complete recovery.',
            'source_objects': inventory['objects'],
            'image_owned_regions': asset_meta,
            'candidates': [summary(row, alias, box, scale) for alias, row in aliases.items()],
            'rules': [
                (
                    'Image-owned unassigned content requires one of the supplied existing asset IDs.'
                    if asset_ids
                    else 'There are NO registered image assets in this scope. Unassigned classification must be context, unsupported or uncertain; never image_owned.'
                ),
                'Source identity was defined before these predictions. A displaced, short, long or differently segmented fit may still recover that SAME source object. Prediction overlap, bbox IoU and endpoint distance do not decide identity.',
                'Account for every C exactly once or as a consistent shared user. Never silently ignore an unmatched fit. Do not change geometry, paint, heads or unrelated nodes.',
                'Select native IDs per actual source connection, not a whole winning branch. A bundle may keep several complementary paths, but cannot retain two versions of the same physical path. State how its retained physical shafts account for visible_count; fragments and heads are not extra parallel paths. Verify every member, not a uniform network template.',
                'Bind shaft, open/filled head and attached dot by source identity regardless of M/C command syntax. Keep complementary fragments together; deleting only a shaft must not leave its head.',
                'Prefer complete source-supported endpoints and proper joins over a shorter partial fit. If all fits are inaccurate record incomplete/uncertain, with the usable survivor, instead of reporting resolved.',
                'Inventory kind and unmatched classification are descriptive hints, never deletion authority. Preserve independent boundaries and punctuation. An unmatched duplicate requires duplicate_of with a frozen source_id and its selected surviving candidate_ids (including supplied prior survivors). Without that physical replacement witness the native content stays unresolved. Image-owned duplicates require a registered asset covering the complete native content; never consume its incoming external connections.',
                'For source objects with no supplied recovery return empty candidate_ids/keep_ids and status incomplete. Return a receipt for every frozen S, including frames and image content.',
            ],
            'output': {
                'objects': [
                    {
                        'id': 'S1',
                        'candidate_ids': ['C1', 'C2'],
                        'keep_ids': ['C2'],
                        'status': 'resolved|incomplete|uncertain',
                        'reason': 'source path and unique content',
                    }
                ],
                'unassigned': [
                    {
                        'candidate_id': 'C3',
                        'classification': 'context|unsupported|uncertain' + ('|image_owned' if asset_ids else ''),
                        'asset_id': '',
                        'reason': 'specific source evidence',
                        'duplicate_of': {'source_id': 'S1', 'candidate_ids': ['C2']},
                    }
                ],
            },
        }
        mapping, mapping_calls = select_mapping(
            runtime,
            local,
            prompt,
            images,
            inventory['objects'],
            aliases,
            {a['id']: a for a in assets if a['id'] in asset_ids},
            box,
            scale,
        )
        save(local / 'mapping_initial.json', mapping)
        from .source_external_repair import repair as repair_external_sources

        inventory, mapping, external_calls = repair_external_sources(
            inventory,
            mapping,
            aliases,
            [a for a in assets if a['id'] in asset_ids],
            images,
            clean,
            box,
            scale,
            local / 'external_source_repair',
            observer,
            save,
        )
        save(local / 'source_objects.json', inventory)
        save(local / 'mapping.json', mapping)
        local_choices = []
        local_receipts = []
        issues = []
        for item in mapping['objects']:
            candidate_ids = [aliases[k]['id'] for k in item['candidate_ids']]
            keep_ids = [aliases[k]['id'] for k in item['keep_ids']]
            source_object = next(o for o in inventory['objects'] if o['id'] == item['id'])
            source_kind = source_object['kind']
            witnesses = []
            for witness in item.get('duplicate_witnesses', []):
                removed = witness.get('candidate_id')
                surviving = witness.get('candidate_ids')
                if (
                    item['status'] != 'uncertain'
                    and witness.get('source_id') == item['id']
                    and removed in item['candidate_ids']
                    and removed not in item['keep_ids']
                    and isinstance(surviving, list)
                    and surviving
                    and all(isinstance(k, str) for k in surviving)
                    and set(surviving) <= set(item['keep_ids'])
                ):
                    witnesses.append(
                        {
                            'candidate_id': aliases[removed]['id'],
                            'survivor_ids': [aliases[k]['id'] for k in surviving],
                            'source_object_id': region['id'] + '/' + item['id'],
                        }
                    )
            local_choices.append(
                {
                    'candidate_ids': candidate_ids,
                    'keep_ids': keep_ids,
                    'reason': item['reason'],
                    'source_object_id': region['id'] + '/' + item['id'],
                    'source_kind': source_kind,
                    'source_replacement_witnesses': witnesses,
                    'source_object_selection': {
                        'source_object_id': region['id'] + '/' + item['id'],
                        'physical_source_count': source_object.get('visible_count'),
                        'count_status': source_object.get('count_status', 'exact'),
                        'mapping_status': item['status'],
                        'survivor_ids': keep_ids,
                    },
                }
            )
            local_receipts.append(
                {
                    **item,
                    'id': region['id'] + '/' + item['id'],
                    'source_kind': source_kind,
                    'candidate_ids': candidate_ids,
                    'keep_ids': keep_ids,
                }
            )
            if item['status'] != 'resolved':
                issues.append(local_receipts[-1])
        for item in mapping['unassigned']:
            row = aliases[item['candidate_id']]
            role = item['classification']
            remove = False
            if role == 'image_owned':
                asset = next(a for a in assets if a['id'] == item['asset_id'])
                remove = image_contains(row, asset)
            local_choices.append(
                {
                    'candidate_ids': [row['id']],
                    'keep_ids': [] if remove else [row['id']],
                    'reason': item['reason'],
                    **(
                        {'source_kind': 'image_content', 'asset_id': item['asset_id']}
                        if role == 'image_owned' and remove
                        else {}
                    ),
                }
            )
            local_receipts.append({**item, 'candidate_id': row['id'], 'removed': remove})
            if role in ('uncertain', 'unsupported'):
                issues.append({**local_receipts[-1], 'status': 'uncertain', 'kind': 'unassigned_native_source'})
        save(local / 'receipts.json', local_receipts)
        return local_choices, local_receipts, issues, 1 + mapping_calls + external_calls

    workers = max(1, min(4, int(getattr(runtime, 'config', {}).get('source_scope_workers', 2))))

    def safe_work(region):
        try:
            return work(region)
        except Exception as exc:
            local = folder / region['id']
            local.mkdir(parents=True, exist_ok=True)
            failure = {
                'scope_id': region['id'],
                'status': 'uncertain',
                'kind': 'scope_review_failed',
                'error': str(exc),
                'error_type': type(exc).__name__,
                'candidate_ids': [r['id'] for r in region['rows']],
                'reason': 'No valid source ownership result; all native content in this scope is preserved',
            }
            save(local / 'failure.json', failure)
            retained = [
                {'candidate_ids': [r['id']], 'keep_ids': [r['id']], 'reason': failure['reason']} for r in region['rows']
            ]
            native = [
                {
                    'candidate_id': r['id'],
                    'classification': 'uncertain',
                    'removed': False,
                    'review_status': 'source_review_failed',
                    'reason': str(exc),
                }
                for r in region['rows']
            ]
            calls = sum(1 for _ in local.glob('**/request.json'))
            return retained, native, [failure], calls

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
