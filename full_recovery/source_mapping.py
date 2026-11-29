"""Ask which native parts realise each observed source object, in bounded batches."""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import numpy as np
from PIL import Image, ImageDraw
from .source_mapping_validation import validate_mapping  # noqa: F401  older modules import them from here


def detail_coordinates(content: Dict[str, Any], crop_box: Sequence[Any], size: Sequence[Any]) -> Dict[str, Any]:
    """All model-facing geometry uses the pixels of the supplied detail images.

    Canonical source identities and the parent-view ledger remain unchanged.
    Mapping returns IDs only, so no inverse transform is applied to decisions.
    """
    result = deepcopy(content)
    origin = np.asarray(crop_box[:2], float)
    scale = np.asarray(size, float) / (np.asarray(crop_box[2:]) - origin)

    def points(values):
        return ((np.asarray(values, float) - origin + 0.5) * scale - 0.5).round(4).tolist()

    def bbox(values: List[Any]) -> List[Any]:
        return np.asarray(points(np.asarray(values).reshape(2, 2))).reshape(4).tolist()

    for obj in result['source_objects']:
        obj['bbox'] = bbox(obj['bbox'])
    for candidate in result['candidates']:
        candidate['points'] = points(candidate['points'])
    for asset in result.get('image_owned_regions', []):
        asset['bbox'] = bbox(asset['bbox'])
    for obj in result.get('prior_source_selection', []):
        for candidate in obj['native']:
            candidate['points'] = points(candidate['points'])
    result['coordinate_frame'] = {
        'name': 'displayed_detail',
        'size': list(size),
        'convention': 'inclusive pixel centers',
        'rule': 'All source bboxes and native points below use the supplied detail image pixels. Return canonical IDs only.',
    }
    result['detail_transform'] = {
        'parent_crop_box_half_open': [int(v) for v in crop_box],
        'scale_xy': scale.tolist(),
        'pixel_center_rule': 'detail = (parent - crop_origin + 0.5) * scale - 0.5',
    }
    return result


def merge_mapping_receipt(target: Dict[str, Any], row: Dict[str, Any]) -> None:
    """An uncertain residual batch cannot revoke earlier verified selections."""
    fields = ('candidate_ids', 'keep_ids', 'drop_prior_ids', 'status', 'reason')
    history = target.setdefault(
        'batch_review_statuses', [{key: deepcopy(target[key]) for key in fields if key in target}]
    )
    history.append({key: deepcopy(row[key]) for key in fields if key in row})
    target['candidate_ids'] = list(dict.fromkeys([*target['candidate_ids'], *row['candidate_ids']]))
    kept = [c for c in target['keep_ids'] if c not in row.get('drop_prior_ids', [])]
    target['keep_ids'] = list(dict.fromkeys([*kept, *row['keep_ids']]))
    target.setdefault('duplicate_witnesses', []).extend(row.get('duplicate_witnesses', []))
    statuses = {entry['status'] for entry in history}
    if statuses == {'resolved'}:
        target['status'] = 'resolved'
    elif 'incomplete' in statuses or set(target['candidate_ids']) != set(target['keep_ids']):
        # Each batch was already validated, including its surviving witnesses.
        # New uncertainty preserves its own candidates; it does not silently
        # turn a previous explicit replacement into an invalid group decision.
        target['status'] = 'incomplete'
    else:
        target['status'] = 'uncertain'
    target['reason'] += '; residual: ' + row['reason']


def map_groups(*, aliases: Any, groups: Any, objects: Any, request: Any, runtime: Any) -> Tuple[int, Any]:
    """Ask for the mapping of each group with two workers; return the number of calls and the merged result."""
    calls = 0
    all_results = []
    with ThreadPoolExecutor(
        max_workers=max(1, min(2, int(getattr(runtime, 'config', {}).get('mapping_workers', 2))))
    ) as pool:
        futures = [pool.submit(request, i, targets, keys) for i, (targets, keys) in enumerate(groups)]
        for future in futures:
            all_results.append(future.result())
            calls += 1
    table = {o['id']: dict(o) for result in all_results for o in result['objects']}
    assigned = {k for row in table.values() for k in row['candidate_ids']}
    remaining = [k for k in aliases if k not in assigned]
    # Nothing is excluded because it failed a geometric window: the residual
    # batches see the full frozen source inventory with a bounded native list.
    final_unassigned = {}
    for start in range(0, len(remaining), 48):
        result = request(start // 48, objects, set(remaining[start : start + 48]), residual=True, previous=table)
        calls += 1
        for row in result['objects']:
            if not row['candidate_ids']:
                continue
            target = table[row['id']]
            merge_mapping_receipt(target, row)
        final_unassigned.update({u['candidate_id']: u for u in result['unassigned']})
        all_results.append(result)
    assigned = {k for row in table.values() for k in row['candidate_ids']}
    unassigned = []
    for key in aliases:
        if key in assigned:
            continue
        if key not in final_unassigned:
            raise ValueError('Missing final native receipt: ' + key)
        unassigned.append(final_unassigned[key])
    for key in assigned:
        users = [r for r in table.values() if key in r['candidate_ids']]
        if len({key in r['keep_ids'] for r in users}) > 1:
            for row in users:
                row['keep_ids'] = list(dict.fromkeys([*row['keep_ids'], key]))
                row['status'] = 'incomplete'
                row['reason'] += '; shared native decision conflicted; preserved for source review'
    result = {'objects': list(table.values()), 'unassigned': unassigned}
    return calls, result


def select_mapping(runtime, local, prompt, images, objects, aliases, assets, box, scale):
    """Bound source targets; spatial indexing cannot silently discard a native.

    A final batch accounts for every unassigned native against ALL frozen
    source IDs. Shared native paths keep a conservative conflict receipt.
    """
    mapper = runtime.for_stage(reasoning_effort='low') if hasattr(runtime, 'for_stage') else runtime
    if len(aliases) <= 64 and len(objects) <= 8:
        return mapper.call(
            local / 'mapping_calls',
            'select',
            'Use frozen SOURCE identities. Return only JSON; no architectural inference.',
            prompt,
            images,
            lambda d: validate_mapping(d, objects, aliases, assets, allow_omissions=True),
            24576,
        ), 1
    descriptions = {c['id']: c for c in prompt['candidates']}
    indexed = {}
    for obj in objects:
        b = np.asarray(obj['bbox'], float)
        pad = max(16.0, 0.08 * max(b[2:] - b[:2]))
        eligible = []
        for key, row in aliases.items():
            points = (row['points'] - np.asarray(box[:2]) + 0.5) * scale - 0.5
            fraction = np.mean(np.all((points >= b[:2] - pad) & (points <= b[2:] + pad), axis=1))
            if fraction >= 0.5:
                eligible.append(key)
        indexed[obj['id']] = set(eligible)
    groups = []
    current = []
    included = set()
    for obj in objects:
        union = included | indexed[obj['id']]
        if current and (len(union) > 64 or len(current) >= 4):
            groups.append((current, included))
            current = []
            included = set()
        current.append(obj)
        included |= indexed[obj['id']]
    if current:
        groups.append((current, included))

    def request(
        index: int,
        targets: List[Any],
        keys: Set[Any],
        residual: bool = False,
        previous: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        supplied = dict(list((k, aliases[k]) for k in aliases if k in keys)[:64])
        prior = {k: v['keep_ids'] for k, v in (previous or {}).items()}
        if previous is not None:
            from .stroke_geometry import distances

            fresh = [aliases[k] for k in supplied]
            visible_prior = {}
            for ident, kept in prior.items():
                ranked = []
                for candidate in kept:
                    row = aliases[candidate]
                    score = min(
                        (float(np.quantile(distances(row['points'], [r['points']]), 0.6)) for r in fresh),
                        default=float('inf'),
                    )
                    if score <= max(16.0, 0.1 * row['length']):
                        ranked.append((score, candidate))
                visible_prior[ident] = [c for score, c in sorted(ranked)[:32]]
            prior = visible_prior
        content = {
            **prompt,
            'source_objects': targets,
            'candidates': [descriptions[k] for k in supplied],
            'scope_rule': 'Only listed C IDs are supplied in this batch. Other labels in the native context images are context. '
            'Account for every supplied C. Other source targets are processed separately; never infer a new source ID.',
        }
        if previous is not None:
            content['prior_source_selection'] = [
                {
                    'id': k,
                    'kept_ids': prior.get(k, []),
                    'native': [
                        {
                            'id': c,
                            'branch': descriptions[c]['branch'],
                            'points': [descriptions[c]['points'][0], descriptions[c]['points'][-1]],
                            'style': descriptions[c]['style'],
                        }
                        for c in prior.get(k, [])
                    ],
                }
                for k, row in previous.items()
            ]
            content['rules'] = [
                *prompt['rules'],
                'Prior native survivors already recover these SAME frozen source objects. Compare fresh candidates with them; '
                'never add a second version. Return drop_prior_ids per source if a fresh survivor replaces prior IDs. '
                'Keep prior IDs implicitly unless explicitly replaced. A resolved source may keep no fresh IDs when its prior survivor is complete.',
            ]
            content['output'] = {
                **prompt['output'],
                'objects': [{**prompt['output']['objects'][0], 'drop_prior_ids': []}],
            }
        batch_images = images
        if images and targets:
            boxes = np.asarray([o['bbox'] for o in targets], float)
            low, high = boxes[:, :2].min(0), boxes[:, 2:].max(0)
            pad = max(16.0, 0.08 * max(high - low))
            with Image.open(images[0][1]) as clean:
                crop_box = tuple(
                    np.r_[np.maximum(0, np.floor(low - pad)), np.minimum(clean.size, np.ceil(high + pad + 1))].astype(
                        int
                    )
                )
            detail = local / ('residual_views' if residual else 'mapping_views') / ('%03d' % index)
            detail.mkdir(parents=True, exist_ok=True)
            batch_images = []
            display_size = None
            for view_index, (label, path) in enumerate(images):
                if 'candidate ID labels' in label:
                    continue
                with Image.open(path) as opened:
                    crop = opened.convert('RGB').crop(crop_box)
                ratio = min(3.0, 1400 / max(crop.size))
                size = tuple(max(2, round(v * ratio)) for v in crop.size)
                crop = crop.resize(size, Image.Resampling.LANCZOS)
                if display_size is not None and display_size != size:
                    raise ValueError('Source mapping views have different coordinate grids')
                display_size = size
                target = detail / ('%02d.png' % view_index)
                crop.save(target)
                batch_images.append((label + '; SOURCE-target detail', target))
                branch = 'shape' if label.startswith('SHAPE:') else 'arrows' if label.startswith('ARROWS:') else None
                if branch:
                    locator = crop.copy()
                    draw = ImageDraw.Draw(locator)
                    for alias, row in supplied.items():
                        if row['layer'] != branch:
                            continue
                        point = np.array(descriptions[alias]['points'][len(descriptions[alias]['points']) // 2])
                        display_scale = np.array(size) / (np.array(crop_box[2:]) - crop_box[:2])
                        draw.text(
                            tuple((point - np.array(crop_box[:2]) + 0.5) * display_scale - 0.5),
                            alias,
                            fill='#A00090',
                            stroke_width=1,
                            stroke_fill='white',
                        )
                    target = detail / ('%02d_ids.png' % view_index)
                    locator.save(target)
                    batch_images.append((branch.upper() + ': only supplied candidate ID labels', target))
            if display_size is not None:
                content = detail_coordinates(content, crop_box, display_size)

        def validate_batch(value: Dict[str, Any]) -> Dict[str, Any]:
            return validate_mapping(value, targets, supplied, assets, prior=prior, allow_omissions=True)

        result = mapper.call(
            local / ('residual_calls' if residual else 'mapping_batches') / ('%03d' % index),
            'select',
            'Use frozen SOURCE identities; return concise JSON. Never count a template.',
            content,
            batch_images,
            validate_batch,
            min(12288, max(4096, 160 * len(supplied))),
        )
        return result

    calls, result = map_groups(aliases=aliases, groups=groups, objects=objects, request=request, runtime=runtime)
    validate_mapping(result, objects, aliases, assets)
    return result, calls
