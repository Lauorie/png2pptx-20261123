"""One local pass of coverage detection over a region, and the bookkeeping after it."""

from pathlib import Path
from typing import Any, Dict, Sequence

import copy
from PIL import Image
from ..frames import Crop
from ..scene import save
from .detect import validate_inventory
from .prompts import (
    IMAGE_LABELS,
    SEARCH_REASONS,
    local_detection_prompt,
)
from .search import contains, union_boxes, native_crop, split_box, coverage_fraction


def validate_local(raw, size, known, required):
    if not isinstance(raw.get('more_pending'), bool):
        raise ValueError('Missing required top-level boolean more_pending (true or false)')
    if not isinstance(raw.get('uncertain'), list):
        raise ValueError('Missing required top-level array uncertain')
    if not isinstance(raw.get('search_complete'), bool):
        raise ValueError('Missing search_complete boolean')
    if not isinstance(raw.get('zoom_regions'), list):
        raise ValueError('Missing zoom_regions array')
    for region in raw['zoom_regions']:
        Crop.from_model(region['bbox'], size)
        if not isinstance(region.get('reason'), str):
            raise ValueError('Zoom region needs a reason')
    if raw['search_complete'] and raw['zoom_regions']:
        raise ValueError('search_complete cannot be true with pending zoom_regions')
    handled = []
    for i, item in enumerate(raw['assets']):
        owner = item['owner_id']
        if owner is not None and owner not in known:
            raise ValueError('Unknown local asset owner')
        if owner is not None and owner not in required:
            raise ValueError(
                f'{owner} is an unassigned peer. Do not change its bbox from a partial view; return only assigned IDs or owner_id=null for a genuinely new complete asset.'
            )
        validate_inventory({'assets': [{**item, 'id': f'I{i+1:04d}'}], 'uncertain': []}, size)
        if owner is not None:
            handled.append(owner)
    for field in ('excluded', 'needs_context'):
        for record in raw[field]:
            ident = record['id']
            allowed = (
                ident in required
                or (field == 'excluded' and ident is None)
                or (field == 'needs_context' and ident in known)
            )
            if not allowed or not isinstance(record.get('reason'), str):
                raise ValueError(
                    f'Invalid {field} ID {ident!r}. Assigned IDs={sorted(required)}; excluded id=null is allowed only for an unnamed non-asset observation.'
                )
            if ident is not None:
                handled.append(ident)
    if len(handled) != len(set(handled)) or not set(required).issubset(handled):
        missing = sorted(set(required) - set(handled))
        repeated = sorted({ident for ident in handled if handled.count(ident) > 1})
        raise ValueError(
            f'Local response must account for each assigned target exactly once; missing={missing}, repeated={repeated}. Use needs_context when the target is cut off.'
        )
    return raw


def expanded_region(region, size, fraction):
    """Add viewing context only; the model still decides the actual target bbox."""
    result = copy.deepcopy(region)
    b = region['bbox']
    dx, dy = max(8.0, (b[2] - b[0] + 1) * fraction), max(8.0, (b[3] - b[1] + 1) * fraction)
    result['bbox'] = [
        max(0.0, b[0] - dx),
        max(0.0, b[1] - dy),
        min(size[0] - 1.0, b[2] + dx),
        min(size[1] - 1.0, b[3] + dy),
    ]
    return result


def review_region(
    *,
    add_context_child: Any,
    add_node: Any,
    assigned: Any,
    call: Any,
    crop: Any,
    index: Any,
    local_folder: Any,
    max_local_calls: Any,
    node: Any,
    size: Any,
    stage: Any,
    state: Any,
    view: Any,
) -> None:
    """Save the region, ask the local coverage reviewer about it and file the reply or the failure on the node."""
    save(
        local_folder / 'region.json',
        {
            'requested': {k: node[k] for k in ('id', 'bbox', 'target_ids', 'reason')},
            'with_context': {'bbox': view, 'target_ids': assigned},
            'search_node': node['id'],
        },
    )
    peers = []
    for ident, asset in state['assets'].items():
        b = asset['bbox']
        if ident in assigned or (b[0] <= view[2] and b[2] >= view[0] and b[1] <= view[3] and b[3] >= view[1]):
            peers.append(
                {
                    'id': ident,
                    'target': asset['target'],
                    'assigned': ident in assigned,
                    'bbox_local_hint': crop.to_local(b[:2]) + crop.to_local(b[2:]),
                }
            )
    prompt = local_detection_prompt(
        stage,
        crop.input_size,
        node['reason'],
        peers,
        assigned,
        {
            'id': node['id'],
            'depth': node['depth'],
            'bbox_local': crop.to_local(node['bbox'][:2]) + crop.to_local(node['bbox'][2:]),
            'remaining_local_calls': max_local_calls - state['local_calls'],
        },
    )
    state['local_calls'] += 1
    try:
        raw, evidence = call(
            stage + f'_{index:03d}',
            prompt,
            [(IMAGE_LABELS['local'], local_folder / 'input_2048.png')],
            lambda r: validate_local(r, crop.input_size, set(state['assets']), set(assigned)),
        )
        node.update(examined=True, call=evidence, search_complete_reported=raw['search_complete'])
        for item in raw['assets']:
            ident = item['owner_id']
            if ident is None:
                ident = f'I{1+max([int(x[1:]) for x in set(state["assets"]) | set(state["excluded"])] or [0]):04d}'
            b = crop.to_global(item['bbox'][:2]) + crop.to_global(item['bbox'][2:])
            b = [max(0.0, min(v, size[i % 2] - 1.0)) for i, v in enumerate(b)]
            previous_asset = state['assets'].get(ident, {})
            state['assets'][ident] = {
                **item,
                'id': ident,
                'bbox': b,
                'history': previous_asset.get('history', [])
                + [
                    {
                        'stage': stage,
                        'call': evidence,
                        'bbox_local': item['bbox'],
                        'frame': str((local_folder / 'frame.json').resolve()),
                        'search_region': node['id'],
                    }
                ],
            }
            state['assets'][ident].pop('owner_id', None)
            if ident in state['unrefined_ids']:
                state['unrefined_ids'].remove(ident)
        for item in raw['excluded']:
            if item['id'] is None:
                state['non_asset_observations'].append({**item, 'stage': stage, 'region': index, 'call': evidence})
            else:
                state['excluded'][item['id']] = {
                    **state['assets'].pop(item['id']),
                    'reason': item['reason'],
                    'call': evidence,
                }
                if item['id'] in state['unrefined_ids']:
                    state['unrefined_ids'].remove(item['id'])
        for item in raw['needs_context']:
            add_context_child(node, item['id'])
        for region in raw['zoom_regions']:
            b = crop.to_global(region['bbox'][:2]) + crop.to_global(region['bbox'][2:])
            b = [max(0.0, min(v, size[i % 2] - 1.0)) for i, v in enumerate(b)]
            # Persist model proposals; never turn coordinate validity into visual acceptance.
            add_node({'bbox': b, 'target_ids': [], 'reason': region['reason']}, node['id'], node['depth'] + 1, 'zoom')
        pending_work = not raw['search_complete'] or raw['more_pending'] or raw['uncertain'] or raw['needs_context']
        if pending_work and not node['children']:
            for box in split_box(node['bbox']):
                add_node(
                    {'bbox': box, 'target_ids': [], 'reason': SEARCH_REASONS['fallback']},
                    node['id'],
                    node['depth'] + 1,
                    'zoom',
                )
        node['status'] = 'waiting_children' if node['children'] else 'unresolved' if pending_work else 'complete'
        node['unresolved'] = {
            'needs_context': raw['needs_context'],
            'uncertain': raw['uncertain'],
            'more_pending': raw['more_pending'],
            'zoom_regions': raw['zoom_regions'],
        }
        if pending_work:
            state['issues'].append({'stage': stage, 'region': node['id'], **node['unresolved']})
    except Exception as exc:
        node.update(status='unresolved', failure=str(exc))
        state['issues'].append({'stage': stage, 'region': node['id'], 'error': str(exc)})


def local_coverage_step(
    *,
    add_context_child: Any,
    add_node: Any,
    call: Any,
    checkpoint: Any,
    folder: Path,
    index: Any,
    last_views: Any,
    max_local_calls: Any,
    node: Any,
    nodes: Any,
    refresh: Any,
    repair_rounds: Any,
    size: Any,
    source: Path,
    stage: Any,
    state: Any,
    view_history: Any,
) -> None:
    """One pass of coverage_local_pass: ask about one node and file what the reply adds or repairs."""
    refresh()
    if node['status'] != 'pending':
        return
    if node['depth'] > repair_rounds or state['local_calls'] >= max_local_calls:
        node['budget_exhausted'] = True
        checkpoint()
        return
    assigned = [i for i in node['target_ids'] if i in state['assets']]
    view = node.get('prepared_view') or expanded_region(node, size, 0.15)['bbox']
    if assigned:
        view = union_boxes([view] + [state['assets'][i]['bbox'] for i in assigned])
    if node['kind'] == 'context':
        latest = [last_views[i] for i in assigned if i in last_views]
        if any(not contains(view, b) for b in latest):
            view = expanded_region({'bbox': union_boxes([view] + latest)}, size, 0.5)['bbox']
    repairing_elsewhere = {
        i
        for n in nodes.values()
        if n['id'] != node['id'] and n.get('kind') == 'context' and n['status'] == 'pending'
        for i in n['target_ids']
    }
    assigned += [
        i
        for i, a in state['assets'].items()
        if i not in assigned
        and i not in repairing_elsewhere
        and contains(view, a['bbox'])
        and (i in state['unrefined_ids'] or contains(node['bbox'], a['bbox']))
    ]
    crop, native, metadata = native_crop(source, view, size)
    # A context retry must show new source pixels, including at image boundaries.
    previous = [last_views[i] for i in assigned if i in last_views]
    source_key = tuple(metadata['source_crop_half_open'])
    if previous and any(source_key in view_history.get(i, set()) for i in assigned):
        view = expanded_region({'bbox': union_boxes([view] + previous)}, size, 0.5)['bbox']
        crop, native, metadata = native_crop(source, view, size)
        source_key = tuple(metadata['source_crop_half_open'])
        if any(source_key in view_history.get(i, set()) for i in assigned):
            node.update(status='unresolved', failure='no_larger_distinct_source_view')
            checkpoint()
            return
    parent = nodes[node['parent_id']]
    if node['kind'] == 'zoom' and list(source_key) == parent.get('source_crop_half_open'):
        node.update(status='unresolved', failure='zoom_did_not_change_source_view')
        checkpoint()
        return
    # Partial peers remain context only; active context repairs keep their owner.
    node.update(
        target_ids=assigned,
        view_bbox=view,
        source_crop_half_open=list(source_key),
        input_size=list(crop.input_size),
        frame_scale=metadata['effective_crop_scale_xy'],
    )
    for ident in assigned:
        if ident not in state['unrefined_ids']:
            state['unrefined_ids'].append(ident)
        last_views[ident] = view
        view_history.setdefault(ident, set()).add(source_key)
    local_folder = folder / stage / f'{index:03d}'
    local_folder.mkdir(parents=True, exist_ok=True)
    native.save(local_folder / 'source_native.png')
    native.resize(crop.input_size, Image.Resampling.LANCZOS).save(local_folder / 'input_2048.png')
    save(local_folder / 'frame.json', metadata)
    review_region(
        add_context_child=add_context_child,
        add_node=add_node,
        assigned=assigned,
        call=call,
        crop=crop,
        index=index,
        local_folder=local_folder,
        max_local_calls=max_local_calls,
        node=node,
        size=size,
        stage=stage,
        state=state,
        view=view,
    )
    checkpoint()


def coverage_local_pass(
    pending,
    stage,
    *,
    add_context_child,
    add_node,
    call,
    checkpoint,
    folder,
    last_views,
    max_local_calls,
    nodes,
    refresh,
    repair_rounds,
    size,
    source,
    state,
    view_history,
):
    """Search one region for picture elements the global pass missed."""
    for index, node in enumerate(pending):
        local_coverage_step(
            add_context_child=add_context_child,
            add_node=add_node,
            call=call,
            checkpoint=checkpoint,
            folder=folder,
            index=index,
            last_views=last_views,
            max_local_calls=max_local_calls,
            node=node,
            nodes=nodes,
            refresh=refresh,
            repair_rounds=repair_rounds,
            size=size,
            source=source,
            stage=stage,
            state=state,
            view_history=view_history,
        )


def coverage_refresh(*, nodes: Dict[str, Any], size: Sequence[int], state: Dict[str, Any]) -> None:
    """Close the search nodes whose work is done and recompute how much of the figure has been examined."""
    for node in reversed(list(nodes.values())):
        if (
            node.get('kind') == 'context'
            and node['status'] == 'pending'
            and not any(ident in state['unrefined_ids'] for ident in node['target_ids'])
        ):
            node.update(status='complete', resolution='target resolved by another inspection or exclusion')
        if (
            node['status'] == 'waiting_children'
            and node['children']
            and all(nodes[c]['status'] == 'complete' for c in node['children'])
        ):
            node['status'] = 'complete'
    roots = [nodes[c] for c in nodes['root']['children']]
    state['search_coverage'] = {
        'planned_fraction': coverage_fraction([n['bbox'] for n in roots], size),
        'examined_fraction': coverage_fraction([n['view_bbox'] for n in nodes.values() if n.get('examined')], size),
        'completed_fraction': coverage_fraction([n['bbox'] for n in roots if n['status'] == 'complete'], size),
        'status': 'complete' if nodes['root']['status'] == 'complete' else 'unresolved',
        'pending_regions': [
            {
                'id': n['id'],
                'bbox': n['bbox'],
                'status': n['status'],
                'depth': n['depth'],
                'target_ids': n.get('target_ids', []),
            }
            for n in nodes.values()
            if n['id'] != 'root' and n['status'] != 'complete'
        ],
        'visual_recall_verified': False,
    }
