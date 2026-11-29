"""Full-image planning, model-selected local discovery, and bounded coverage repair."""

from typing import Any
import copy
from pathlib import Path

from PIL import Image, ImageDraw

from ..frames import Crop
from ..scene import save
from .clients import cached_json_call
from .detect import validate_inventory
from .prompts import (
    COVERAGE_SYSTEM,
    IMAGE_LABELS,
    PENDING_REGION_REASON,
    SEARCH_REASONS,
    coverage_audit_prompt,
    global_detection_prompt,
    local_detection_prompt,
)
from .search import contains, union_boxes, gap_regions, native_crop, split_box, coverage_fraction
import functools
from .coverage_local import coverage_local_pass, coverage_refresh, expanded_region, validate_local  # noqa: F401  older modules import them from here


def check_regions(regions, size, known, required):
    if not isinstance(regions, list):
        raise ValueError('regions must be an array')
    seen, assigned = set(), []
    for region in regions:
        if not isinstance(region.get('id'), str) or region['id'] in seen:
            raise ValueError('Duplicate/missing region identity')
        seen.add(region['id'])
        # Planning regions may use the exact half-open canvas endpoint.
        # Convert that convention before validating the pixel-center crop.
        box = list(region['bbox'])
        if len(box) == 4:
            for axis in (0, 1):
                if box[axis + 2] == size[axis]:
                    box[axis + 2] = size[axis] - 1
        Crop.from_model(box, size)
        region['bbox'] = box
        if 'target_ids' not in region and not known:
            region['target_ids'] = []
        if not isinstance(region.get('target_ids'), list) or any(x not in known for x in region['target_ids']):
            raise ValueError('Unknown region owner')
        if len(set(region['target_ids'])) != len(region['target_ids']):
            raise ValueError('Repeated region owner')
        assigned.extend(region['target_ids'])
    if any(assigned.count(ident) != 1 for ident in required):
        raise ValueError('Every new/global asset requires exactly one local inspection region')


def validate_global(raw, size):
    validate_inventory(raw, size)
    if not isinstance(raw.get('more_pending'), bool):
        raise ValueError('Missing more_pending')
    ids = {a['id'] for a in raw['assets']}
    check_regions(raw['regions'], size, ids, ids)
    return raw


def duplicate_owners(raw, known):
    """Resolve the whole ownership graph before mutating the inventory."""
    excluded = [record['id'] for record in raw['exclude']]
    drops = [pair['drop_id'] for pair in raw['duplicates']]
    if len(excluded) != len(set(excluded)) or len(drops) != len(set(drops)) or set(excluded) & set(drops):
        raise ValueError('Each removed ID requires one unambiguous resolution')
    direct = {pair['drop_id']: pair['keep_id'] for pair in raw['duplicates']}
    resolved = {}
    for drop, owner in direct.items():
        seen = {drop}
        while owner in direct:
            if owner in seen:
                raise ValueError('Duplicate ownership cycle')
            seen.add(owner)
            owner = direct[owner]
        if owner not in known or owner in excluded:
            raise ValueError('Duplicate points to excluded/unknown owner')
        resolved[drop] = owner
    return resolved


def validate_audit(raw, size, known, historical=()):
    if raw.get('verdict') not in ('complete', 'revise', 'unresolved'):
        raise ValueError('verdict must be complete, revise, or unresolved')
    if not isinstance(raw.get('more_pending'), bool):
        raise ValueError('Missing required top-level boolean more_pending (true or false)')
    validate_inventory({'assets': raw['new_assets'], 'uncertain': raw['uncertain']}, size)
    new = {a['id'] for a in raw['new_assets']}
    if new & (known | set(historical)):
        raise ValueError('New audit IDs collide with existing/historical inventory; use a new I0001-style ID')
    check_regions(raw['regions'], size, known | new, new)
    for pair in raw['duplicates']:
        if pair['drop_id'] not in known or pair['keep_id'] not in known or pair['drop_id'] == pair['keep_id']:
            raise ValueError('Invalid duplicate ownership')
    for record in raw['exclude']:
        if record['id'] not in known:
            raise ValueError('Unknown excluded ID')
    duplicate_owners(raw, known)
    return raw


def run_coverage_rounds(
    *,
    add_node: Any,
    call: Any,
    checkpoint: Any,
    folder: Path,
    image_path: Any,
    last_views: Any,
    local_pass: Any,
    nodes: Any,
    overview: Any,
    repair_rounds: Any,
    size: Any,
    state: Any,
) -> None:
    """Run the global detection and the rounds of local repair over the pending regions."""
    initial, evidence = call(
        'global',
        global_detection_prompt(size),
        [(IMAGE_LABELS['global'], image_path)],
        lambda r: validate_global(r, size),
    )
    state['assets'] = {a['id']: {**a, 'history': [{'stage': 'global', 'call': evidence}]} for a in initial['assets']}
    state['unrefined_ids'] = list(state['assets'])
    state['initial_count'] = len(initial['assets'])
    state['initial_regions'] = initial['regions']
    for region in initial['regions']:
        add_node(region)
    for box in gap_regions([r['bbox'] for r in initial['regions']], size):
        add_node({'bbox': box, 'target_ids': [], 'reason': SEARCH_REASONS['gap']}, kind='gap')
    checkpoint()
    local_pass([n for n in nodes.values() if n['status'] == 'pending'], 'local_00')
    for round_index in range(repair_rounds + 1):
        overlay = overview.copy()
        draw = ImageDraw.Draw(overlay)
        for asset in state['assets'].values():
            draw.rectangle(asset['bbox'], outline='#ff00cc', width=3)
            draw.text(tuple(asset['bbox'][:2]), asset['id'], fill='#ff00cc')
        overlay_path = folder / f'coverage_{round_index:02d}.png'
        overlay.save(overlay_path)
        inventory = [{k: a[k] for k in ('id', 'category', 'target', 'bbox')} for a in state['assets'].values()]
        prompt = coverage_audit_prompt(
            size, inventory, state['issues'][-12:], state['unrefined_ids'], state['search_coverage']
        )
        try:
            audit, evidence = call(
                f'audit_{round_index:02d}',
                prompt,
                [(IMAGE_LABELS['audit_source'], image_path), (IMAGE_LABELS['audit_overlay'], overlay_path)],
                lambda r: validate_audit(r, size, set(state['assets']), state['excluded']),
            )
        except Exception as exc:
            state['issues'].append({'stage': 'audit', 'error': str(exc)})
            break
        state['audits'].append({'response': audit, 'call': evidence})
        duplicates = duplicate_owners(audit, set(state['assets']))
        for record in audit['exclude']:
            state['excluded'][record['id']] = {
                **state['assets'].pop(record['id']),
                'reason': record['reason'],
                'call': evidence,
            }
            if record['id'] in state['unrefined_ids']:
                state['unrefined_ids'].remove(record['id'])
        for drop, owner in duplicates.items():
            state['excluded'][drop] = {**state['assets'].pop(drop), 'duplicate_of': owner, 'call': evidence}
            if drop in state['unrefined_ids']:
                state['unrefined_ids'].remove(drop)
        for node in nodes.values():
            if node.get('target_ids'):
                node['target_ids'] = list(
                    dict.fromkeys(
                        duplicates.get(i, i) for i in node['target_ids'] if duplicates.get(i, i) in state['assets']
                    )
                )
        for asset in audit['new_assets']:
            state['assets'][asset['id']] = {**asset, 'history': [{'stage': 'audit_discovery', 'call': evidence}]}
            state['unrefined_ids'].append(asset['id'])
        for region in audit['regions']:
            region = copy.deepcopy(region)
            region['target_ids'] = list(
                dict.fromkeys(
                    duplicates.get(i, i) for i in region['target_ids'] if duplicates.get(i, i) in state['assets']
                )
            )
            # Existing context/zoom tasks already own these repairs; enlarge that task if needed.
            queued = next(
                (
                    n
                    for n in nodes.values()
                    if n['status'] == 'pending'
                    and region['target_ids']
                    and set(region['target_ids']).issubset(n.get('target_ids', []))
                ),
                None,
            )
            if queued:
                queued['bbox'] = union_boxes([queued['bbox'], region['bbox']])
                if queued.get('prepared_view'):
                    queued['prepared_view'] = union_boxes([queued['prepared_view'], region['bbox']])
            else:
                add_node(region, kind='audit')
        queued_ids = {i for n in nodes.values() if n['status'] == 'pending' for i in n.get('target_ids', [])}
        for ident in state['unrefined_ids']:
            if ident not in queued_ids:
                base = union_boxes(
                    [state['assets'][ident]['bbox'], last_views.get(ident, state['assets'][ident]['bbox'])]
                )
                add_node(
                    {'bbox': base, 'target_ids': [ident], 'reason': PENDING_REGION_REASON},
                    kind='context',
                    prepared_view=expanded_region({'bbox': base}, size, 0.5)['bbox'],
                )
        checkpoint()
        if (
            audit['verdict'] == 'complete'
            and not audit['more_pending']
            and not audit['regions']
            and not audit['new_assets']
            and not audit['uncertain']
            and not state['unrefined_ids']
            and state['search_coverage']['status'] == 'complete'
        ):
            state['coverage_status'] = 'model_review_complete'
            checkpoint()
            break
        if round_index < repair_rounds:
            local_pass([n for n in nodes.values() if n['status'] == 'pending'], f'local_{round_index+1:02d}')


def detect_with_coverage(client, image_path, size, folder, repair_rounds=2, source_path=None, max_local_calls=16):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    overview = Image.open(image_path).convert('RGB')
    source = Image.open(source_path or image_path).convert('RGB')
    state = {
        'assets': {},
        'excluded': {},
        'events': [],
        'issues': [],
        'audits': [],
        'coverage_verified': False,
        'coverage_status': 'running',
        'unrefined_ids': [],
        'non_asset_observations': [],
        'search_regions': {},
        'local_calls': 0,
        'search_budget': {'max_local_calls': max_local_calls, 'max_depth': repair_rounds},
    }
    nodes = state['search_regions']
    nodes['root'] = {
        'id': 'root',
        'bbox': [0, 0, size[0] - 1, size[1] - 1],
        'children': [],
        'parent_id': None,
        'status': 'waiting_children',
        'depth': -1,
    }
    last_views = {}
    view_history = {}

    def call(stage, prompt, images, validator):
        result, provenance = cached_json_call(client, stage, COVERAGE_SYSTEM, prompt, images, validator)
        state['events'].append({'stage': stage, 'call': provenance})
        return result, provenance

    def add_node(region, parent='root', depth=0, kind='search', prepared_view=None):
        ident = f'R{len(nodes):04d}'
        node = {
            'id': ident,
            'model_region_id': region.get('id'),
            'bbox': region['bbox'],
            'target_ids': list(dict.fromkeys(region.get('target_ids', []))),
            'reason': region['reason'],
            'parent_id': parent,
            'depth': depth,
            'kind': kind,
            'status': 'pending',
            'children': [],
            'examined': False,
        }
        if prepared_view is not None:
            node['prepared_view'] = prepared_view
        nodes[ident] = node
        nodes[parent]['children'].append(ident)
        ancestor = parent
        while ancestor is not None:
            nodes[ancestor]['status'] = 'waiting_children'
            ancestor = nodes[ancestor]['parent_id']
        return node

    refresh = functools.partial(coverage_refresh, nodes=nodes, size=size, state=state)

    def checkpoint() -> None:
        refresh()
        save(folder / 'state.json', state)
        save(
            folder / 'search_coverage.json',
            {
                'summary': state['search_coverage'],
                'regions': nodes,
                'budget': state['search_budget'],
                'local_calls': state['local_calls'],
            },
        )

    def add_context_child(node, ident):
        if ident not in state['assets']:
            return
        if ident not in state['unrefined_ids']:
            state['unrefined_ids'].append(ident)
        base = union_boxes(
            [state['assets'][ident]['bbox'], node['view_bbox'], last_views.get(ident, node['view_bbox'])]
        )
        view = expanded_region({'bbox': base}, size, 0.5)['bbox']
        add_node(
            {'bbox': base, 'target_ids': [ident], 'reason': SEARCH_REASONS['context']},
            node['id'],
            node['depth'] + 1,
            'context',
            view,
        )

    local_pass = functools.partial(
        coverage_local_pass,
        add_context_child=add_context_child,
        add_node=add_node,
        call=call,
        checkpoint=checkpoint,
        folder=folder,
        last_views=last_views,
        max_local_calls=max_local_calls,
        nodes=nodes,
        refresh=refresh,
        repair_rounds=repair_rounds,
        size=size,
        source=source,
        state=state,
        view_history=view_history,
    )

    run_coverage_rounds(
        add_node=add_node,
        call=call,
        checkpoint=checkpoint,
        folder=folder,
        image_path=image_path,
        last_views=last_views,
        local_pass=local_pass,
        nodes=nodes,
        overview=overview,
        repair_rounds=repair_rounds,
        size=size,
        state=state,
    )
    if state['coverage_status'] == 'running':
        state['coverage_status'] = 'unresolved'
    checkpoint()
    inventory = {
        'assets': list(state['assets'].values()),
        'uncertain': state['issues'],
        'coverage_status': state['coverage_status'],
        'coverage_verified': False,
        'search_coverage': state['search_coverage'],
        'excluded': state['excluded'],
        'coverage_evidence': str((folder / 'state.json').resolve()),
    }
    validate_inventory(inventory, size)
    save(folder / 'inventory.json', inventory)
    return inventory, str((folder / 'state.json').resolve())
