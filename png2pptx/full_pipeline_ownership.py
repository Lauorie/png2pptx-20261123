"""Inventory, ownership checks and the summary used by the full image pipeline."""

from collections import Counter
from .frames import scale_box
from .scene import now, apply_refinement


def inventory(scene, crop=None):
    result = []
    for o in scene['objects'].values():
        parts = []
        if o.get('export_enabled', True):
            for p in o.get('fit', {}).get('parts', []):
                xy = [(c[i], c[i + 1]) for c in p['commands'] for i in range(1, len(c), 2)]
                if xy:
                    xs, ys = zip(*xy)
                    box = scale_box(
                        [min(xs), min(ys), max(xs), max(ys)],
                        scene['image']['source_size'],
                        scene['image']['input_size'],
                    )
                    part = {'id': p['id'], 'kind': p['kind'], 'bounding_hint_global_pixels': box}
                    if crop:
                        part['bounding_hint_crop_pixels'] = crop.to_local(box[:2]) + crop.to_local(box[2:])
                    parts.append(part)
        item = {
            k: o.get(k)
            for k in [
                'id',
                'label',
                'proposed_type',
                'bbox_global_pixels',
                'status',
                'duplicate_of',
                'represented_by',
                'parent_id',
            ]
        }
        item.update(active_fitted_parts=parts, export_enabled=o.get('export_enabled', False))
        if crop:
            item['bbox_crop_pixels'] = crop.to_local(o['bbox_global_pixels'][:2]) + crop.to_local(
                o['bbox_global_pixels'][2:]
            )
        result.append(item)
    return result


def check_ownership(objects, ident, duplicate_of, represented_by):
    graph = {
        i: ([o['duplicate_of']] if o.get('duplicate_of') else []) + o.get('represented_by', [])
        for i, o in objects.items()
    }
    graph[ident] = ([duplicate_of] if duplicate_of else []) + represented_by
    visiting = set()
    done = set()

    def visit(i):
        if i not in graph:
            raise ValueError('Unknown ownership reference ' + i)
        if i in visiting:
            raise ValueError('Cyclic duplicate/child ownership at ' + i)
        if i in done:
            return
        visiting.add(i)
        for child in graph[i]:
            visit(child)
        visiting.remove(i)
        done.add(i)

    for i in graph:
        visit(i)


def apply_full_refinement(scene, ident, raw, crop, provenance):
    check_ownership(scene['objects'], ident, raw['duplicate_of'], raw['represented_by'])
    if raw['decision'] in ('duplicate', 'represented_by_children'):
        o = scene['objects'][ident]
        o.update(status=raw['decision'], export_enabled=False)
        o['history'].append({'utc': now(), 'stage': 'identity_resolution', 'provenance': provenance, **raw})
    else:
        apply_refinement(
            scene,
            ident,
            {k: v for k, v in raw.items() if k not in ('duplicate_of', 'represented_by')},
            crop,
            provenance,
        )
        o = scene['objects'][ident]
        if raw['decision'] == 'refined':
            o['export_enabled'] = True
        if raw['decision'] == 'reject':
            o['export_enabled'] = False
    o.update(duplicate_of=raw['duplicate_of'], represented_by=raw['represented_by'])


def ownership_state(scene):
    memo = {}

    def covered(i, stack=()):
        if i in memo:
            return memo[i]
        if i in stack:
            return False
        o = scene['objects'][i]
        refs = ([o['duplicate_of']] if o.get('duplicate_of') else []) + o.get('represented_by', [])
        own = bool(o.get('fit') and o.get('export_enabled', False))
        result = (own or bool(refs)) and all(covered(r, stack + (i,)) for r in refs)
        memo[i] = result
        return result

    for i, o in scene['objects'].items():
        o['has_geometry_or_resolved_owner'] = covered(i)


def full_summary(scene):
    ownership_state(scene)
    objects = list(scene['objects'].values())
    active = [o for o in objects if o.get('fit') and o.get('export_enabled', False)]
    initial = [o for o in objects if o['origin'] == 'seed']
    checks = scene.get('coverage_checks', [])
    return {
        'case': scene['image']['id'],
        'initial_candidates': len(initial),
        'discovered_candidates': len(objects) - len(initial),
        'candidates': len(objects),
        'attempted_initial': sum(o.get('attempted', False) for o in initial),
        'attempted_total': sum(o.get('attempted', False) for o in objects),
        'unattempted_ids': [o['id'] for o in objects if not o.get('attempted')],
        'active_fitted_objects': len(active),
        'active_fitted_parts': sum(len(o['fit']['parts']) for o in active),
        'accepted_objects': sum(o['status'] == 'accepted_by_model' for o in active),
        'status_counts': dict(Counter(o['status'] for o in objects)),
        'unresolved_ownership_ids': [
            o['id']
            for o in objects
            if (o.get('duplicate_of') or o.get('represented_by')) and not o['has_geometry_or_resolved_owner']
        ],
        'coverage_checks': len(checks),
        'last_coverage_assessment': checks[-1]['coverage_assessment'] if checks else None,
        'pending_search_regions': sum(
            r['status']
            in ('pending', 'failed', 'depth_budget_exhausted', 'coverage_budget_exhausted', 'nonshrinking_subregion')
            for r in scene.get('search_regions', [])
        ),
        'completion_boundary': 'Every candidate attempted is a controller coverage check, not measured visual recall.',
    }
