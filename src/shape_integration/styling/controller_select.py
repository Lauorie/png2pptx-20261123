"""The select stage: ask the model for the styles the pixel rules could not settle."""

import time


def select_styles(
    *, apply, batch, elapsed, evidence, model_enabled, relations, seeded, selection_errors, table, work_units
):
    # 4. One select pass for units whose evidence the measurements do not settle.
    if model_enabled:
        stage_start = time.monotonic()
        overlap_fronts = {
            e['front']
            for e in relations.get('effective_edges', [])
            if e.get('front_paint') in ('translucent', 'unfilled')
        }
        need = [
            u
            for u in work_units
            if not all(k in seeded for k in u['keys'])
            and (
                len(u['keys']) > 1
                or any(evidence[k]['needs_model'] or table[k]['object_id'] in overlap_fronts for k in u['keys'])
            )
        ]
        need = [
            {**u, 'context_keys': u.get('context_keys', u['keys']), 'keys': [k for k in u['keys'] if k not in seeded]}
            for u in need
        ]
        results = batch(need, 'select', 'revision_00')
        for unit in need:
            apply(unit, results[unit['id']], 'model_selection')
            for key, result in results[unit['id']].items():
                if result['value'] is None:
                    selection_errors[key] = [{'selection_error': result['error']}]
        elapsed('select', stage_start)
