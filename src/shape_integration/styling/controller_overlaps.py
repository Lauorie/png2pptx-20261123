"""Ask which of two partly overlapping parts is in front, in batches."""

from concurrent.futures import as_completed
from ..common import read, save, sha, digest, now
from . import rules, occlusion, views, model, grouping, lines


def resolve_overlaps(
    *, assets, calls, folder, model_enabled, options, overlap, pool, relations, runtime, scene, source, table
):
    """Ask, in batches, which of two partly overlapping parts is in front, and record the answers in relations."""
    if model_enabled:
        futures = {}
        for index, batch in enumerate(occlusion.relation_batches(overlap, options['relation_batch_pairs'])):
            keys = list(dict.fromkeys(k for p in batch for k in (p['a'], p['b'])))
            mapping = {f'C{i}': k for i, k in enumerate(keys)}
            aliases = {k: a for a, k in mapping.items()}
            root = folder / 'relations' / f'batch_{index:03d}'
            try:
                images, units, _ = views.prepare(
                    source,
                    table,
                    mapping,
                    root / 'input',
                    options,
                    assets=assets,
                    component_members=relations['component_parts'],
                )
            except Exception as exc:
                save(root / 'input_error.json', {'mapping': mapping, 'error': str(exc)})
                for pair in batch:
                    pair['reason'] = 'input_error: ' + str(exc)
                continue
            pair_table = {f'R{i}': [aliases[p['a']], aliases[p['b']]] for i, p in enumerate(batch)}
            p = model.prompt(
                'relations',
                [
                    {
                        'id': a,
                        'object_id': oid,
                        'identity': scene['objects'][oid]
                        .get('candidate', {})
                        .get('label', scene['objects'][oid].get('label', '')),
                        'part_count': len(relations['component_parts'][oid]),
                    }
                    for a, oid in mapping.items()
                ],
                units,
                pairs=[{'id': a, 'parts': v} for a, v in pair_table.items()],
            )
            futures[
                pool.submit(
                    model.ask,
                    runtime,
                    root / 'calls',
                    'relations',
                    p,
                    images,
                    list(pair_table),
                    {},
                    options,
                    pairs=pair_table,
                )
            ] = (batch, mapping)
        calls['relations'] = len(futures)
        for f in as_completed(futures):
            batch, mapping = futures[f]
            try:
                result = f.result()
            except Exception as exc:
                result = {'valid': {}, 'errors': {'batch': str(exc)}}
            for i, pair in enumerate(batch):
                row = result['valid'].get(f'R{i}')
                if row and row['front'] is not None:
                    front = mapping[row['front']]
                    back = pair['b'] if front == pair['a'] else pair['a']
                    relations['edges'].append(
                        {
                            'back': back,
                            'front': front,
                            'origin': 'model',
                            'front_paint': row.get('front_paint', 'unknown'),
                            'evidence': row['evidence'],
                        }
                    )
                    relations['pending'].remove(pair)
                else:
                    pair['reason'] = (
                        row['evidence']
                        if row
                        else result['errors'].get(f'R{i}', result['errors'].get('batch', 'no_relation'))
                    )
