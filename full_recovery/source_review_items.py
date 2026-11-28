"""Place one reviewed item of a review scope in the local choices and receipts."""

from typing import Any, Dict


def scope_item(
    *,
    aliases: Any,
    inventory: Any,
    issues: Any,
    item: Dict[str, Any],
    local_choices: Any,
    local_receipts: Any,
    region: Any,
) -> None:
    """One pass of review_scope: place one reviewed item in the local choices and receipts."""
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
