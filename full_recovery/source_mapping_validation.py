"""Check a reply that maps native parts onto observed source objects."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


def validate_mapping_item(
    *,
    accounted: Any,
    aliases: Any,
    allow_omissions: Any,
    asset_ids: Any,
    decisions: Any,
    item: Dict[str, Any],
    item_index: Any,
    preserve: Any,
    prior: Any,
    raw: Any,
    seen: Any,
    source: Path,
) -> None:
    """One pass of validate_mapping: check one item of a reviewer mapping and account for what it names."""
    if not isinstance(item, dict):
        raise ValueError('Invalid source mapping')
    ident = item.get('id')
    if ident not in source or ident in seen:
        raise ValueError('Return each frozen source ID exactly once')
    seen.add(ident)
    candidates = item.get('candidate_ids')
    keep = item.get('keep_ids')
    dropped_prior = item.get('drop_prior_ids', [])
    if (
        not isinstance(dropped_prior, list)
        or not all(isinstance(k, str) for k in dropped_prior)
        or len(set(dropped_prior)) != len(dropped_prior)
        or not set(dropped_prior) <= set(prior.get(ident, []))
    ):
        if not allow_omissions:
            raise ValueError('Only replace existing survivors of the same frozen source ID')
        preserve(item, 'Invalid prior replacement cannot authorize deletion')
        candidates = item['candidate_ids']
        keep = item['keep_ids']
        dropped_prior = []
    if (
        not isinstance(candidates, list)
        or not isinstance(keep, list)
        or not all(isinstance(k, str) for k in candidates + keep)
        or len(set(candidates)) != len(candidates)
        or len(set(keep)) != len(keep)
        or not set(candidates) <= set(aliases)
        or not set(keep) <= set(candidates)
    ):
        if not allow_omissions:
            raise ValueError('Only select listed native candidates assigned to this source object')
        preserve(item, 'Invalid native ID relation cannot authorize deletion')
        candidates = item['candidate_ids']
        keep = item['keep_ids']
        dropped_prior = []
    if (
        item.get('status') not in ('resolved', 'incomplete', 'uncertain')
        or not isinstance(item.get('reason'), str)
        or not item['reason'].strip()
    ):
        raise ValueError('Record unresolved source evidence explicitly')
    if source[ident].get('count_status') == 'uncertain' and item['status'] == 'resolved':
        if not allow_omissions:
            raise ValueError(
                'An uncounted source bundle remains incomplete even when a usable native survivor is selected'
            )
        item.update(status='incomplete', review_status='source_count_unverified')
    if item['status'] == 'uncertain' and set(keep) != set(candidates):
        if not allow_omissions:
            raise ValueError('Source uncertainty cannot authorize line deletion')
        preserve(item, 'Source uncertainty cannot authorize line deletion')
        candidates = item['candidate_ids']
        keep = item['keep_ids']
        dropped_prior = []
    if dropped_prior and item['status'] == 'uncertain':
        if not allow_omissions:
            raise ValueError('Uncertainty cannot delete a prior native survivor')
        preserve(item, 'Uncertainty cannot delete a prior native survivor')
        candidates = item['candidate_ids']
        keep = item['keep_ids']
        dropped_prior = []
    if source[ident]['kind'] == 'image_content' and isinstance(asset_ids, dict):
        asset = asset_ids[source[ident]['asset_id']]
        q = np.asarray(asset['source_box_half_open'], float)
        for candidate in set(candidates) - set(keep):
            from .image_line_scope import contained

            if not contained(aliases[candidate], asset):
                if not allow_omissions:
                    raise ValueError('An image cannot consume an external native connection')
                preserve(item, 'An image cannot consume an external native connection')
                candidates = item['candidate_ids']
                keep = item['keep_ids']
                dropped_prior = []
                break
    image_replacement = source[ident].get('asset_id') in asset_ids and source[ident]['kind'] == 'image_content'
    if not image_replacement and not keep and not set(prior.get(ident, [])) - set(dropped_prior):
        if candidates or dropped_prior:
            if not allow_omissions:
                raise ValueError('Native deletion requires a surviving representation of the same source')
            preserve(item, 'No surviving native representation witnesses this source deletion')
            candidates = item['candidate_ids']
            keep = item['keep_ids']
            dropped_prior = []
        elif item['status'] == 'resolved':
            if not allow_omissions:
                raise ValueError('A visible source connection with no recovery is incomplete')
            item.update(status='incomplete', review_status='visible_source_has_no_survivor')
    for candidate in candidates:
        decision = candidate in keep
        if candidate in decisions and decisions[candidate] != decision:
            if not allow_omissions:
                raise ValueError('One native object cannot receive contradictory ownership')
            for previous in raw['objects'][: item_index + 1]:
                if candidate in previous.get('candidate_ids', []):
                    previous['keep_ids'] = list(dict.fromkeys([*previous['keep_ids'], candidate]))
                    previous.update(status='incomplete', review_status='shared_native_conflict_preserved')
            decision = True
        decisions[candidate] = decision
    accounted.update(candidates)


def validate_unassigned_item(
    *,
    accepted_unassigned: Any,
    accounted: Any,
    aliases: Any,
    allow_omissions: Any,
    asset_ids: Any,
    item: Dict[str, Any],
    prior: Any,
    raw: Any,
    unassigned: Any,
) -> None:
    """One pass of validate_mapping: account for one item the reviewer left unassigned."""
    if not isinstance(item, dict):
        raise ValueError('Invalid unmatched candidate receipt')
    ident = item.get('candidate_id')
    role = item.get('classification')
    if allow_omissions and ident in aliases and (ident in accounted or ident in unassigned):
        raw.setdefault('mapping_normalizations', []).append(
            {
                'candidate_id': ident,
                'reason': 'Redundant unmatched receipt for an already accounted native candidate',
                'receipt': item,
            }
        )
        if ident in accounted and role == 'uncertain':
            for obj in raw['objects']:
                if ident in obj['candidate_ids']:
                    obj['keep_ids'] = list(dict.fromkeys([*obj['keep_ids'], ident]))
                    obj['status'] = 'incomplete'
        elif ident in unassigned:
            previous = next(u for u in accepted_unassigned if u['candidate_id'] == ident)
            if previous['classification'] != role:
                previous.update(
                    classification='uncertain',
                    reason='Unmatched native classifications conflict; content preserved',
                )
        return
    if ident not in aliases or ident in accounted or ident in unassigned:
        raise ValueError('Account for an unmatched native candidate exactly once')
    if (
        role not in ('context', 'unsupported', 'uncertain', 'image_owned')
        or not isinstance(item.get('reason'), str)
        or not item['reason'].strip()
    ):
        raise ValueError('Explain the source relation of unmatched native content')
    if role == 'image_owned' and item.get('asset_id') not in asset_ids:
        if not allow_omissions:
            raise ValueError('Image ownership requires a registered asset')
        raw.setdefault('mapping_normalizations', []).append(
            {
                'candidate_id': ident,
                'proposed_classification': role,
                'proposed_asset_id': item.get('asset_id'),
                'reason': 'Unregistered image ownership cannot authorize deletion; content preserved',
            }
        )
        item.update(
            classification='uncertain',
            asset_id='',
            review_status='unregistered_image_owner_preserved',
            reason='No registered image owner; native content preserved. ' + item['reason'],
        )
    witness = item.get('duplicate_of')
    if isinstance(witness, dict):
        target = next((obj for obj in raw['objects'] if obj['id'] == witness.get('source_id')), None)
        refs = witness.get('candidate_ids')
        surviving = (
            (set(target['keep_ids']) | (set(prior.get(target['id'], [])) - set(target.get('drop_prior_ids', []))))
            if target
            else set()
        )
        if (
            target
            and target['status'] != 'uncertain'
            and isinstance(refs, list)
            and refs
            and all(isinstance(ref, str) for ref in refs)
            and ident not in refs
            and set(refs) <= surviving
        ):
            target['candidate_ids'].append(ident)
            target.setdefault('duplicate_witnesses', []).append({'candidate_id': ident, **witness})
            accounted.add(ident)
            raw.setdefault('mapping_normalizations', []).append(
                {
                    'candidate_id': ident,
                    'source_id': target['id'],
                    'reason': 'Explicit surviving native witness binds the duplicate to its source',
                    'duplicate_of': witness,
                }
            )
            return
    if role == 'unsupported':
        item['review_status'] = 'no_physical_replacement_witness_preserved'
    unassigned.add(ident)
    accepted_unassigned.append(item)


def validate_mapping(
    raw: Dict[str, Any],
    objects: List[Any],
    aliases: Dict[str, Any],
    asset_ids: Dict[str, Any],
    prior: Optional[Dict[str, Any]] = None,
    allow_omissions: bool = False,
) -> Dict[str, Any]:
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get('objects'), list)
        or not isinstance(raw.get('unassigned'), list)
    ):
        raise ValueError('Account for source objects and every native candidate')
    prior = prior or {}
    source = {o['id']: o for o in objects}
    seen = set()
    accounted = set()
    decisions = {}

    def preserve(item: Dict[str, Any], reason: str) -> None:
        raw.setdefault('mapping_normalizations', []).append(
            {
                'source_id': item['id'],
                'reason': reason,
                'proposed_candidate_ids': item.get('candidate_ids'),
                'proposed_keep_ids': item.get('keep_ids'),
                'proposed_drop_prior_ids': item.get('drop_prior_ids', []),
            }
        )
        known = []
        for field in ('candidate_ids', 'keep_ids'):
            values = item.get(field, [])
            if isinstance(values, list):
                known.extend(k for k in values if isinstance(k, str) and k in aliases)
        known = list(dict.fromkeys(known))
        item.update(
            candidate_ids=known,
            keep_ids=known,
            drop_prior_ids=[],
            status='uncertain',
            review_status='invalid_source_decision_preserved',
            reason=reason + '; native content preserved',
        )

    for item_index, item in enumerate(raw['objects']):
        validate_mapping_item(
            accounted=accounted,
            aliases=aliases,
            allow_omissions=allow_omissions,
            asset_ids=asset_ids,
            decisions=decisions,
            item=item,
            item_index=item_index,
            preserve=preserve,
            prior=prior,
            raw=raw,
            seen=seen,
            source=source,
        )
    missing_source = set(source) - seen
    if missing_source:
        if not allow_omissions:
            raise ValueError('Missing frozen source objects: ' + ','.join(sorted(missing_source)))
        raw['objects'].extend(
            {
                'id': ident,
                'candidate_ids': [],
                'keep_ids': [],
                'status': 'incomplete',
                'reason': 'No explicit mapping receipt was returned for this frozen source object',
                'review_status': 'model_omitted_source',
            }
            for ident in sorted(missing_source)
        )
    unassigned = set()
    accepted_unassigned = []
    for item in raw['unassigned']:
        validate_unassigned_item(
            accepted_unassigned=accepted_unassigned,
            accounted=accounted,
            aliases=aliases,
            allow_omissions=allow_omissions,
            asset_ids=asset_ids,
            item=item,
            prior=prior,
            raw=raw,
            unassigned=unassigned,
        )
    raw['unassigned'] = accepted_unassigned
    missing_native = set(aliases) - accounted - unassigned
    if missing_native:
        if not allow_omissions:
            raise ValueError(
                'Every supplied native candidate needs a source receipt; missing: ' + ','.join(sorted(missing_native))
            )
        raw['unassigned'].extend(
            {
                'candidate_id': ident,
                'classification': 'uncertain',
                'reason': 'Model omitted this native candidate; it remains unreviewed and is preserved',
                'review_status': 'model_omitted_native',
            }
            for ident in sorted(missing_native)
        )
    return raw
