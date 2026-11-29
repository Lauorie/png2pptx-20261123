"""Apply reviewed choices: keep the selected branch in each overlap and everything outside it."""

from typing import Any, Dict, List

import numpy as np
from .handoff import distances


def apply_choices(rows: List[Any], choices: List[Any]) -> Dict[str, Any]:
    """Keep the selected branch within each overlap; preserve everything outside."""
    table = {r['id']: r for r in rows}
    removed = []
    retained = set()
    guards = []
    decisions = {}
    for choice in choices:
        only_arrows = {table[n]['layer'] for n in choice['candidate_ids']} == {'arrows'}
        if only_arrows and choice.get('source_kind') != 'image_content':
            # Composition reconciles branch intersections. It has no second
            # deletion authority inside an already delivered arrow branch.
            # A line an image keeps in its own pixels is such an intersection:
            # the image is the competitor, although it is not a candidate row.
            retained.update(choice['candidate_ids'])
            continue
        keep = (
            choice['keep_ids']
            if 'keep_ids' in choice
            else [n for n in choice['candidate_ids'] if table[n]['layer'] == choice['keep']]
        )
        keep = list(keep)
        # A local match is not permission to remove the rest of a frame.
        # Check every native contour point, including remote sides that a
        # close-up or an appealing callout notch can otherwise hide.
        for ident in choice['candidate_ids']:
            row = table[ident]
            if ident in keep or row['layer'] != 'shape' or not (row.get('closed') or 'segment' in row):
                continue
            replacements = [table[n] for n in keep if table[n]['layer'] == 'arrows']
            if not replacements:
                continue
            tolerance = max(3.0, 2 * float(row.get('style', {}).get('width_px') or 1.0))
            paths = [p for r in replacements for p in r.get('paths', [r['points']])]
            covered = float(np.mean(distances(row['points'], paths) <= tolerance))
            if covered < 0.95:
                keep.append(ident)
                guards.append(
                    {
                        'retained': ident,
                        'replacement_ids': [r['id'] for r in replacements],
                        'covered_fraction': round(covered, 4),
                        'tolerance_px': tolerance,
                        'reason': 'Partial replacement cannot delete a complete native border',
                    }
                )
        for ident in choice['candidate_ids']:
            decision = ident in keep
            if ident in decisions and decisions[ident] != decision:
                raise ValueError('Overlapping branch decisions disagree: ' + ident)
            decisions[ident] = decision
        retained.update(keep)
        removed.extend(
            {'remove': n, 'keepers': keep, 'keep_branch': choice.get('keep', 'explicit_candidates')}
            for n in choice['candidate_ids']
            if n not in keep
        )
    deleted = {r['remove'] for r in removed}
    # A head may serve multiple shafts. Delete it only with its last user.
    live_keys = {k for r in rows if r['id'] not in deleted and r['layer'] == 'shape' for k in r['keys']}
    live_heads = {ref for r in rows if r['id'] not in deleted for ref in r.get('attachment_refs', [])}
    shape_keys = sorted({k for n in deleted if table[n]['layer'] == 'shape' for k in table[n]['keys']} - live_keys)
    suppression = {}
    subpaths = {}
    for n in deleted:
        row = table[n]
        if 'segment' in row:
            suppression.setdefault(row['refs'][0], []).append(row['segment'])
        if 'subpath' in row:
            subpaths.setdefault(row['refs'][0], []).extend(row.get('subpaths', [row['subpath']]))
    drop_names = {
        ref
        for n in deleted
        if table[n]['layer'] == 'shape' and 'segment' not in table[n] and 'subpath' not in table[n]
        for ref in table[n]['refs']
    }
    drop_names.update(ref for n in deleted for ref in table[n].get('attachment_refs', []))
    drop_names -= live_heads
    for ref, indices in list(subpaths.items()):
        part = next(r for r in rows if r.get('subpath_count') and r['refs'][0] == ref)
        if len(set(indices)) == part['subpath_count']:
            shape_keys.append(part['parent_key'])
            drop_names.add(ref)
            del subpaths[ref]
    return {
        'drop_shape_keys': shape_keys,
        'drop_shape_names': sorted(drop_names),
        'shape_segment_suppression': {k: sorted(set(v)) for k, v in suppression.items() if k not in drop_names},
        'shape_subpath_suppression': {k: sorted(set(v)) for k, v in subpaths.items()},
        'drop_arrow_names': sorted(table[n]['key'] for n in deleted if table[n]['layer'] == 'arrows'),
        'retained_shape_keys': sorted(
            {
                k
                for n in retained
                if table[n]['layer'] == 'shape'
                for k in (table[n]['keys'] or [table[n].get('parent_key')])
                if k
            }
        ),
        'removed': removed,
        'conflicting_components_retained': [],
        'native_frame_guards': guards,
    }
