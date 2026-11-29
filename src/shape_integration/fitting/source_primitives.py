"""Source-backed repair of small repeated primitives; no diagram templates.

Visible fill components establish identity, not geometry. Complete perimeter
measurements supply all exported coordinates. Extra occurrences need a unique
existing family and owner; labels, dots, connectors and hidden shapes abstain.
"""

from typing import Any, Dict, Iterator

import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from .adapter import union_bounds
from .source_primitive_steps import (
    add_missing_primitives,
    commit_additions,
    find_source_components,
    measure_components,
    refit_assigned_parts,
)  # noqa: F401  older modules import them from here


def groups(local: Dict[str, Any], scale: float) -> Iterator[Any]:
    eligible = [
        p
        for p in local['parts']
        if p.get('status') == 'ok'
        and (
            p['kind'] == 'ellipse'
            or p['kind'] == 'rectangle'
            and abs(p['parameters']['angle_radians']) < math.radians(0.5)
            and min(np.asarray(p['bbox_2d'])[2:] - np.asarray(p['bbox_2d'])[:2]) < 24 * scale
        )
        and min(np.asarray(p['bbox_2d'])[2:] - np.asarray(p['bbox_2d'])[:2]) >= 8 * scale
    ]
    families = []
    for p in sorted(eligible, key=lambda p: np.prod(np.asarray(p['bbox_2d'])[2:] - np.asarray(p['bbox_2d'])[:2])):
        span = np.asarray(p['bbox_2d'])[2:] - np.asarray(p['bbox_2d'])[:2]
        for family in families:
            old = np.median([np.asarray(q['bbox_2d'])[2:] - np.asarray(q['bbox_2d'])[:2] for q in family], axis=0)
            if family[0]['kind'] == p['kind'] and np.max(np.maximum(span / old, old / span)) < 1.5:
                family.append(p)
                break
        else:
            families.append([p])
    for family in families:
        typical = np.median([np.asarray(p['bbox_2d'])[2:] - np.asarray(p['bbox_2d'])[:2] for p in family], axis=0)
        columns = []
        for p in sorted(family, key=lambda p: p['bbox_2d'][0]):
            if columns and p['bbox_2d'][0] - columns[-1][-1]['bbox_2d'][0] < 2 * typical[0]:
                columns[-1].append(p)
            else:
                columns.append([p])
        for column in columns:
            if len(column) >= 3:
                yield column, typical


def reconcile_declared_roles(*, audits: Any, group: Any, local: Any) -> None:
    """Make the declared roles of a group of primitives agree, recording what was changed."""
    declared = local.get('declared_ownership')
    if declared is not None:
        roles = declared.setdefault('retained_roles', {})
        known = {roles[p['id']] for p in group if p['id'] in roles}
        missing_roles = [p for p in group if p['id'] not in roles]
        if (
            len(known) == 1
            and known <= {'body', 'contour', 'intrinsic_stroke'}
            and all(
                p.get('diagnostics', {}).get('source_primitive_registration', {}).get('added') for p in missing_roles
            )
        ):
            for part in group:
                measured = part.get('diagnostics', {}).get('source_primitive_registration', {})
                if part['id'] not in roles and measured.get('added'):
                    roles[part['id']] = next(iter(known))
                    if 'uncertain_parts' in declared:
                        declared['uncertain_parts'] = [
                            ident for ident in declared['uncertain_parts'] if ident != part['id']
                        ]
                    audits.append(
                        {
                            'applied': False,
                            'metadata_only': True,
                            'reason': 'source_measured_family_role_restored',
                            'part_id': part['id'],
                            'inherited_role': roles[part['id']],
                        }
                    )


def register(local, job, clean, *, owned_regions=()):
    from .frame_edges import measure as rectangle
    from .source_ellipses import measure as ellipse

    frame = job['frame']
    crop = frame['source_crop_half_open']
    size = frame['actual_crop_input_size_px']
    scale = max(size[i] / (crop[i + 2] - crop[i]) for i in (0, 1))
    rgb = np.asarray(clean.convert('RGB'))
    audits = []
    additions = []
    for group, typical in groups(local, scale):
        reconcile_declared_roles(audits=audits, group=group, local=local)
        boxes = np.array([p['bbox_2d'] for p in group])
        kind = group[0]['kind']
        lo = np.maximum(0, np.floor(boxes[:, :2].min(0) - 2 * typical)).astype(int)
        hi = np.minimum(clean.size, np.ceil(boxes[:, 2:].max(0) + 2 * typical)).astype(int)
        if np.any(hi <= lo):
            continue
        tile = rgb[lo[1] : hi[1], lo[0] : hi[0]]
        pixels = tile.reshape(-1, 3)
        colors, counts = np.unique(pixels // 8, axis=0, return_counts=True)
        sets = []
        find_source_components(
            colors=colors,
            counts=counts,
            group=group,
            kind=kind,
            lo=lo,
            pixels=pixels,
            scale=scale,
            sets=sets,
            tile=tile,
            typical=typical,
        )
        if len(sets) != 1:
            if sets:
                audits.append(
                    {
                        'applied': False,
                        'reason': 'source_primitive_pigment_ambiguous',
                        'parts': [p['id'] for p in group],
                    }
                )
            continue
        found = sets[0]
        comps = found['components']
        source = np.array([c['box'] for c in comps])
        pigment = found['pigment']
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        targets = (source[:, :2] + source[:, 2:]) / 2
        ii, jj = linear_sum_assignment(np.linalg.norm((centers[:, None] - targets[None]) / typical, axis=2))
        assigned = dict(zip(ii, jj))
        ordered = sorted(assigned, key=lambda i: centers[i, 1])

        # Omission gaps can separate an end member from the dense part of the
        # same column. Bound identity by that member's nearest source neighbor,
        # rather than letting the smallest gap elsewhere veto the whole family.
        def reach(j: int) -> float:
            gaps = np.abs(targets[:, 1] - targets[j, 1])
            gaps = gaps[gaps > 0]
            return max(typical[1], float(gaps.min()) / 2) if len(gaps) else typical[1]

        if np.any(np.diff(targets[[assigned[i] for i in ordered], 1]) <= 0) or any(
            abs(centers[i, 0] - targets[j, 0]) > 2 * typical[0] or abs(centers[i, 1] - targets[j, 1]) > reach(j)
            for i, j in assigned.items()
        ):
            continue
        unmatched = [i for i in range(len(group)) if i not in assigned]
        if unmatched:
            # More predictions than source members is a coverage conflict,
            # not permission to invent members or silently skip registration.
            audits.append(
                {
                    'applied': False,
                    'reason': 'source_primitive_count_conflict',
                    'kind': kind,
                    'parts': [p['id'] for p in group],
                    'observed_parts': len(group),
                    'source_components': len(comps),
                    'source_boxes': [c['box'].tolist() for c in comps],
                    'unmatched_parts': [group[i]['id'] for i in unmatched],
                    'missing_members_recovered': False,
                }
            )
        measured = {}
        measure_components(
            clean=clean,
            comps=comps,
            ellipse=ellipse,
            found=found,
            hi=hi,
            kind=kind,
            lo=lo,
            measured=measured,
            pigment=pigment,
            rectangle=rectangle,
            scale=scale,
            typical=typical,
        )
        # A missing member is added only after this entire visible family has
        # complete source contours. A partial source fragment stays a conflict.
        complete = len(measured) == len(comps)
        missing = [j for j in range(len(comps)) if j not in jj]
        if missing:
            audits.append(
                {
                    'applied': False,
                    'reason': 'source_primitive_count_conflict',
                    'kind': kind,
                    'parts': [p['id'] for p in group],
                    'observed_parts': len(group),
                    'source_components': len(comps),
                    'source_boxes': [c['box'].tolist() for c in comps],
                    'complete_perimeters': complete,
                    'missing_members_recovered': False,
                }
            )
        conflict = audits[-1] if missing else None
        added_count = 0
        refit_assigned_parts(assigned=assigned, audits=audits, group=group, kind=kind, measured=measured, scale=scale)
        if not complete or not missing:
            continue
        identity = job.get('identity_bbox_local')
        # A fallible target hint can cut a family whose existing members have
        # already been measured outside it. Those owned, complete perimeters
        # establish the family's extent without adopting unrelated source parts.
        matched = source[list(assigned.values())]
        family_extent = np.r_[matched[:, :2].min(0), matched[:, 2:].max(0)]
        effective_extent = (
            np.r_[np.minimum(identity[:2], family_extent[:2]), np.maximum(identity[2:], family_extent[2:])]
            if identity
            else family_extent
        )
        added_count = add_missing_primitives(
            added_count=added_count,
            additions=additions,
            audits=audits,
            centers=centers,
            comps=comps,
            effective_extent=effective_extent,
            family_extent=family_extent,
            group=group,
            kind=kind,
            local=local,
            measured=measured,
            missing=missing,
            owned_regions=owned_regions,
            scale=scale,
            typical=typical,
        )
        if conflict is not None:
            conflict['missing_members_recovered'] = added_count == len(missing)
    commit_additions(additions=additions, local=local)
    local['parts'].extend(additions)
    if any(a.get('applied') for a in audits):
        local['bbox_2d'] = union_bounds(local['parts'])
        if 'part_counts' in local:
            local['part_counts'].update(
                observed=len(local['parts']), succeeded=sum(p['status'] == 'ok' for p in local['parts'])
            )
    return audits
