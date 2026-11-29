"""The steps of registering source primitives for one group of parts: find the components, measure them, refit the assigned parts, add the missing ones."""

from typing import Any, Dict, List
import copy
import hashlib
import json
import cv2
import numpy as np
from .paths import box_commands, ellipse_commands
from .adapter import bounds


def commit_additions(*, additions: List[Dict[str, Any]], local: Dict[str, Any]) -> None:
    for part in additions:
        # Added source measurements use the same valid point/part contract as
        # ordinary observations so a future bounded edit can reuse them.
        p = part['parameters']
        theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        a = p['angle_radians']
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        if part['kind'] == 'ellipse':
            xy = (np.c_[np.cos(theta), np.sin(theta)] * [p['width'] / 2, p['height'] / 2]) @ rot.T + p['center']
        else:
            from .paths import rectangle_corners

            xy = rectangle_corners([*p['center'], p['width'], p['height'], a])
        ids = [part['id'] + '_p' + str(i) for i in range(len(xy))]
        observed = {'id': part['id'], 'kind': part['kind'], 'point_ids': ids}
        part.update(observed_point_ids=ids, observed_part=observed)
        if 'observation' in local:
            local['observation']['parts'].append(copy.deepcopy(observed))
            local['observation']['points'].extend({'id': pid, 'xy': point.tolist()} for pid, point in zip(ids, xy))
        if 'points' in local:
            from .frames import FitFrame

            frame = FitFrame.from_metadata(local['frame'])
            local['points'].extend(
                {
                    'id': pid,
                    'key': [*part['key'][:-1], pid],
                    'xy_local': point.tolist(),
                    'xy_global': frame.to_global(point),
                    'xy_original': frame.to_original(point),
                }
                for pid, point in zip(ids, xy)
            )


def add_missing_primitives(
    *,
    added_count: int,
    additions: List[Dict[str, Any]],
    audits: List[Dict[str, Any]],
    centers: Any,
    comps: Any,
    effective_extent: Any,
    family_extent: Any,
    group: List[Dict[str, Any]],
    kind: str,
    local: Dict[str, Any],
    measured: Any,
    missing: List[int],
    owned_regions: Any,
    scale: float,
    typical: Any,
) -> int:
    for j in missing:
        b = comps[j]['box']
        m = measured[j]
        if np.any(b[:2] < effective_extent[:2] - typical) or np.any(b[2:] > effective_extent[2:] + typical):
            audits.append(
                {
                    'applied': False,
                    'reason': 'missing_member_outside_measured_family_extent',
                    'source_box': b.tolist(),
                    'family_extent': family_extent.tolist(),
                }
            )
            continue
        if any(
            np.all(b[:2] >= np.asarray(region)[:2]) and np.all(b[2:] <= np.asarray(region)[2:])
            for region in owned_regions
        ):
            continue
        # Another registered part cannot be copied as this family's child.
        center = np.array(m['parameters']['center'])
        if any(
            p['kind'] == kind and np.linalg.norm(center - np.array(p['parameters']['center'])) < 0.5 * min(typical)
            for p in [*local['parts'], *additions]
            if p.get('status') == 'ok'
        ):
            continue
        template = group[int(np.argmin(np.linalg.norm(centers - center, axis=1)))]
        declared = local.get('declared_ownership')
        role = (declared or {}).get('retained_roles', {}).get(template['id'])
        if declared is not None and (
            role not in ('body', 'contour', 'intrinsic_stroke')
            or any(declared.get('retained_roles', {}).get(p['id']) != role for p in group)
        ):
            audits.append(
                {
                    'applied': False,
                    'reason': 'source_member_family_role_unresolved',
                    'family_part': template['id'],
                    'source_box': b.tolist(),
                }
            )
            continue
        part = copy.deepcopy(template)
        ident = (
            'source_primitive_'
            + hashlib.sha256(
                json.dumps([kind, np.round(b / scale, 2).tolist()], separators=(',', ':')).encode()
            ).hexdigest()[:12]
        )
        if any(p['id'] == ident for p in [*local['parts'], *additions]):
            audits.append(
                {
                    'applied': False,
                    'reason': 'source_member_identity_conflict',
                    'part_id': ident,
                    'source_box': b.tolist(),
                }
            )
            continue
        part.update(id=ident, key=[*template['key'][:-1], ident], parameters=copy.deepcopy(m['parameters']))
        part['observed_point_ids'] = []
        part['observed_part'] = {'id': ident, 'kind': kind, 'source_measured': True}
        part['diagnostics'] = {
            'source_primitive_registration': {
                'added': True,
                'source_family_part_id': template['id'],
                **({'source_family_role': role} if role is not None else {}),
                **copy.deepcopy(m),
            }
        }
        update(part)
        additions.append(part)
        audits.append(
            {
                'applied': True,
                'added': True,
                'reason': 'complete_unrepresented_source_primitive',
                'part_id': ident,
                'kind': kind,
                'family_parts': [p['id'] for p in group],
                'measured_owned_family_extent': family_extent.tolist(),
                **copy.deepcopy(m),
            }
        )
        if declared is not None:
            declared.setdefault('retained_roles', {})[ident] = role
        added_count += 1
    return added_count


def refit_assigned_parts(
    *,
    assigned: Dict[int, int],
    audits: List[Dict[str, Any]],
    group: List[Dict[str, Any]],
    kind: str,
    measured: Any,
    scale: float,
) -> None:
    for i, j in assigned.items():
        if j not in measured:
            continue
        part = group[i]
        m = measured[j]
        before = copy.deepcopy(part['parameters'])
        params = m['parameters']
        if (
            max(
                np.linalg.norm(np.array(before['center']) - params['center']),
                abs(before['width'] - params['width']),
                abs(before['height'] - params['height']),
            )
            < 0.35 * scale
        ):
            continue
        part['parameters'] = copy.deepcopy(params)
        update(part)
        a = {
            'applied': True,
            'reason': 'complete_source_primitive_perimeter',
            'part_id': part['id'],
            'kind': kind,
            'before': before,
            'after': params,
            **{k: v for k, v in m.items() if k != 'parameters'},
        }
        part['diagnostics']['source_primitive_registration'] = copy.deepcopy(a)
        audits.append(a)


def measure_components(
    *,
    clean: Any,
    comps: Any,
    ellipse: Any,
    found: Any,
    hi: Any,
    kind: str,
    lo: Any,
    measured: Any,
    pigment: Any,
    rectangle: Any,
    scale: float,
    typical: Any,
) -> None:
    for j, c in enumerate(comps):
        if kind == 'rectangle':
            b = c['box']
            params = {
                'center': ((b[:2] + b[2:]) / 2).tolist(),
                'width': b[2] - b[0],
                'height': b[3] - b[1],
                'angle_radians': 0.0,
            }
            # The fill locator is independent of the stroke centerlines.
            # Do not skip a complete measurement because this locator is aligned.
            b, a = rectangle(
                params,
                clean,
                c['box'],
                source_scale=scale,
                source_identity=True,
                fill_pigment=pigment,
                identity_displacement_px=2 * max(typical),
                allow_aligned=True,
            )
            if b is None:
                continue
            measured[j] = {
                'parameters': {
                    'center': [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
                    'width': b[2] - b[0],
                    'height': b[3] - b[1],
                    'angle_radians': 0.0,
                },
                'source_fill': pigment.tolist(),
                'source_stroke': a['sides'][0]['source_pigment'],
                'source_width_px': None,
                'measurement': a,
            }
        else:
            b = np.array(c['box'])
            a0 = np.maximum(0, np.floor(b[:2] - 9 * scale)).astype(int)
            a1 = np.minimum(clean.size, np.ceil(b[2:] + 9 * scale)).astype(int)
            component = (found['labels'] == c['label']).astype('uint8')
            # A complete isolated fill is measured in a small local tile;
            # labels and connected neighbouring pigments cannot enter it.
            local_mask = np.zeros((a1[1] - a0[1], a1[0] - a0[0]), 'uint8')
            x0, y0 = np.maximum(a0, lo)
            x1, y1 = np.minimum(a1, hi)
            local_mask[y0 - a0[1] : y1 - a0[1], x0 - a0[0] : x1 - a0[0]] = component[
                y0 - lo[1] : y1 - lo[1], x0 - lo[0] : x1 - lo[0]
            ]
            m = ellipse(clean.crop((*a0, *a1)), local_mask, pigment, scale)
            if m is None:
                continue
            m['parameters']['center'] = (np.array(m['parameters']['center']) + a0).tolist()
            measured[j] = m


def find_source_components(
    *,
    colors: Any,
    counts: Any,
    group: List[Dict[str, Any]],
    kind: str,
    lo: Any,
    pixels: Any,
    scale: float,
    sets: Any,
    tile: Any,
    typical: Any,
) -> None:
    for index in np.argsort(counts)[-20:][::-1]:
        pigment = np.median(pixels[(pixels // 8 == colors[index]).all(1)], axis=0)
        if pigment.min() > 245 or pigment.max() < 80:
            continue
        mask = (np.linalg.norm(tile.astype(float) - pigment, axis=2) < 12).astype('uint8')
        if kind == 'ellipse':
            # Remove thin same-pigment connectors from a filled node's
            # identity locator. Actual perimeter still comes from CLEAN.
            diameter = max(3, int(round(3 * scale)) | 1)
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
            )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        comps = []
        for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if (
                0.5 * typical[0] <= w <= 1.5 * typical[0]
                and 0.5 * typical[1] <= h <= 1.5 * typical[1]
                and area >= (0.65 if kind == 'ellipse' else 0.6) * w * h
                and x > 0
                and y > 0
                and x + w < tile.shape[1]
                and y + h < tile.shape[0]
            ):
                comps.append({'box': np.array([x, y, x + w, y + h], float) + np.tile(lo, 2) - 0.5, 'label': label})
        if len(comps) < 3 or not 0.75 <= len(group) / len(comps) <= 4 / 3:
            continue
        if any(
            len(old['components']) == len(comps)
            and np.max(
                abs(np.sort([c['box'] for c in comps], axis=0) - np.sort([c['box'] for c in old['components']], axis=0))
            )
            < 2 * scale
            for old in sets
        ):
            continue
        sets.append({'components': comps, 'pigment': pigment, 'labels': labels})


def update(part: Dict[str, Any]) -> None:
    # A measured contour must not export stale geometry from a reused seed.
    for name in ('_preserved_original_commands', '_preserved_native_parameters_original'):
        part.pop(name, None)
    p = part['parameters']
    a = p['angle_radians']
    part['commands'] = (
        box_commands([*p['center'], p['width'], p['height'], a])
        if part['kind'] == 'rectangle'
        else ellipse_commands(
            p['center'],
            [np.cos(a) * p['width'] / 2, np.sin(a) * p['width'] / 2],
            [-np.sin(a) * p['height'] / 2, np.cos(a) * p['height'] / 2],
        )
    )
    part['bbox_2d'] = bounds(part['commands'])
