"""Where to look in the source and what a source inventory reply must contain."""

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


def bounds(row: Dict[str, Any]) -> np.ndarray:
    points = [row['points'], *[np.asarray(p) for p in row.get('attachment_bounds', [])]]
    p = np.concatenate(points)
    return np.r_[p.min(0), p.max(0)]


def scopes(rows: List[Any], size: Tuple[Any, ...], scene: Optional[Dict[str, Any]] = None) -> Tuple[Any, ...]:
    """Spatial indexing locates inspection regions, never duplicate identity."""
    shapes = [r for r in rows if r['layer'] == 'shape' and 'segment' not in r]
    span = max(128.0, min(256.0, max(size) / 8))
    buckets = {}
    for row in shapes:
        p = bounds(row)
        center = (p[:2] + p[2:]) / 2
        key = tuple(np.floor(center / span).astype(int))
        buckets.setdefault(key, []).append(row)
    result = []
    parts = (scene or {}).get('parts', {})
    for key, members in sorted(buckets.items()):
        boxes = np.asarray([bounds(r) for r in members])
        low = boxes[:, :2].min(0)
        high = boxes[:, 2:].max(0)
        # Context permits inaccurate endpoints to find their actual source
        # occurrence. It does not require two predictions to overlap.
        pad = max(24.0, min(96.0, 0.2 * max(high - low)))
        box = np.r_[np.maximum(0, low - pad), np.minimum(size, high + pad + 1)]
        keys = {key for row in members for key in row.get('endpoint_nodes', ()) if key in parts}
        node_boxes = [np.asarray(parts[k]['bbox_2d'], float) for k in keys]
        if node_boxes:
            node_boxes = np.asarray(node_boxes)
            box = np.r_[
                np.maximum(0, np.minimum(box[:2], node_boxes[:, :2].min(0) - 8)),
                np.minimum(size, np.maximum(box[2:], node_boxes[:, 2:].max(0) + 9)),
            ]
        result.append({'id': 'scope_%03d' % len(result), 'box': box, 'rows': list(members), 'context_keys': keys})
    # A route touching several inspection regions must be compared with ALL
    # their shape recoveries in one source ledger. Nearest-region assignment
    # would silently hide a competitor on the other side of a bucket boundary.
    parent = list(range(len(result)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    assigned = []
    outside = []
    for row in rows:
        if row['layer'] != 'arrows':
            continue
        b = bounds(row)
        choices = []
        for index, region in enumerate(result):
            q = region['box']
            if np.any(b[:2] > q[2:]) or np.any(q[:2] > b[2:]):
                continue
            # A crossing or a large bounding box is context, not a reason to
            # join disconnected line reviews into one enormous network call.
            # This only locates competitors; source pixels still decide them.
            from .stroke_geometry import distances

            related = False
            for shape in region['rows']:
                pair = shape.get('endpoint_nodes')
                if pair and row.get('endpoint_nodes') and set(pair) == set(row['endpoint_nodes']):
                    related = True
                    break
                tolerance = max(12.0, min(32.0, 0.12 * shape['length']))
                shape_coverage = float(np.mean(distances(shape['points'], [row['points']]) < tolerance))
                arrow_coverage = float(np.mean(distances(row['points'], [shape['points']]) < tolerance))
                if min(shape_coverage, arrow_coverage) >= 0.5 or (
                    max(shape_coverage, arrow_coverage) >= 0.8 and min(shape_coverage, arrow_coverage) >= 0.2
                ):
                    related = True
                    break
            if not related:
                continue
            choices.append(index)
        if choices:
            for index in choices[1:]:
                parent[find(index)] = find(choices[0])
            assigned.append((row, choices[0]))
        else:
            outside.append(row)
    groups = {}
    for index, region in enumerate(result):
        groups.setdefault(find(index), []).append(region)
    merged = {}
    for ident, (key, regions) in enumerate(sorted(groups.items())):
        boxes = np.asarray([r['box'] for r in regions])
        merged[key] = {
            'id': 'scope_%03d' % ident,
            'box': np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)],
            'rows': [row for r in regions for row in r['rows']],
            'context_keys': set().union(*(r['context_keys'] for r in regions)),
        }
    for row, index in assigned:
        region = merged[find(index)]
        region['rows'].append(row)
        b = bounds(row)
        region['box'] = np.r_[
            np.maximum(0, np.minimum(region['box'][:2], b[:2] - 16)),
            np.minimum(size, np.maximum(region['box'][2:], b[2:] + 17)),
        ]
    return list(merged.values()), outside


def validate_inventory(
    raw: Dict[str, Any], size: Tuple[Any, ...], assets: Set[Any], *, allow_partial: bool = False
) -> Dict[str, Any]:
    if not isinstance(raw, dict) or not isinstance(raw.get('objects'), list):
        raise ValueError('Return source objects and uncertainty')
    seen = set()
    for obj in raw['objects']:
        if not isinstance(obj, dict):
            raise ValueError('Invalid source object')
        ident = obj.get('id')
        b = np.asarray(obj.get('bbox', []), float)
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError('Source object IDs must be unique')
        seen.add(ident)
        original_box = b.copy()
        if b.shape == (4,):
            b = np.r_[np.minimum(b[:2], b[2:]), np.maximum(b[:2], b[2:])]
        if (
            b.shape != (4,)
            or not np.isfinite(b).all()
            or np.any(b[:2] < -1)
            or np.any(b[2:] > np.array(size))
            or np.any(b[2:] < b[:2])
            or not np.any(b[2:] > b[:2])
        ):
            raise ValueError(
                'Source '
                + str(ident)
                + ' bbox '
                + str(obj.get('bbox'))
                + ' must use CLEAN pixel centers inside '
                + str(list(size))
            )
        clipped = np.clip(b, 0, np.tile(np.asarray(size) - 1, 2))
        if not np.array_equal(clipped, original_box):
            reason = 'one_pixel_canvas_edge_convention' if np.array_equal(b, original_box) else 'locator_corner_order'
            obj['source_bbox_normalization'] = {
                'before': original_box.tolist(),
                'after': clipped.tolist(),
                'reason': reason,
            }
            obj['bbox'] = clipped.tolist()
        if obj.get('kind') not in ('line', 'arrow', 'bundle', 'frame', 'image_content', 'uncertain'):
            raise ValueError('Unknown source object role')
        if not isinstance(obj.get('description'), str) or not obj['description'].strip():
            raise ValueError('Describe actual visible source content')
        if allow_partial:
            if obj['kind'] == 'image_content' and obj.get('asset_id') not in assets:
                raw.setdefault('inventory_normalizations', []).append(
                    {
                        'source_id': ident,
                        'proposed_kind': 'image_content',
                        'proposed_asset_id': obj.get('asset_id'),
                        'reason': 'No registered image owner; this source cannot authorize deletion',
                    }
                )
                obj.update(
                    kind='uncertain',
                    asset_id='',
                    visible_count=None,
                    count_status='uncertain',
                    review_status='unregistered_image_owner_preserved',
                )
            count = obj.get('visible_count')
            certainty = obj.get('count_status', 'exact')
            members = obj.get('members')
            if isinstance(members, list) and all(
                isinstance(m, dict) and isinstance(m.get('description'), str) for m in members
            ):
                members = [m['description'] for m in members]
                obj['members'] = members
            multiple = obj['kind'] in ('line', 'arrow') and type(count) is int and count > 1
            unverified = (
                obj['kind'] == 'bundle'
                and certainty == 'exact'
                and (
                    not isinstance(members, list)
                    or len(members) != count
                    or not all(isinstance(m, str) and m.strip() for m in members)
                    or len(set(members)) != count
                )
            )
            if multiple or unverified or certainty == 'uncertain' and count is not None:
                obj['source_count_normalization'] = {
                    'proposed_count': count,
                    'proposed_kind': obj['kind'],
                    'reason': 'Physical members were not independently enumerated; count remains unverified',
                }
                obj.update(visible_count=None, count_status='uncertain')
                if multiple:
                    obj['kind'] = 'bundle'
        count = obj.get('visible_count')
        certainty = obj.get('count_status', 'exact')
        if certainty not in ('exact', 'uncertain'):
            raise ValueError('Source counts must distinguish observed members from uncertainty')
        if certainty == 'uncertain':
            if count is not None:
                raise ValueError('Uncounted source paths require visible_count=null; never infer all-to-all counts')
        elif type(count) is not int or count < 1:
            raise ValueError('Count visible physical paths, not dash fragments')
        if obj['kind'] in ('line', 'arrow') and certainty == 'exact' and count != 1:
            raise ValueError(
                'A line/arrow source ID names one physical connection; use separate IDs for different endpoints'
            )
        if obj['kind'] == 'bundle' and certainty == 'exact':
            members = obj.get('members')
            if (
                not isinstance(members, list)
                or len(members) != count
                or not all(isinstance(m, str) and m.strip() for m in members)
                or len(set(members)) != count
            ):
                raise ValueError(
                    'An exact bundle count requires an explicit source description for every physical member; otherwise return count_status=uncertain and visible_count=null'
                )
        if obj['kind'] == 'image_content' and obj.get('asset_id') not in assets:
            raise ValueError(
                'Image-owned content needs an existing asset ID from '
                + str(sorted(assets))
                + '; unregistered native diagram content is not image-owned'
            )
    return raw


def summary(row, alias, box, scale):
    p = row['points']
    indices = np.unique(np.linspace(0, len(p) - 1, min(9, len(p))).astype(int))
    points = (p[indices] - np.asarray(box[:2]) + 0.5) * scale - 0.5
    return {
        'id': alias,
        'branch': row['layer'],
        'points': np.round(points, 2).tolist(),
        'heads': row.get('heads'),
        'style': {
            k: v
            for k, v in row['style'].items()
            if k in ('color', 'stroke', 'fill', 'width_px', 'dash', 'fill_opacity')
        },
        'native_ref': row['refs'],
        'closed': bool(row.get('closed')),
        'source_endpoint_context': row.get('source_endpoint_context', []),
    }
