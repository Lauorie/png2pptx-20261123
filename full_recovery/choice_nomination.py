"""Nominate whole native routes that duplicate each other for comparison."""

import numpy as np
from shapely.geometry import Polygon, LineString
from .handoff import strokes, resample, distances, arrow_strokes, json_part_id
from .choice_parts import shared_native_span


def nominate(rows, source_rgb=None):
    # Shape may store its head separately while arrows include the tip in the
    # route. Compare their complete visible extents without changing native
    # geometry; otherwise short arrows become two unrelated existence checks.
    normalized = []
    for row in rows:
        heads = row.get('attachment_bounds', [])
        if not heads or row.get('filled_route'):
            normalized.append(row)
            continue
        points = row['points'].copy()
        points[[0, -1]] = row.get('node_endpoints', points[[0, -1]])
        width = row.get('style', {}).get('width_px') or 1
        for vertices in heads:
            vertices = np.asarray(vertices)
            center = vertices.mean(0)
            side = int(np.linalg.norm(center - points[0]) > np.linalg.norm(center - points[-1]))
            axis = points[-1] - points[-2] if side else points[0] - points[1]
            normal = np.array([-axis[1], axis[0]]) / max(np.linalg.norm(axis), 1e-6)
            width = max(width, float(np.ptp(vertices @ normal)) / 2)
        normalized.append(
            {
                **row,
                'points': points,
                'length': float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                'style': {**row.get('style', {}), 'width_px': width},
            }
        )
    rows = normalized
    straight_ids = {
        r['id']
        for r in rows
        if not r.get('closed')
        and 'segment' not in r
        and np.quantile(distances(r['points'], [r['points'][[0, -1]]]), 0.95) < 1.0
    }
    curved_ids = {
        r['id']
        for r in rows
        if 'segment' not in r
        and np.quantile(distances(r['points'], [r['points'][[0, -1]]]), 0.9) > max(3.0, 0.1 * r['length'])
    }
    from collections import Counter

    node_counts = Counter(
        (tuple(r['endpoint_nodes']), r['layer'])
        for r in rows
        if r.get('endpoint_nodes') and not r.get('closed') and 'segment' not in r
    )
    pairs = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            if a['layer'] == b['layer'] and (
                a['layer'] != 'shape'
                or a.get('closed')
                or b.get('closed')
                or any('segment' in r or r.get('filled_face') for r in (a, b))
            ):
                continue
            filled = a if a.get('filled_route') else b if b.get('filled_route') else None
            if filled is not None:
                other = b if filled is a else a
                if other['id'] in filled['competing_arrows']:
                    pairs.append(
                        {
                            'id': 'pair_%03d' % len(pairs),
                            'a': a['id'],
                            'b': b['id'],
                            'p90_px': 0.0,
                            'nomination': 'matching_filled_route',
                        }
                    )
                continue
            ap, bp = a['points'], b['points']
            reverse = np.linalg.norm(ap[0] - bp[-1]) + np.linalg.norm(ap[-1] - bp[0]) < np.linalg.norm(
                ap[0] - bp[0]
            ) + np.linalg.norm(ap[-1] - bp[-1])
            # Appearance differences are precisely what branch selection must
            # resolve; colour/head mismatches must not hide overlapping routes.
            # Nominate using the visible stroke footprint as well as route
            # length. Two short, thick fits must not escape review merely
            # because their centre lines differ by a few source pixels.
            tolerance = max(
                2.0,
                0.045 * min(a['length'], b['length']),
                (a.get('style', {}).get('width_px') or 1) + (b.get('style', {}).get('width_px') or 1),
            )
            ends = bp[::-1] if reverse else bp
            endpoint_error = max(np.linalg.norm(ap[0] - ends[0]), np.linalg.norm(ap[-1] - ends[-1]))
            if (
                a['layer'] != b['layer']
                and a['id'] in straight_ids
                and b['id'] in straight_ids
                and min(a['length'], b['length']) / max(a['length'], b['length']) >= 0.8
                and endpoint_error <= min(max(10.0, 1.5 * tolerance), 0.15 * min(a['length'], b['length']))
            ):
                # Use the same bounded localization uncertainty for both end
                # and shaft tests, including the coarse bounding-box test.
                # Only comparable complete straight spans qualify; short
                # fragments cannot join unrelated routes through this rule.
                tolerance = max(tolerance, endpoint_error)
            # Endpoint-node assignment is fallible. A distant divider and an
            # external connector cannot compete just because both touch the
            # same large boxes; apply the existing spatial gate first.
            if np.any(ap.max(0) < bp.min(0) - tolerance) or np.any(bp.max(0) < ap.min(0) - tolerance):
                continue
            # Curved routes can recover the same source loop with different
            # starts/attachments. Endpoint-node identity is fallible here.
            # Nominate by the whole contour; distinct visible source curves
            # are still protected before any ownership decision.
            curved = [r['id'] in curved_ids for r in (a, b)]
            if (
                a['layer'] != b['layer']
                and all('segment' not in r for r in (a, b))
                and (all(curved) or all(not r.get('closed') for r in (a, b)) and any(curved))
            ):
                lo = np.maximum(ap.min(0), bp.min(0))
                hi = np.minimum(ap.max(0), bp.max(0))
                intersection = float(np.maximum(hi - lo, 0).prod())
                union = float(np.ptp(ap, axis=0).prod() + np.ptp(bp, axis=0).prod() - intersection)
                d = max(float(np.quantile(distances(ap, [bp]), 0.9)), float(np.quantile(distances(bp, [ap]), 0.9)))
                coverage = min(
                    float(np.mean(distances(ap, [bp]) <= tolerance)), float(np.mean(distances(bp, [ap]) <= tolerance))
                )
                if union > 0 and intersection / union >= 0.5 and coverage >= 0.55:
                    pairs.append(
                        {
                            'id': 'pair_%03d' % len(pairs),
                            'a': a['id'],
                            'b': b['id'],
                            'p90_px': d,
                            'shared_visible_span_fraction': coverage,
                            'nomination': 'overlapping_curved_routes',
                        }
                    )
                    continue
                # One native polyline can contain sections from several
                # connections. Whole-route endpoint/coverage checks miss its
                # competition with separate shape routes. Couple actual
                # continuous overlap, not every object near a node or crop.
                shared = shared_native_span(ap, bp, tolerance) if all(not r.get('closed') for r in (a, b)) else 0.0
                if shared > 2 * tolerance:
                    pairs.append(
                        {
                            'id': 'pair_%03d' % len(pairs),
                            'a': a['id'],
                            'b': b['id'],
                            'p90_px': d,
                            'shared_native_span': True,
                            'shared_span_px': float(shared),
                            'nomination': 'overlapping_native_span',
                        }
                    )
                    continue
            # An open visible arc may recover a closed outline behind a node.
            # Other closure mismatches still require a separate comparison.
            if a.get('closed', False) != b.get('closed', False):
                continue
            same_nodes = bool(a.get('endpoint_nodes') and a.get('endpoint_nodes') == b.get('endpoint_nodes'))
            if same_nodes and all(
                node_counts[(tuple(a['endpoint_nodes']), layer)] == 1 for layer in ('shape', 'arrows')
            ):
                # Quality differences include wrong curvature and attachment
                # sides. A pixel-distance gate previously hid exactly these
                # competitors, leaving two versions of one connection alive.
                d = max(float(np.quantile(distances(ap, [bp]), 0.9)), float(np.quantile(distances(bp, [ap]), 0.9)))
                pairs.append(
                    {
                        'id': 'pair_%03d' % len(pairs),
                        'a': a['id'],
                        'b': b['id'],
                        'p90_px': d,
                        'nomination': 'same_endpoint_nodes',
                        'unique_endpoint_pair': True,
                    }
                )
                continue
            # A complete short connection can be part of a much longer native
            # route, including a return curve followed by a node chain. Its
            # terminal pair need not equal the long route's terminal pair.
            # Nominate a genuinely shorter span by shared node identities.
            # Comparable complete spans use the spatial checks below: two
            # crossing dividers can share the same large containing faces.
            # This only opens a SOURCE comparison; it authorizes no deletion.
            embedded = [
                (short, long)
                for short, long in ((a, b), (b, a))
                if short.get('endpoint_nodes') and set(short['endpoint_nodes']) <= set(long.get('network_nodes', ()))
            ]
            if (
                embedded
                and min(a['length'], b['length']) / max(a['length'], b['length']) < 0.8
                and not a.get('closed')
                and all('segment' not in r and not r.get('filled_face') for r in (a, b))
            ):
                short, long = min(embedded, key=lambda pair: pair[0]['length'])
                d = float(np.quantile(distances(short['points'], [long['points']]), 0.9))
                pairs.append(
                    {
                        'id': 'pair_%03d' % len(pairs),
                        'a': a['id'],
                        'b': b['id'],
                        'p90_px': d,
                        'nomination': 'embedded_endpoint_span',
                        'shared_native_span': True,
                        'source_endpoint_nodes': list(short['endpoint_nodes']),
                    }
                )
                continue
            span = not same_nodes and len(set(a.get('network_nodes', ())) & set(b.get('network_nodes', ()))) >= 2
            short, long = sorted((a, b), key=lambda r: r['length'])
            partial = (
                not a.get('closed')
                and not b.get('closed')
                and 'segment' not in a
                and 'segment' not in b
                and not any(h not in (None, 'none') for h in short.get('heads', ()))
                and not (a.get('endpoint_nodes') and b.get('endpoint_nodes') and not same_nodes)
                and short['length'] / long['length'] >= 0.2
                and np.quantile(distances(short['points'], [long['points']]), 0.95) <= tolerance
            )
            span = span or partial
            # A visible gap can duplicate a longer straight shaft. A loop or
            # decoration merely passing the same nodes is not that shaft.
            if (
                span
                and not partial
                and any(
                    np.quantile(distances(r['points'], [r['points'][[0, -1]]]), 0.95)
                    > max(2.0, r.get('style', {}).get('width_px') or 1)
                    for r in (a, b)
                )
            ):
                continue
            # Shared nodes do not identify a particular parallel port/route.
            # Keep the stroke-scale tolerance; a node-radius allowance can
            # collapse all parallel bus/grid lines between the same two boxes.
            # One branch may extend beneath node fills while the other stops
            # at their borders. Shared endpoint identity covers this difference.
            if not (same_nodes or span) and min(a['length'], b['length']) / max(a['length'], b['length']) < 0.8:
                continue
            if not span and not a.get('closed', False) and endpoint_error > max(10.0, 1.5 * tolerance):
                continue
            ds = [float(np.quantile(distances(ap, [bp]), 0.9)), float(np.quantile(distances(bp, [ap]), 0.9))]
            d = ds[0 if a['length'] <= b['length'] else 1] if span else max(ds)
            if d > tolerance:
                continue
            if a.get('filled_face') and b.get('filled_face'):
                pa, pb = Polygon(a['filled_face']), Polygon(b['filled_face'])
                # Adjacent opaque faces intentionally share a native boundary.
                # Suppressing one side could put the surviving half-stroke
                # behind its neighbour's fill. Independent line/arrow objects
                # are still eligible, as are overlapping duplicate faces.
                if pa.is_valid and pb.is_valid and pa.intersection(pb).area <= 0.01 * min(pa.area, pb.area):
                    continue
            pairs.append(
                {
                    'id': 'pair_%03d' % len(pairs),
                    'a': a['id'],
                    'b': b['id'],
                    'p90_px': d,
                    'shared_native_span': bool(partial),
                    'nomination': 'same_endpoint_nodes'
                    if same_nodes
                    else 'shared_network_span'
                    if span
                    else 'mutual_route_proximity',
                }
            )
    # A shifted terminal can be assigned to its neighbour even though both
    # branches recover the same node-owned route. Nominate mutually nearest
    # remaining complete paths within their existing endpoint-node uncertainty.
    # This adds comparison only; no geometry, native survivor or source count
    # is inferred from the association.
    involved = {pair[side] for pair in pairs for side in ('a', 'b')}
    remaining = [
        row
        for row in rows
        if row['id'] not in involved
        and row.get('network_nodes')
        and not row.get('closed')
        and 'segment' not in row
        and not row.get('filled_route')
    ]
    remaining_by_id = {row['id']: row for row in remaining}
    associations = []
    for index, a in enumerate(remaining):
        for b in remaining[index + 1 :]:
            if a['layer'] == b['layer'] or not set(a['network_nodes']).intersection(b['network_nodes']):
                continue
            if min(a['length'], b['length']) / max(a['length'], b['length']) < 0.8:
                continue
            ap, bp = a['points'], b['points']
            if np.linalg.norm(ap[0] - bp[-1]) + np.linalg.norm(ap[-1] - bp[0]) < np.linalg.norm(
                ap[0] - bp[0]
            ) + np.linalg.norm(ap[-1] - bp[-1]):
                bp = bp[::-1]
            error = max(float(np.linalg.norm(ap[0] - bp[0])), float(np.linalg.norm(ap[-1] - bp[-1])))
            uncertainty = (a.get('node_radius_px') or 0) + (b.get('node_radius_px') or 0)
            if error > uncertainty:
                continue
            # Node uncertainty may explain translation, not an unrelated
            # direction or route. Compare complete paths after removing only
            # their centre displacement, with the SAME stroke-scale tolerance
            # used above. A shared large node must not nominate a diagonal
            # internal mark against a nearby vertical input connection.
            ac = ap - (ap[0] + ap[-1]) / 2
            bc = bp - (bp[0] + bp[-1]) / 2
            tolerance = max(
                2.0,
                0.045 * min(a['length'], b['length']),
                (a.get('style', {}).get('width_px') or 1) + (b.get('style', {}).get('width_px') or 1),
            )
            centered = max(float(np.quantile(distances(ac, [bc]), 0.9)), float(np.quantile(distances(bc, [ac]), 0.9)))
            if centered > tolerance:
                continue
            middle = max(float(np.median(distances(ap, [bp]))), float(np.median(distances(bp, [ap]))))
            cost = error + middle
            associations.append((cost, a['id'], b['id']))
    emitted = set()
    while True:
        nearest = {}
        for cost, a, b in associations:
            if a in emitted or b in emitted:
                continue
            for left, right in ((a, b), (b, a)):
                proposal = (cost, right)
                if left not in nearest or proposal < nearest[left]:
                    nearest[left] = proposal
        mutual = [
            (ident, other, cost)
            for ident, (cost, other) in sorted(nearest.items())
            if ident < other and nearest.get(other, (None, None))[1] == ident
        ]
        if not mutual:
            break
        for ident, other, cost in mutual:
            ap, bp = remaining_by_id[ident]['points'], remaining_by_id[other]['points']
            deviation = max(float(np.quantile(distances(ap, [bp]), 0.9)), float(np.quantile(distances(bp, [ap]), 0.9)))
            pairs.append(
                {
                    'id': 'pair_%03d' % len(pairs),
                    'a': ident,
                    'b': other,
                    'nomination': 'unpaired_node_route',
                    'p90_px': deviation,
                    'endpoint_pairing_cost_px': cost,
                    'native_endpoint_identity_uncertain': True,
                }
            )
            emitted.update((ident, other))
    if source_rgb is not None:
        from .source_route_nomination import nominate as source_nominate

        for pair in source_nominate(rows, source_rgb, pairs):
            pair['id'] = 'pair_%03d' % len(pairs)
            pairs.append(pair)
    return pairs
