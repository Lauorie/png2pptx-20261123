"""Whole-component occlusion; internal part order belongs to geometry recovery."""

from typing import Any, Dict, List, Tuple

import heapq
import numpy as np
from shapely.geometry import GeometryCollection, Point, box
from shapely.ops import unary_union
from .geometry import footprint
from .occlusion_paint_order import (
    interleave_named_parts,
    order_internal_by_paint,
    source_frame_orders,
    stable_order,
    visible_stroke_in_face,
)  # noqa: F401  older modules import them from here

PROTOCOL = 'shape_integration.component_occlusion.6'


def relation_batches(pairs: List[Any], limit: int) -> List[Any]:
    """Never shrink unrelated overlap components into one model input crop."""
    parent = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for pair in pairs:
        a, b = find(pair['a']), find(pair['b'])
        if a != b:
            parent[b] = a
    components = {}
    for pair in pairs:
        components.setdefault(find(pair['a']), []).append(pair)
    return [group[i : i + limit] for group in components.values() for i in range(0, len(group), limit)]


def discover(table: Dict[str, Any], options: Dict[str, Any]) -> Tuple[Any, ...]:
    geoms = {}
    issues = {}
    edges = []
    pending = []
    members = {}
    for key, part in table.items():
        geoms[key], error = footprint(part)
        if error:
            issues[key] = error
        members.setdefault(part['object_id'], []).append(key)
    components = {oid: unary_union([geoms[k] for k in keys]) for oid, keys in members.items()}
    open_lines = {oid: unary_union([geoms[k] for k in keys if geoms[k].area == 0]) for oid, keys in members.items()}
    component_issues = {
        oid: [k for k in keys if k in issues] for oid, keys in members.items() if any(k in issues for k in keys)
    }
    keys = list(components)
    tol = options['geometry_tolerance_px']
    for i, a in enumerate(keys):
        ga = components[a]
        if ga.is_empty:
            continue
        for b in keys[i + 1 :]:
            gb = components[b]
            if gb.is_empty or not ga.intersects(gb):
                continue
            # Equal outlines do not establish either direction.
            if ga.hausdorff_distance(gb) <= tol:
                pending.append({'a': a, 'b': b, 'kind': 'coincident'})
                continue
            if a not in component_issues and ga.area > 0 and ga.buffer(tol).covers(gb):
                edges.append({'back': a, 'front': b, 'origin': 'contains'})
                continue
            if b not in component_issues and gb.area > 0 and gb.buffer(tol).covers(ga):
                edges.append({'back': b, 'front': a, 'origin': 'contains'})
                continue
            # An invalid interior path does not invalidate the observed outer
            # container's inclusion of this component. Partial overlaps still
            # abstain: no repaired polygon or guessed silhouette is introduced.
            if a in component_issues or b in component_issues:
                pending.append({'a': a, 'b': b, 'kind': 'unsupported_geometry'})
                continue
            inner = (
                ga.buffer(-tol).intersection(gb.buffer(-tol)).area
                if ga.area > 0 and gb.area > 0
                else ga.buffer(-tol).intersection(gb).length
                if ga.area > 0
                else gb.buffer(-tol).intersection(ga).length
                if gb.area > 0
                else 0
            )
            # Eroding two mixed node/wire components removes their open lines.
            # A connector can still enter the other component's face. Nominate
            # that source-order question through the existing relation review;
            # neither geometry nor component type chooses which one is in front.
            line_contact = (
                open_lines[a].intersection(gb.buffer(-tol)).length > tol
                or open_lines[b].intersection(ga.buffer(-tol)).length > tol
            )
            if inner > options['minimum_overlap_area_px'] or line_contact:
                pending.append({'a': a, 'b': b, 'kind': 'partial_overlap'})
    return geoms, {
        'protocol': PROTOCOL,
        'scope': 'components',
        'component_parts': members,
        'part_owners': {k: p['object_id'] for k, p in table.items()},
        'edges': edges,
        'pending': pending,
        'geometry_issues': issues,
        'component_geometry_issues': component_issues,
    }


def order(scene: Dict[str, Any], table: Dict[str, Any], relations: Dict[str, Any]) -> Dict[str, Any]:
    if relations.get('scope') != 'components':
        raise ValueError('Expected component occlusion relations; old part-level runs must stay frozen')
    owners = {k: p['object_id'] for k, p in table.items()}
    ids = [k for k in scene['objects'] if k in set(owners.values())]
    edges = relations['edges']
    conflicts = []
    if any(e['back'] not in ids or e['front'] not in ids or e['back'] == e['front'] for e in edges):
        raise ValueError('Occlusion endpoints must be two different whole components')
    # A contradictory partial-overlap claim must not reset the entire slide.
    # Containment is established before the visual pair review; retain these
    # constraints and add each observed relation only if it stays acyclic.
    effective = []
    rejected = []
    children = {oid: {e['front'] for e in edges if e.get('origin') == 'contains' and e['back'] == oid} for oid in ids}
    # Resolve overlapping containers before incidental overlaps with their
    # children. Otherwise one child-vs-rear-frame claim can reverse the group.
    priority = lambda e: (e.get('origin') != 'contains', -len(children[e['back']] | children[e['front']]))
    for edge in sorted(edges, key=priority):
        if any(
            e['back'] == edge['front'] and e['front'] == edge['back'] and priority(e) == priority(edge) for e in edges
        ):
            rejected.append({**edge, 'reason': 'contradictory_pair'})
            conflicts.append({'type': 'contradictory_pair', 'objects': [edge['back'], edge['front']]})
            continue
        _, cycle = stable_order(ids, [(e['back'], e['front']) for e in effective + [edge]])
        if cycle:
            rejected.append({**edge, 'reason': 'conflicts_with_existing_order'})
            conflicts.append({'type': 'cross_group_cycle', 'objects': cycle, 'rejected_edge': edge})
        else:
            effective.append(edge)
    object_order, _ = stable_order(ids, [(e['back'], e['front']) for e in effective])
    # Preserve the fitting result's internal ordering, including inferred hidden parts.
    part_orders = {oid: [k for k in scene['objects'][oid]['part_keys'] if k in table] for oid in object_order}
    flat = [k for oid in object_order for k in part_orders[oid]]
    return {
        **relations,
        'object_order': object_order,
        'part_orders': part_orders,
        'flat_order': flat,
        'effective_edges': effective,
        'unapplied_edges': rejected,
        'order_conflicts': conflicts,
    }


def paint(geom, style, unknown=False):
    if geom.is_empty:
        return geom
    if style is None or unknown:
        return geom if geom.area > 0 else geom.buffer(7)
    items = []
    if style.get('fill') is not None and style.get('fill_opacity', 1) == 1 and geom.area > 0:
        items.append(geom)
    if style.get('stroke') and style.get('width_px', 0) > 0:
        edge = geom.boundary if geom.area > 0 else geom
        # Entire stroked band is conservatively unavailable, including unknown dash gaps.
        items.append(edge.buffer(style['width_px'] / 2 + 0.5))
    return unary_union(items) if items else GeometryCollection()


def exclusions(key, geoms, relations, styles):
    """Only confirmed foreground components block source evidence.

    Explicit internal order also applies to an unambiguously attached surface
    divider. Containment or list order alone never establishes occlusion.
    """
    owner = relations['part_owners'][key]
    adj = {}
    for e in relations['effective_edges']:
        adj.setdefault(e['back'], set()).add(e['front'])
    ahead = set()
    todo = list(adj.get(owner, ()))
    while todo:
        v = todo.pop()
        if v in ahead:
            continue
        ahead.add(v)
        todo.extend(adj.get(v, ()))
    rank = {k: i for i, k in enumerate(relations.get('flat_order', []))}
    interleaved = 'cross_part_effective_edges' in relations
    blocks = [
        paint(geoms[k], styles.get(k))
        for oid in ahead
        if oid != owner
        for k in relations['component_parts'][oid]
        if geoms[key].intersects(geoms[k]) and (not interleaved or rank[k] > rank[key])
    ]
    # An explicit source-observed internal relation is also real occlusion.
    # Unspecified list order never hides evidence; cyclic claims abstain.
    internal = {}
    for e in relations.get('internal_model_edges', []):
        internal.setdefault(e['back'], set()).add(e['front'])
    for e in relations.get('cross_part_effective_edges', []):
        internal.setdefault(e['back'], set()).add(e['front'])
    # These are inherited from an explicit face order, not the generic
    # containment/endpoint heuristics. Rendering and source sampling must agree:
    # a rear grid divider must not measure the front face's unrelated ink.
    for e in relations.get('internal_style_edges', []):
        if e.get('origin') == 'divider_follows_observed_face_order':
            internal.setdefault(e['back'], set()).add(e['front'])
    foreground = set()
    todo = list(internal.get(key, ()))
    while todo:
        part = todo.pop()
        if part in foreground:
            continue
        foreground.add(part)
        todo.extend(internal.get(part, ()))
    if key not in foreground:
        blocks.extend(
            paint(geoms[k], styles.get(k)) for k in foreground if k in geoms and geoms[key].intersects(geoms[k])
        )
    return unary_union(blocks) if blocks else GeometryCollection()
