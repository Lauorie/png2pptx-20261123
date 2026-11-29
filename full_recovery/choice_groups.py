"""Group competing candidates and describe what a reviewer is shown and may choose."""

from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import LineString
from .handoff import resample, distances


def protect_parallel_pairs(rows: List[Any], pairs: List[Any], rgb: np.ndarray) -> Tuple[Any, ...]:
    """Keep demonstrated distinct source strokes before any fallible review."""
    from .line_identity import separate_parallel_sources, distinct_source_routes

    table = {r['id']: r for r in rows}
    kept = []
    protected = []
    for pair in pairs:
        if pair.get('native_endpoint_identity_uncertain'):
            # Nearby source strokes cannot settle this uncertain association;
            # keep the existing source/native review instead of certifying two
            # distinct occurrences from local stroke bands at a crossing.
            kept.append(pair)
            continue
        if pair.get('nomination') == 'matching_filled_route':
            kept.append(pair)
            continue
        if distinct_source_routes(rgb, table[pair['a']], table[pair['b']]):
            protected.append(pair)
            continue
        a, b = sorted((table[pair['a']], table[pair['b']]), key=lambda r: r['length'])
        ap, bp = a['points'], b['points']
        straight = all(np.quantile(distances(r['points'], [r['points'][[0, -1]]]), 0.95) < 1.0 for r in (a, b))
        color = a['style'].get('stroke') or a['style'].get('color', '#000000')
        other_color = b['style'].get('stroke') or b['style'].get('color', '#000000')
        if straight and separate_parallel_sources(
            rgb, ap[[0, -1]], bp[[0, -1]], color, max(4.0, pair['p90_px'] + 2.0), other_color
        ):
            protected.append(pair)
            continue
        kept.append(pair)
    return kept, protected


def candidate_components(rows: Sequence[Any]) -> Dict[str, Any]:
    """Couple only whole-contour/segment edits of the SAME native object.

    Shared nodes, endpoints, owners and heads do not make routes duplicates.
    Independent subpaths can be retained/deleted independently.
    """
    links = {r['id']: {r['id']} for r in rows}
    for row in rows:
        parent = 'shape:' + row.get('parent_key', '')
        if parent in links:
            links[row['id']].add(parent)
            links[parent].add(row['id'])
    components = {}
    for ident in links:
        if ident in components:
            continue
        members = set()
        pending = [ident]
        while pending:
            current = pending.pop()
            if current in members:
                continue
            members.add(current)
            pending.extend(links[current] - members)
        for member in members:
            components[member] = members
    return components


def comparison_groups(pairs: List[Any], rows: Sequence[Any] = ()) -> List[Any]:
    """Group direct competitors and actual native edit dependencies.

    Shared endpoints do not couple independently editable connections. Batching
    comparisons is separate from choosing a survivor for each source route.
    """
    remaining = list(pairs)
    groups = []
    ids = {p[k] for p in pairs for k in ('a', 'b')}
    dependencies = {n: {n} for n in ids}
    dependencies.update(candidate_components(rows))
    while remaining:
        component = [remaining.pop(0)]
        nodes = {component[0]['a'], component[0]['b']}
        while True:
            linked = [p for p in remaining if (dependencies[p['a']] | dependencies[p['b']]) & nodes]
            if not linked:
                break
            component.extend(linked)
            nodes.update(n for p in linked for n in (p['a'], p['b']))
            remaining = [p for p in remaining if p not in linked]
        groups.append(component)
    return groups


def allowed_branches(batch: List[Any], rows: List[Any], scene: Dict[str, Any], styles: Dict[str, Any]) -> List[Any]:
    """Only native editability limits choices; geometry never chooses quality."""
    if any(r.get('immutable_border') for r in rows):
        return ['shape']
    return [branch for branch in ('shape', 'arrows') if any(r['layer'] == branch for r in rows)]


def connection_route(row: Dict[str, Any]) -> bool:
    """Source-presence review is for connectors, never faces or decorations."""
    if row.get('closed') or 'segment' in row or row.get('filled_route'):
        return False
    if any(h not in (None, 'none') for h in row.get('heads', ())):
        return True
    if not row.get('network_nodes') or 'points' not in row:
        return False
    return np.quantile(distances(row['points'], [row['points'][[0, -1]]]), 0.95) <= max(2.0, 0.03 * row['length'])


def validate_choice(raw: Dict[str, Any], allowed: Sequence[Any] = ('shape', 'arrows', 'none')) -> Dict[str, Any]:
    """One branch choice; echoed input metadata never becomes another decision."""
    if (
        not isinstance(raw, dict)
        or raw.get('keep') not in allowed
        or not isinstance(raw.get('reason'), str)
        or not raw['reason'].strip()
    ):
        raise ValueError('Return one allowed keep value and a short source-based reason')
    return {'keep': raw['keep'], 'reason': raw['reason']}


def comparison_box(rows: List[Any], size: Tuple[Any, ...], padding: int = 18) -> Tuple[Any, ...]:
    """Keep complete competing geometry; clip read-only peers to this view.

    A long node/rail displayed as context must not enlarge a local comparison
    into a whole-diagram source inventory. Candidate paths and attached heads
    still contribute their entire extent, including displaced alternatives.
    """
    points = np.concatenate(
        [row['points'] for row in rows] + [np.asarray(b) for row in rows for b in row.get('attachment_bounds', [])]
    )
    bounds = np.r_[points.min(0) - padding, points.max(0) + padding]
    return tuple(
        int(v)
        for v in np.rint(
            [max(0, bounds[0]), max(0, bounds[1]), min(size[0], bounds[2] + 1), min(size[1], bounds[3] + 1)]
        )
    )


def enclosing_context_keys(rows: List[Any], scene: Dict[str, Any], styles: Dict[str, Any]) -> Set[Any]:
    """Retain existing painted enclosures behind a native comparison.

    Endpoint nodes alone leave white recoveries invisible on a white slide.
    These shared native faces are read-only context, never extra competitors.
    Their full bounds do not enlarge the candidate-bounded SOURCE viewport.
    """
    from shapely.ops import unary_union
    from shape_integration.styling.geometry import footprint

    selected = {k for row in rows for k in (*row['keys'], row.get('parent_key'))}
    paths = unary_union([LineString(row['points']) for row in rows])
    found = set()
    for key, part in scene['parts'].items():
        paint = styles.get(key, {})
        if (
            key in selected
            or part.get('status', 'ok') != 'ok'
            or not part.get('commands')
            or paint.get('fill') is None
            or paint.get('fill_opacity', 1) <= 0
        ):
            continue
        surface, error = footprint(part)
        if not error and surface.area > 0 and surface.buffer(0.5).covers(paths):
            found.add(key)
    return found


def source_span_evidence(nodes, table, definitions):
    """Read-only extent evidence; it never changes geometry or chooses a branch."""
    result = {}
    for alias, n in nodes.items():
        points = table[n]['points']
        items = []
        for definition in definitions:
            observed = resample([np.asarray(definition['source_path'], float)])
            delta = distances(observed, [points])
            index = ((observed[:, None] - points[None, :]) ** 2).sum(2).argmin(1)
            items.append(
                {
                    'source_id': definition['id'],
                    'median_distance_px': round(float(np.median(delta)), 2),
                    'p90_distance_px': round(float(np.quantile(delta, 0.9)), 2),
                    'native_path_interval': [
                        round(float(index.min()) / max(1, len(points) - 1), 3),
                        round(float(index.max()) / max(1, len(points) - 1), 3),
                    ],
                }
            )
        result[alias] = items
    return result


def candidate_branch_labels(rows: List[Any]) -> Dict[str, Any]:
    """Opaque provenance labels avoid inferring heads from a branch name."""
    layers = list(dict.fromkeys(row['layer'] for row in rows))
    return {layer: f'B{i+1}' for i, layer in enumerate(layers)}
