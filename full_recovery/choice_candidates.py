"""List the native objects that compete to represent the same source line."""

import numpy as np
from .handoff import strokes, resample, distances, arrow_strokes, json_part_id
from .choice_parts import attach_heads, colour, filled_routes, filled_terminals, port_node  # noqa: F401  older modules import them from here


def candidates(scene, styles, arrows):
    rows = []
    for key, p in scene['parts'].items():
        s = styles.get(key, {})
        if p.get('status') != 'ok' or not s.get('stroke'):
            continue
        commands = p.get('commands', [])
        if not commands:
            continue
        if any(c[0] == 'Z' for c in commands):
            contours = strokes(commands)
            native = p.get('native_parameters_original')
            curved_native = bool(native and (p.get('kind') != 'rectangle' or native.get('preset')))
            if len(contours) == 1 and (curved_native or p.get('kind') == 'path' and not native and not s.get('fill')):
                pts = resample(contours)
                length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                if length >= 12:
                    rows.append(
                        {
                            'id': 'shape:' + key,
                            'layer': 'shape',
                            'owner': p['object_id'],
                            'key': key,
                            'keys': [key],
                            'refs': [p['object_id'] + '/' + json_part_id(key)],
                            'points': pts,
                            'heads': ['none', 'none'],
                            'style': s,
                            'length': length,
                            'closed': True,
                            'immutable_border': bool(curved_native and s.get('fill')),
                        }
                    )
            if native and (p.get('kind') != 'rectangle' or native.get('preset')):
                continue
            if any(c[0] not in ('M', 'L', 'Z') for c in commands):
                continue
            vertices = np.asarray([c[1:3] for c in commands if c[0] in ('M', 'L')], float)
            if np.linalg.norm(vertices[0] - vertices[-1]) < 1e-5:
                vertices = vertices[:-1]
            if not 3 <= len(vertices) <= 32:
                continue
            delta = np.roll(vertices, -1, axis=0) - vertices
            for i in range(len(vertices)):
                route = vertices[[i, (i + 1) % len(vertices)]]
                length = float(np.linalg.norm(route[1] - route[0]))
                if length < 12:
                    continue
                rows.append(
                    {
                        'id': 'shape:' + key + '::segment' + str(i),
                        'layer': 'shape',
                        'owner': p['object_id'],
                        'key': key + '::segment' + str(i),
                        'parent_key': key,
                        'keys': [],
                        'refs': [p['object_id'] + '/' + json_part_id(key)],
                        'segment': int(i),
                        'immutable_border': bool(native),
                        'filled_face': vertices.tolist() if s.get('fill') else None,
                        'points': resample([route]),
                        'heads': ['none', 'none'],
                        'style': s,
                        'length': length,
                    }
                )
            continue
        if s.get('fill'):
            continue
        lines = strokes(commands)
        if len(lines) > 1:
            from .compound_routes import recognize

            compound = recognize(lines, s.get('width_px') or 1.0)
            if compound is not None:
                points = resample([compound.pop('points')])
                rows.append(
                    {
                        'id': 'shape:' + key,
                        'layer': 'shape',
                        'owner': p['object_id'],
                        'key': key,
                        'keys': [key],
                        'refs': [p['object_id'] + '/' + json_part_id(key)],
                        'points': points,
                        'paths': lines,
                        'style': s,
                        'length': float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                        **compound,
                    }
                )
                continue
            # A curved shaft and its short attached stroked head are one
            # native route. Keeping the head as an independent competitor
            # leaves an orphan mark when the shaft loses branch selection.
            if len(lines) == 2 and any(c[0] == 'C' for c in commands):
                lengths = [float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) for line in lines]
                body = int(np.argmax(lengths))
                head = 1 - body
                ends = np.asarray(lines[body])[[0, -1]]
                tips = np.asarray(lines[head])[[0, -1]]
                attached = float(np.linalg.norm(ends[:, None] - tips[None, :], axis=2).min())
                if lengths[head] <= 0.2 * lengths[body] and attached <= max(1.0, s.get('width_px') or 1.0):
                    rows.append(
                        {
                            'id': 'shape:' + key,
                            'layer': 'shape',
                            'owner': p['object_id'],
                            'key': key,
                            'keys': [key],
                            'refs': [p['object_id'] + '/' + json_part_id(key)],
                            'points': resample([lines[body]]),
                            'heads': ['none', 'none'],
                            'style': s,
                            'length': lengths[body],
                            'attached_stroked_head': True,
                        }
                    )
                    continue
            if any(c[0] not in ('M', 'L', 'C') for c in commands) or sum(c[0] == 'M' for c in commands) != len(lines):
                continue
            from .compound_routes import terminal_groups

            grouped = set()
            for a, b, compound in terminal_groups(lines, s.get('width_px') or 1.0):
                grouped.update((a, b))
                points = resample([compound.pop('points')])
                rows.append(
                    {
                        'id': 'shape:' + key + '::subpath' + str(a),
                        'layer': 'shape',
                        'owner': p['object_id'],
                        'key': key + '::subpath' + str(a),
                        'parent_key': key,
                        'keys': [],
                        'refs': [p['object_id'] + '/' + json_part_id(key)],
                        'subpath': a,
                        'subpaths': [a, b],
                        'subpath_count': len(lines),
                        'points': points,
                        'paths': [lines[a], lines[b]],
                        'style': s,
                        'length': float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                        **compound,
                    }
                )
            # A compound can store many independent connections in one native
            # custom path. Each M-started route gets its own evidence/ownership;
            # deleting one never deletes its unrelated siblings.
            for index, line in enumerate(lines):
                if index in grouped:
                    continue
                points = resample([line])
                length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                if length < 4:
                    continue
                rows.append(
                    {
                        'id': 'shape:' + key + '::subpath' + str(index),
                        'layer': 'shape',
                        'owner': p['object_id'],
                        'key': key + '::subpath' + str(index),
                        'parent_key': key,
                        'keys': [],
                        'refs': [p['object_id'] + '/' + json_part_id(key)],
                        'subpath': index,
                        'subpath_count': len(lines),
                        'points': points,
                        'heads': ['none', 'none'],
                        'style': s,
                        'length': length,
                    }
                )
            continue
        if not lines:
            continue
        points = resample(lines)
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if length < 4:
            continue
        refs = [p['object_id'] + '/' + json_part_id(key)]
        heads = ['none', 'none']
        attachments = []
        node_endpoints = points[[0, -1]].copy()
        for side, endpoint in enumerate((points[0], points[-1])):
            dots = []
            for k, d in scene['parts'].items():
                ds = styles.get(k, {})
                if d.get('object_id') != p['object_id'] or not isinstance(ds.get('fill'), str):
                    continue
                # Triangles are attached below for simple AND compound paths,
                # without requiring their fill to match an already-correct shaft.
                if d.get('kind') != 'ellipse':
                    continue
                b = np.asarray(d['bbox_2d'])
                diameter = max(b[2:] - b[:2])
                center = (b[:2] + b[2:]) / 2
                if not 2 <= diameter <= max(10.0, 3 * (s.get('width_px') or 1)):
                    continue
                if ds['fill'] != s['stroke'] and np.linalg.norm(colour(ds['fill']) - colour(s['stroke'])) > 55:
                    continue
                if np.linalg.norm(center - endpoint) > max(4.0, diameter * 0.75):
                    continue
                peers = []
                for other, op in scene['parts'].items():
                    if other == key or op.get('object_id') != p['object_id']:
                        continue
                    cs = op.get('commands', [])
                    if not cs or any(c[0] == 'Z' for c in cs):
                        continue
                    ls = strokes(cs)
                    if len(ls) == 1 and min(np.linalg.norm(center - ls[0][i]) for i in (0, -1)) <= max(
                        4.0, diameter * 0.75
                    ):
                        peers.append(other)
                if not peers:
                    dots.append(k)
            if len(dots) == 1:
                k = dots[0]
                heads[side] = 'oval'
                attachments.append(k)
                refs.append(p['object_id'] + '/' + json_part_id(k))
        rows.append(
            {
                'id': 'shape:' + key,
                'layer': 'shape',
                'owner': p['object_id'],
                'key': key,
                'keys': [key, *attachments],
                'refs': refs,
                'points': points,
                'node_endpoints': node_endpoints,
                'heads': heads,
                'style': s,
                'length': length,
            }
        )
    for r in arrows:
        if r.get('kind') == 'block_arrow' and not r.get('beziers') and not all(k in r for k in ('start', 'end')):
            continue  # Some native presets expose no comparable source contour.
        ls = arrow_strokes(r)
        if len(ls) != 1:
            continue
        if r.get('kind') == 'block_arrow' and r.get('closed') and np.linalg.norm(ls[0][0] - ls[0][-1]) > 1e-6:
            ls = [np.vstack([ls[0], ls[0][0]])]
        pts = resample(ls)
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        heads = [
            (r.get('style', {}).get(e) or {}).get('type') or (r.get('heads') or ['none', 'none'])[i]
            for i, e in enumerate(('start', 'end'))
        ]
        # Head labels differ between exporters (arrow/open/unknown/stealth).
        # Ownership compares the actual native render, not this vocabulary.
        if length < 4:
            continue
        closed = np.linalg.norm(pts[0] - pts[-1]) < 2 and len(pts) >= 4
        rows.append(
            {
                'id': 'arrow:' + r['id'],
                'layer': 'arrows',
                'key': r['id'],
                'keys': [],
                'refs': [r['id']],
                'points': pts,
                'heads': heads,
                'style': r.get('style', {}),
                'length': length,
                'closed': bool(closed),
            }
        )
    rows = attach_heads(rows, scene, styles)
    filled = filled_routes(
        scene, styles, [r for r in rows if r['layer'] == 'arrows'], {k for r in rows for k in r['keys']}
    )
    # A filled route participates as one native object. Asking separately
    # about its border segments would produce incompatible ownership edits.
    filled_keys = {r['key'] for r in filled}
    rows = [r for r in rows if r.get('parent_key') not in filled_keys]
    rows.extend(filled)
    from shape_integration.fitting.connectivity import endpoint_node, node_pair, node_catalog

    nodes, boxes = node_catalog(scene['parts'])
    # A terminal mark bound to a shaft is part of that implementation, not
    # an independent endpoint node. Otherwise a short arrow names the dot
    # while the complete shape shaft names the actual soma, escaping review.
    terminals = {
        k for row in rows for k in row.get('keys', [])[1:] if scene['parts'].get(k, {}).get('kind') == 'ellipse'
    }
    nodes = [row for row in nodes if row[0] not in terminals]
    boxes = [row for row in boxes if row[0] not in terminals]
    radii = {key: float(max(radius)) for key, _, radius in nodes}
    radii.update({key: float(min(radius)) for key, _, radius in boxes})
    node_bounds = {key: scene['parts'][key]['bbox_2d'] for key in radii}
    for row in rows:
        if row.get('closed'):
            continue
        points = row['points']
        # One reliable endpoint is enough to include a route in its network.
        # Pair identity is stricter and remains a separate nomination hint.
        # Face border segments are not node-link routes.
        if 'segment' not in row:
            row['network_nodes'] = sorted(
                {
                    n
                    for p in row.get('node_endpoints', points[[0, -1]])
                    if (n := endpoint_node(p, nodes, boxes)) is not None
                }
            )
            # A native shaft may span several nodes while the other branch
            # stores only the visible gaps. Include that whole native object
            # in the same comparison; never let its hidden span leak back in.
            crossed = [
                key
                for key, center, radius in nodes + boxes
                if distances(center[None], [points])[0] <= 0.7 * min(radius)
            ]
            if len(crossed) >= 2:
                row['network_nodes'] = sorted(set(row['network_nodes']) | set(crossed))
            if row['network_nodes']:
                row['node_radius_px'] = max(radii[n] for n in row['network_nodes'])
        # Resolve each end independently, including mixed box/circle routes.
        # Prefer specific circular nodes over their enclosing group frames.
        pair = node_pair(row.get('node_endpoints', points[[0, -1]]), nodes, boxes)
        if not pair and 'segment' not in row:
            ends = row.get('node_endpoints', points[[0, -1]])
            uncertainty = max(2.0, (row.get('style', {}).get('width_px') or 1) / 2)
            ports = [
                port_node(ends[0], points[0] - points[1], nodes, boxes, uncertainty),
                port_node(ends[1], points[-1] - points[-2], nodes, boxes, uncertainty),
            ]
            if all(ports) and ports[0] != ports[1]:
                pair = tuple(sorted(ports))
        if pair:
            row.update(
                endpoint_nodes=pair,
                node_radius_px=max(radii[n] for n in pair),
                endpoint_regions=[node_bounds[n] for n in pair],
            )
    return rows
