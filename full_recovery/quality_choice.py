"""Bounded source/native comparison inside composition ownership reconciliation.

Geometry only nominates candidates. Source evidence decides complete identity
and which existing native object survives. No geometry or head edits occur.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageChops
from shapely.geometry import Polygon, LineString

from .compose import selection_subset, subset, merge
from .handoff import strokes, resample, distances, arrow_strokes, json_part_id
from .choice_parts import attach_heads, colour, filled_routes, filled_terminals, port_node, shared_native_span  # noqa: F401  older modules import them from here
from .choice_candidates import candidates  # noqa: F401  older modules import them from here
from .choice_nomination import nominate  # noqa: F401  older modules import them from here
from .choice_groups import (
    allowed_branches,
    candidate_branch_labels,
    candidate_components,
    comparison_box,
    comparison_groups,
    connection_route,
    enclosing_context_keys,
    protect_parallel_pairs,
    source_span_evidence,
    validate_choice,
)  # noqa: F401  older modules import them from here
from .choice_selection import observe_source, validate_selection, validate_source_inventory, validate_source_selection  # noqa: F401  older modules import them from here
from .choice_apply import apply_choices  # noqa: F401  older modules import them from here
from .choice_legacy import review_legacy  # noqa: F401  older modules import them from here


def review(
    scene, styles, arrows, source, shape_pptx, arrow_pptx, folder, runtime, *, selected=None, assets=(), texts=()
):
    # httpcore/AnyIO can first-load the async backend from concurrent native
    # requests. Initialize it here before starting the decision thread pool.
    import importlib

    importlib.import_module('anyio._backends._asyncio')
    from shape_integration.common import save
    from shape_integration.styling.export import render_native

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        clean = im.convert('RGB')
    from .shape_duplicates import duplicates, filled_duplicates, native_paint_order

    filled, filled_audit = filled_duplicates(
        scene, styles, np.asarray(clean), paint_order=native_paint_order(shape_pptx) if shape_pptx is not None else None
    )
    filled_names = [scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in filled]
    from .handoff import surviving_scene

    scene = surviving_scene(scene, {'drop_shape_keys': filled})
    rows = candidates(scene, styles, arrows)
    if selected is not None:
        rows = [r for r in rows if r['key'] in selected]
    redundant, internal_audit = duplicates(rows, np.asarray(clean))
    internal = apply_choices(rows, [{'keep': 'arrows', 'candidate_ids': sorted(redundant)}]) if redundant else {}
    internal['drop_shape_keys'] = sorted(set(internal.get('drop_shape_keys', [])) | filled)
    internal['drop_shape_names'] = sorted(set(internal.get('drop_shape_names', [])) | set(filled_names))
    internal_audit.extend(filled_audit)
    rows = [r for r in rows if r['id'] not in redundant]
    save(folder / 'shape_duplicates.json', internal_audit)
    pairs, parallel = protect_parallel_pairs(rows, nominate(rows, np.asarray(clean)), np.asarray(clean))
    table = {r['id']: r for r in rows}
    groups = comparison_groups(pairs, rows)
    # The union is the starting product. Only directly competing routes enter
    # the removal set; context and graph connectivity never enlarge it.
    members = [sorted({p[k] for p in group for k in ('a', 'b')}) for group in groups]
    # Geometry critic owns source completeness. Composition only resolves
    # actual competitors; a second existence vote could contradict that critic
    # and delete an otherwise useful unmatched route from the union.
    unique = []
    save(folder / 'source_only_candidates.json', unique)
    allowed_by_group = {}
    for batch, nodes in zip(groups, members):
        allowed_by_group[batch[0]['id']] = {
            'allow_empty': False,
            'required': [n for n in nodes if table[n].get('immutable_border')],
        }
    involved = {n for group in members for n in group}
    # Source-protected parallel pairs are final too; legacy ownership must not
    # reinterpret them after this review.
    accounted = involved | {p[k] for p in parallel for k in ('a', 'b')}
    reviewed_arrows = sorted(table[n]['key'] for n in accounted if table[n]['layer'] == 'arrows')
    save(folder / 'pairs.json', pairs)
    save(folder / 'distinct_parallel_sources.json', parallel)
    save(folder / 'comparison_groups.json', [[p['id'] for p in batch] for batch in groups])
    save(folder / 'comparison_members.json', members)
    scope_audit = {
        'source_ridge_nomination_pairs': sum(p.get('nomination') == 'shared_original_straight_ridge' for p in pairs),
        'ownership_completeness_scope': 'nominated_competitor_groups',
        'unreviewed_route_count': len({r['id'] for r in rows} - accounted),
    }
    if not groups:
        return {
            **{
                'ordinary_line_owner': 'local_competitor_groups',
                'drop_shape_keys': [],
                'drop_shape_names': [],
                'drop_arrow_names': [],
                'reviewed_arrow_names': reviewed_arrows,
                'model_calls': 0,
                'removed': [],
            },
            **internal,
            **scope_audit,
            'internal_duplicates': internal_audit,
            'line_ownership_complete': True,
        }
    contexts = {}
    context_by_group = {}
    for batch, nodes in zip(groups, members):
        # Show the SAME native nodes above either candidate network. Otherwise
        # visible gaps between opaque nodes look like a dashed/missing shaft.
        node_ids = {
            key for n in nodes for key in (*table[n].get('network_nodes', ()), *table[n].get('endpoint_nodes', ()))
        }
        node_ids.update(enclosing_context_keys([table[n] for n in nodes], scene, styles))
        selected_keys = {key for n in nodes for key in (*table[n]['keys'], table[n].get('parent_key'))}
        context_ids = sorted(node_ids - selected_keys)
        context_by_group[batch[0]['id']] = {
            f'N{i+1}': {'bbox_2d': scene['parts'][key]['bbox_2d'], 'native_key': key}
            for i, key in enumerate(context_ids)
        }
        context = None
        back_context = None
        if context_ids:
            back = []
            for key in context_ids:
                b = scene['parts'][key]['bbox_2d']
                # Intrinsic glyphs inside a node must be visible ABOVE its
                # fill. Between-node routes still end underneath node faces.
                if any(
                    np.all(table[n]['points'] >= np.asarray(b[:2]) - 1)
                    and np.all(table[n]['points'] <= np.asarray(b[2:]) + 1)
                    for n in nodes
                ):
                    back.append(key)
            front = [k for k in context_ids if k not in back]
            context = folder / ('context_' + batch[0]['id'] + '.pptx')
            subset(shape_pptx, context, [scene['parts'][key]['object_id'] + '/' + json_part_id(key) for key in front])
            if back:
                back_context = folder / ('back_context_' + batch[0]['id'] + '.pptx')
                subset(
                    shape_pptx,
                    back_context,
                    [scene['parts'][key]['object_id'] + '/' + json_part_id(key) for key in back],
                )
        contexts[batch[0]['id']] = (context, back_context, [scene['parts'][key]['bbox_2d'] for key in sorted(node_ids)])
    from .line_group_choice import eligible, compare as compare_complete_groups

    whole_groups = [
        (batch, nodes) for batch, nodes in zip(groups, members) if eligible([table[n] for n in nodes], batch)
    ]
    whole_ids = {batch[0]['id'] for batch, nodes in whole_groups}

    def render(job):
        # Native subsets retain each candidate's transforms, heads and paint.
        batch, nodes, selection, label = job
        ident = (batch[0]['id'], label)
        branch = table[selection[0]]['layer']
        suffix = str(nodes.index(selection[0])) if len(selection) == 1 else 'complete_' + branch
        local = folder / ('candidate_render_' + ident[0] + '_' + suffix)
        local.mkdir(exist_ok=True)
        selected_rows = [table[n] for n in selection]
        source = shape_pptx if branch == 'shape' else arrow_pptx
        ppt = local / 'isolated.pptx'
        selection_subset(source, ppt, selected_rows)
        context, back_context, _ = contexts[batch[0]['id']]
        if back_context is not None:
            shown = local / 'with_back_context.pptx'
            merge(back_context, [(branch, ppt)], shown)
            ppt = shown
        if context is not None:
            shown = local / 'with_context.pptx'
            merge(ppt, [('context', context)], shown)
            ppt = shown
        preview = render_native(ppt, local / 'render', scene['source_size'], 180)
        with Image.open(preview) as im:
            return ident, im.convert('RGB')

    jobs = []
    for batch, nodes in zip(groups, members):
        if batch[0]['id'] in whole_ids:
            for layer in candidate_branch_labels([table[n] for n in nodes]):
                jobs.append((batch, nodes, [n for n in nodes if table[n]['layer'] == layer], layer))
        else:
            jobs.extend((batch, nodes, [n], n) for n in nodes)
    with ThreadPoolExecutor(max_workers=4) as pool:
        native = dict(pool.map(render, jobs))

    def evidence(batch, nodes, *, complete=False):
        # Endpoint matches only locate context. An unresolved match is not a
        # missing connection, and must not become a branch-quality assertion.
        context, back_context, regions = contexts[batch[0]['id']]
        box = comparison_box([table[n] for n in nodes], clean.size)
        panels = [('SOURCE', clean)]
        # Candidates share source coordinates and identical node context.
        labels = candidate_branch_labels([table[n] for n in nodes])
        if complete:
            for layer, label in labels.items():
                aliases = [f'C{i+1}' for i, n in enumerate(nodes) if table[n]['layer'] == layer]
                panels.append(
                    (
                        label + ' complete native ' + ','.join(aliases) + ' + same context',
                        native[(batch[0]['id'], layer)],
                    )
                )
        else:
            for i, n in enumerate(nodes):
                label = f'C{i+1} ' + labels[table[n]['layer']] + ' native candidate + same context'
                panels.append((label, native[(batch[0]['id'], n)]))
        # Endpoint details share the SAME render/crop/scale for both branches.
        # They are evidence in this call, not another selection or critic.
        boxes = [box]
        if max(box[2] - box[0], box[3] - box[1]) > 240:
            route = max((table[n] for n in nodes), key=lambda r: r['length'])
            for point in route['points'][[0, -1]]:
                b = tuple(
                    np.rint(
                        [
                            max(0, point[0] - 64),
                            max(0, point[1] - 64),
                            min(clean.width, point[0] + 65),
                            min(clean.height, point[1] + 65),
                        ]
                    ).astype(int)
                )
                if b not in boxes:
                    boxes.append(b)
        images = []
        # Bound panel width so a group with several overlapping candidates
        # does not shrink every thin route into an unreadable wide thumbnail.
        # The same request sees all pages with stable C IDs and source crops.
        for start in range(1, len(panels), 2):
            page = [panels[0], *panels[start : start + 2]]
            tiles = [
                [ImageOps.contain(im.crop(region), (704, 676), Image.Resampling.LANCZOS) for label, im in page]
                for region in boxes
            ]
            heights = [max(tile.height for tile in row) + 40 for row in tiles]
            sheet = Image.new('RGB', (720 * len(page), sum(heights)), '#edf0f3')
            draw = ImageDraw.Draw(sheet)
            y = 0
            for j, (region, row_tiles, height) in enumerate(zip(boxes, tiles, heights)):
                for i, (label, im) in enumerate(page):
                    x = i * 720
                    draw.text((x + 8, y + 8), label + (' endpoint detail' if j else ''), fill='black')
                    tile = row_tiles[i]
                    sheet.paste(tile, (x + (720 - tile.width) // 2, y + 32 + (height - 40 - tile.height) // 2))
                y += height
            path = folder / ('group_' + batch[0]['id'] + f'_{start//2:02d}.png')
            sheet.save(path)
            images.append(('SOURCE and native candidates ' + ', '.join(n.split()[0] for n, _ in page[1:]), path))
        return images, boxes

    whole_choices, whole_calls = (
        compare_complete_groups(
            whole_groups,
            table,
            clean,
            native,
            lambda batch, nodes: evidence(batch, nodes, complete=True),
            context_by_group,
            folder / 'complete_groups',
            runtime,
        )
        if whole_groups
        else ({}, 0)
    )

    # Groups with independently editable alternatives use one SOURCE/native
    # subset comparison, including mixed branches and same-branch duplicates.
    def check(group):
        batch, nodes = group
        if batch[0]['id'] in whole_choices:
            return whole_choices[batch[0]['id']], None
        aliases = {f'C{i+1}': n for i, n in enumerate(nodes)}
        required = [a for a, n in aliases.items() if n in allowed_by_group[batch[0]['id']]['required']]
        images, regions = evidence(batch, nodes)
        components = candidate_components([table[n] for n in nodes])
        reverse = {n: a for a, n in aliases.items()}
        context_ids = {v['native_key']: k for k, v in context_by_group[batch[0]['id']].items()}
        dependencies = {frozenset(reverse[n] for n in component if n in reverse) for component in components.values()}
        request = {
            'task': '对当前原生候选做一次局部去重，保留每条实际源路径的完整实现。',
            'rules': [
                '在SOURCE沿端点和转折追踪每个C对应的源路径。endpoint_context_ids是接入节点提示；同一对节点间只有一条源路径时，有定位偏差的多个C仍是重复，邻近的其他节点连线不算第二条。真实平行路径按SOURCE分别保留。',
                '同源重复选择完整性、端点、线型最贴近SOURCE的实现；不同轮廓、叠层和互补区段保留。每个删除项必须由直接竞争的幸存C完整替代，不沿相交或共享节点的传递关系删除。',
                'context只读；required保留；coupled_candidate_ids每组整体取舍。分支来源和候选数量不决定源路径身份。',
                '只返回保留的C，几何、头部和绘制次序保持原样。证据不足以确认重复时保留对应候选。',
            ],
            'candidates': list(aliases),
            'required': required,
            'direct_competitors': [[reverse[p['a']], reverse[p['b']]] for p in batch],
            'coupled_candidate_ids': [sorted(d) for d in dependencies if len(d) > 1],
            'source_crop_box_px': [int(v) for v in regions[0]],
            'context_objects': {n: {'bbox_2d': v['bbox_2d']} for n, v in context_by_group[batch[0]['id']].items()},
            'candidate_geometry': {
                a: {
                    'source_points': table[n]['points'][np.linspace(0, len(table[n]['points']) - 1, 5).astype(int)]
                    .round(2)
                    .tolist(),
                    'endpoint_context_ids': [
                        context_ids[k] for k in table[n].get('endpoint_nodes', ()) if k in context_ids
                    ],
                }
                for a, n in aliases.items()
            },
            'output': {'keep_ids': ['C1'], 'reason': '逐项说明同源重复或独立原图内容。'},
        }

        def validate_subset(raw):
            if isinstance(raw, dict) and 'keep_ids' not in raw and isinstance(raw.get('output'), dict):
                raw = raw['output']
            result = validate_selection(raw, aliases, required=required)
            kept = set(result['keep_ids'])
            if any(kept & d and not d <= kept for d in dependencies):
                raise ValueError('Keep or remove each complete native dependency together')
            for alias in set(aliases) - kept:
                ident = aliases[alias]
                neighbors = {reverse[p['b'] if p['a'] == ident else p['a']] for p in batch if ident in (p['a'], p['b'])}
                if not neighbors & kept:
                    raise ValueError('A removed candidate requires a directly competing survivor')
            return result

        try:
            choice = runtime.for_stage(
                request_timeout_seconds=600, reasoning_effort='low', shape_schema_retries=0
            ).call(
                folder / ('branch_' + batch[0]['id']),
                'review',
                '按SOURCE保留实际原生候选；独立内容不能互删，只返回JSON。',
                request,
                images,
                validate_subset,
                8192,
            )
            return {
                **choice,
                'keep_ids': [aliases[a] for a in choice['keep_ids']],
                'candidate_ids': nodes,
                'pairs': [p['id'] for p in batch],
                'selection_unit': 'source_native_subset',
            }, None
        except (ValueError, RuntimeError) as exc:
            return {
                'candidate_ids': nodes,
                'keep_ids': nodes,
                'pairs': [p['id'] for p in batch],
                'selection_unit': 'unresolved_competitor_group',
                'source_relation': 'unresolved',
                'whole_group_branch': None,
                'reason': 'Comparison did not complete; retain every native candidate.',
            }, {'pairs': [p['id'] for p in batch], 'error_type': type(exc).__name__, 'error': str(exc)}

    workers = max(1, min(32, int(getattr(runtime, 'config', {}).get('api_concurrency', 8))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(check, zip(groups, members)))
    choices = [choice for choice, error in answers if choice is not None]
    failures = [error for choice, error in answers if error]
    # Unfinished comparison never removes content or restarts the full case.
    # Its union survives with explicit unresolved ownership in the audit.
    result = apply_choices(rows, choices)
    for name in ('drop_shape_keys', 'drop_shape_names'):
        result[name] = sorted(set(result[name]) | set(internal.get(name, [])))
    for name in ('shape_segment_suppression', 'shape_subpath_suppression'):
        for key, indices in internal.get(name, {}).items():
            result.setdefault(name, {})[key] = sorted(set(result.get(name, {}).get(key, [])) | set(indices))
    result['internal_duplicates'] = internal_audit
    inventories = 0  # No separate SOURCE-ID enumeration in the active ownership path.
    result.update(
        **scope_audit,
        ordinary_line_owner='local_competitor_groups',
        branch_choices=choices,
        model_calls=len(groups) - len(whole_choices) + inventories + whole_calls,
        complete_group_calls=whole_calls,
        complete_group_decisions=len(whole_choices),
        source_only_observation_calls=inventories,
        reviewed_pairs=sum(len(b) for b in groups if b[0]['nomination'] != 'unmatched_source_check'),
        comparison_scope='connected_native_candidates',
        selection_scope='complete_competitors_with_explicit_unresolved',
        source_only_candidates=unique,
        line_ownership_complete=not result['native_frame_guards']
        and not any(c.get('source_relation') == 'unresolved' for c in choices),
        unresolved_competitor_groups=[c for c in choices if c.get('source_relation') == 'unresolved'],
        failed_components=[error for choice, error in answers if error],
    )
    result['reviewed_arrow_names'] = reviewed_arrows
    save(folder / 'audit.json', result)
    return result
