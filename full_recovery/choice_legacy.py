"""The earlier pairwise review protocol, kept only so old runs can be replayed read-only."""

from typing import Any, Dict, List
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from .compose import selection_subset, subset, merge
from .handoff import json_part_id
from .choice_nomination import nominate, shared_native_span  # noqa: F401  older modules import them from here
from .choice_groups import (
    comparison_groups,
    connection_route,
    protect_parallel_pairs,
)  # noqa: F401  older modules import them from here
from .choice_selection import observe_source, validate_selection, validate_source_inventory, validate_source_selection  # noqa: F401  older modules import them from here
from .choice_apply import apply_choices  # noqa: F401  older modules import them from here


def ask_legacy_groups(
    *,
    allowed_by_group: Any,
    clean: Any,
    contexts: Any,
    folder: Path,
    groups: Any,
    members: Any,
    render: Any,
    runtime: Any,
    save: Any,
    table: Dict[str, Any],
) -> List[Any]:
    """Render the native views of each group and put the groups to the reviewer; return the answers in order."""
    jobs = [(batch, nodes, n) for batch, nodes in zip(groups, members) for n in nodes]
    with ThreadPoolExecutor(max_workers=4) as pool:
        native = dict(pool.map(render, jobs))

    def evidence(batch, nodes):
        points = np.concatenate(
            [table[n]['points'] for n in nodes]
            + [np.asarray(b) for n in nodes for b in table[n].get('attachment_bounds', [])]
        )
        bounds = np.r_[points.min(0) - 18, points.max(0) + 18]
        # Endpoint matches only locate context. An unresolved match is not a
        # missing connection, and must not become a branch-quality assertion.
        context, back_context, regions = contexts[batch[0]['id']]
        if regions:
            endpoints = np.asarray(regions)
            bounds[:2] = np.minimum(bounds[:2], endpoints[:, :2].min(0) - 8)
            bounds[2:] = np.maximum(bounds[2:], endpoints[:, 2:].max(0) + 8)
        box = tuple(
            np.rint(
                [
                    max(0, bounds[0]),
                    max(0, bounds[1]),
                    min(clean.width, bounds[2] + 1),
                    min(clean.height, bounds[3] + 1),
                ]
            ).astype(int)
        )
        panels = [('SOURCE', clean)]
        # Candidates share source coordinates and identical node context.
        for i, n in enumerate(nodes):
            label = f'C{i+1} ' + table[n]['layer'] + ' native candidate + same context'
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
            sheet = Image.new('RGB', (720 * len(page), 720 * len(boxes)), '#edf0f3')
            draw = ImageDraw.Draw(sheet)
            for j, region in enumerate(boxes):
                for i, (label, im) in enumerate(page):
                    x, y = i * 720, j * 720
                    draw.text((x + 8, y + 8), label + (' endpoint detail' if j else ''), fill='black')
                    tile = ImageOps.contain(im.crop(region), (704, 676), Image.Resampling.LANCZOS)
                    sheet.paste(tile, (x + (720 - tile.width) // 2, y + 32 + (676 - tile.height) // 2))
            path = folder / ('group_' + batch[0]['id'] + f'_{start//2:02d}.png')
            sheet.save(path)
            images.append(('SOURCE and native candidates ' + ', '.join(n.split()[0] for n, _ in page[1:]), path))
        return images

    prompt = {
        'task': '只为当前候选连接选择保留的C编号。同一条原图连接只保留一个实现，不按分支整批保留。',
        'rules': [
            '面板的坐标、裁剪和缩放相同。候选展示原生线形和头部，并叠加相同节点上下文；只比较当前连接，不评价共同节点、文字或背景。',
            '先看 SOURCE 中实际有哪些连接，再逐一对照两路。漏掉原图连接与新增、重复连接同样是错误，不偏好线多或线少。连接正确后，再比较端点、路径、箭头方向、颜色和粗细。',
            '只检查候选位置；独立的原图连接不属于本次选择。只有原图确有不同路径或互补线段时才保留多个C，不能保留同一路径的重复版本。',
            '遮挡处只认干净SOURCE中同一位置、同一走向的可见延续；旁边的竖直箭头不能证明当前对角线，单个头部不能证明未知起点。不要按全连接、对称性或无法排除来补线。',
            '多线汇聚的尖角不等于箭头头部；放大端点检查是否有独立头部。只比较当前线，不能把邻线或纹理当作它的证据。',
            '原图支持该连接时，即使候选都不完美，也保留最准确的一份。仅当allow_empty=true且所有候选均无原图依据时才返回空列表。required必须保留。',
        ],
        'output': {'keep_ids': ['C1'], 'reason': '对应的原图路径；多个保留项各自恢复什么独立或互补内容。'},
    }
    save(folder / 'comparison_groups.json', [[p['id'] for p in batch] for batch in groups])
    save(folder / 'comparison_members.json', members)

    def check(group):
        batch, nodes = group
        aliases = {f'C{i+1}': n for i, n in enumerate(nodes)}
        limits = allowed_by_group[batch[0]['id']]
        required = [a for a, n in aliases.items() if n in limits['required']]
        request = {**prompt, 'candidates': list(aliases), 'allow_empty': limits['allow_empty'], 'required': required}
        try:
            choice = runtime.call(
                folder / ('branch_' + batch[0]['id']),
                'review',
                '只判断当前候选连接。按原图可见路径择优，不按网络先验补线。只返回JSON。',
                request,
                evidence(batch, nodes),
                lambda d: validate_selection(d, aliases, allow_empty=limits['allow_empty'], required=required),
                8192,
            )
            return {
                **choice,
                'keep_ids': [aliases[a] for a in choice['keep_ids']],
                'candidate_ids': nodes,
                'pairs': [p['id'] for p in batch],
            }, None
        except (ValueError, RuntimeError) as exc:
            return None, {'pairs': [p['id'] for p in batch], 'error': str(exc)}

    workers = max(1, min(32, int(getattr(runtime, 'config', {}).get('api_concurrency', 8))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(check, zip(groups, members)))
    return answers


def review_legacy(scene, styles, rows, source, shape_pptx, arrow_pptx, folder, runtime):
    """Historical pairwise protocol retained only for read-only replays."""
    from shape_integration.common import save
    from shape_integration.styling.export import render_native

    folder = Path(folder)
    with Image.open(source) as im:
        clean = im.convert('RGB')
    internal = {}
    internal_audit = []
    pairs, parallel = protect_parallel_pairs(rows, nominate(rows), np.asarray(clean))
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
            'allow_empty': all(connection_route(table[n]) for n in nodes),
            'required': [n for n in nodes if table[n].get('immutable_border')],
        }
    involved = {n for group in members for n in group}
    # Source-protected parallel pairs are final too; legacy ownership must not
    # reinterpret them after this review.
    accounted = involved | {p[k] for p in parallel for k in ('a', 'b')}
    reviewed_arrows = sorted(table[n]['key'] for n in accounted if table[n]['layer'] == 'arrows')
    save(folder / 'pairs.json', pairs)
    save(folder / 'distinct_parallel_sources.json', parallel)
    if not groups:
        return {
            **{
                'drop_shape_keys': [],
                'drop_shape_names': [],
                'drop_arrow_names': [],
                'reviewed_arrow_names': reviewed_arrows,
                'model_calls': 0,
                'removed': [],
            },
            **internal,
            'internal_duplicates': internal_audit,
            'line_ownership_complete': True,
        }
    contexts = {}
    for batch, nodes in zip(groups, members):
        # Show the SAME native nodes above either candidate network. Otherwise
        # visible gaps between opaque nodes look like a dashed/missing shaft.
        node_ids = {
            key for n in nodes for key in (*table[n].get('network_nodes', ()), *table[n].get('endpoint_nodes', ()))
        }
        selected_keys = {key for n in nodes for key in (*table[n]['keys'], table[n].get('parent_key'))}
        context_ids = sorted(node_ids - selected_keys)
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

    def render(job):
        # Native subsets retain each candidate's transforms, heads and paint.
        batch, nodes, candidate = job
        ident = (batch[0]['id'], candidate)
        branch = table[candidate]['layer']
        local = folder / ('candidate_render_' + ident[0] + '_' + str(nodes.index(candidate)))
        local.mkdir(exist_ok=True)
        selected_rows = [table[candidate]]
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

    answers = ask_legacy_groups(
        allowed_by_group=allowed_by_group,
        clean=clean,
        contexts=contexts,
        folder=folder,
        groups=groups,
        members=members,
        render=render,
        runtime=runtime,
        save=save,
        table=table,
    )
    choices = [choice for choice, error in answers if choice is not None]
    failures = [error for choice, error in answers if error]
    if failures:
        save(folder / 'audit.json', {'state': 'failed', 'branch_choices': choices, 'failed_components': failures})
        raise RuntimeError('Branch selection incomplete; keep checkpoints and retry instead of exporting duplicates')
    result = apply_choices(rows, choices)
    for name in ('drop_shape_keys', 'drop_shape_names'):
        result[name] = sorted(set(result[name]) | set(internal.get(name, [])))
    for name in ('shape_segment_suppression', 'shape_subpath_suppression'):
        for key, indices in internal.get(name, {}).items():
            result.setdefault(name, {})[key] = sorted(set(result.get(name, {}).get(key, [])) | set(indices))
    result['internal_duplicates'] = internal_audit
    result.update(
        branch_choices=choices,
        model_calls=len(groups),
        reviewed_pairs=sum(len(b) for b in groups if b[0]['nomination'] != 'unmatched_source_check'),
        source_only_candidates=unique,
        line_ownership_complete=not result['native_frame_guards'],
        failed_components=[error for choice, error in answers if error],
    )
    result['reviewed_arrow_names'] = reviewed_arrows
    save(folder / 'audit.json', result)
    return result
