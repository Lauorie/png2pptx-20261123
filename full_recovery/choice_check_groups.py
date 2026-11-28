"""Put each group of overlapping candidates to the reviewer."""

from typing import Any, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .choice_groups import (
    candidate_components,
)  # noqa: F401  older modules import them from here
from .choice_selection import observe_source, validate_selection, validate_source_inventory, validate_source_selection  # noqa: F401  older modules import them from here


def check_groups(
    *,
    allowed_by_group: Any,
    context_by_group: Any,
    evidence: Any,
    folder: Path,
    groups: Any,
    members: Any,
    runtime: Any,
    table: Dict[str, Any],
    whole_choices: Any,
) -> List[Any]:
    """Put each group of overlapping candidates to the reviewer, several at a time; return the answers in order."""

    def check(group: Tuple[Any, ...]) -> Tuple[Any, ...]:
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

        def validate_subset(raw: Dict[str, Any]) -> Dict[str, Any]:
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
    return answers
