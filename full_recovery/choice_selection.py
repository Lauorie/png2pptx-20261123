"""Check a reviewer selection against the candidates and the source observation."""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from pathlib import Path
import numpy as np
from PIL import Image
from .handoff import resample, distances
from .choice_candidates import candidates  # noqa: F401  older modules import them from here


def validate_selection(raw, candidates, *, allow_empty=False, required=(), branch_by_id=None):
    """Select actual native recoveries, not every member of a winning branch."""
    if not isinstance(raw, dict) or not isinstance(raw.get('keep_ids'), list):
        raise ValueError('Return keep_ids and a source-based reason')
    ids = raw['keep_ids']
    if (
        not all(isinstance(k, str) for k in ids)
        or len(set(ids)) != len(ids)
        or not set(ids) <= set(candidates)
        or not set(required) <= set(ids)
        or not ids
        and not allow_empty
        or not isinstance(raw.get('reason'), str)
        or not raw['reason'].strip()
    ):
        raise ValueError('Keep only listed candidates; preserve required native contours')
    if branch_by_id is not None and len({branch_by_id[ident] for ident in ids}) > 1:
        raise ValueError('Choose one branch for this local physical-route group; do not retain both versions')
    return {'keep_ids': ids, 'reason': raw['reason']}


def validate_source_inventory(raw: Dict[str, Any], source_box: List[Any]) -> Dict[str, Any]:
    """Validate source observations before any native candidates are shown."""
    if (
        isinstance(raw, dict)
        and 'source_objects' not in raw
        and isinstance(raw.get('output'), dict)
        and all(k in {'validation_error', 'correction'} and v in ('', None) for k, v in raw.items() if k != 'output')
    ):
        raw = raw['output']
    if not isinstance(raw, dict) or not isinstance(raw.get('source_objects'), list) or not raw['source_objects']:
        raise ValueError('Return independently observed source_objects')
    result = []
    seen = set()
    box = np.asarray(source_box, float)
    for obj in raw['source_objects']:
        if not isinstance(obj, dict):
            raise ValueError('Invalid source observation')
        ident = obj.get('id')
        try:
            path = np.asarray(obj.get('source_path', []), float)
        except (TypeError, ValueError) as exc:
            raise ValueError('Source paths require pixel coordinate pairs') from exc
        if (
            not isinstance(ident, str)
            or not ident.strip()
            or ident in seen
            or not isinstance(obj.get('description'), str)
            or not obj['description'].strip()
        ):
            raise ValueError('Give each observed source path a unique ID and visible description')
        if (
            path.ndim != 2
            or path.shape[1:] != (2,)
            or not 2 <= len(path) <= 64
            or not np.isfinite(path).all()
            or np.any(path < box[:2] - 1)
            or np.any(path > box[2:] + 1)
            or np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < 1
        ):
            raise ValueError('Source path anchors must follow visible content inside the SOURCE image')
        seen.add(ident)
        result.append({'id': ident, 'source_path': path.tolist(), 'description': obj['description']})
    return {'source_objects': result}


def observe_source(clean, box, folder, runtime):
    """A bounded source-only observation for ambiguous multi-candidate crops."""
    from shape_integration.common import save

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    crop = clean.crop(box)
    scale = min(8.0, 1024 / max(crop.size))
    view = crop.resize(
        (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS
    )
    path = folder / 'source.png'
    view.save(path)
    prompt = {
        'task': '只根据这张原图局部，枚举可见的独立线形路径。本次没有提供任何复原候选，不能按候选数量补线。',
        'image_size_px': list(view.size),
        'rules': [
            '按像素可见的走向、端点、转折和颜色逐条描述。相邻、重复排布或共享节点不等于同一对象；不可按对称性、全连接或器件先验补足数量。',
            '可见线形包括无头线、有头线、闭合回路、虚线、分隔线、叠层轮廓、线框边界和窄的填充连接带。位于形状内部或外部、连接节点或描绘边界，都不是排除依据。填充面、背景色块和文字只作上下文；其上可见的独立线形仍需按像素记录。',
            '每条独立线形路径给一个ID，source_path沿其可见中心路径取端点及必要转折，使用当前图像像素坐标。路径上的头部是这条路径的部件，写入简短description，不拆成一个需要另选候选的新对象。',
            '同一连续路径被实体面遮挡时，只有遮挡两侧同位置、同走向的可见延续才可接续。不可把相邻平行线或相邻叠层轮廓合成一个对象；独立的闭合回路也作为完整路径，不拆成几条互相竞争的边。',
            '裁剪边缘的可见线段可以记录，但不要猜测框外内容；后续匹配允许裁剪边缘的上下文片段没有复原候选。每条description只用一句话说明走向、端点和头部。',
            '只记录原图证据，不给shape/arrows分类，不作保留或删除决定。',
        ],
        'output': {
            'source_objects': [
                {'id': 'S1', 'source_path': [[0, 0], [10, 10]], 'description': '可见路径的走向、端点及颜色。'}
            ]
        },
    }
    raw = runtime.call(
        folder,
        'inventory',
        '只观察原图可见路径，不推测复原结果。只返回JSON。',
        prompt,
        [('SOURCE only; no recovered candidates are provided.', path)],
        lambda d: validate_source_inventory(d, [0, 0, view.width - 1, view.height - 1]),
        8192,
    )
    converted = []
    for obj in raw['source_objects']:
        points = np.asarray(obj['source_path'], float) * np.array(crop.size) / np.array(view.size) + np.asarray(box[:2])
        converted.append({**obj, 'source_path': points.tolist()})
    save(
        folder / 'source_objects_original.json',
        {
            'crop_box_px': [int(v) for v in box],
            'view_size_px': list(view.size),
            'source_objects': converted,
            'source_only': True,
        },
    )
    return converted


def assign_source_units(
    *,
    box: Any,
    branch_by_id: Any,
    candidates: Any,
    context_by_id: Any,
    objects: Any,
    required: Any,
    required_source_ids: Any,
    result: Any,
    seen: Any,
    source_definitions: Any,
    source_ids: Any,
) -> Tuple[Dict[str, Any], Set[Any]]:
    """Walk the selected source units, record each as a source object, and return the assignments and what is unrepresented."""
    paths = []
    assignments = {}
    seen_context = set()
    unrepresented = set()
    for index, obj in enumerate(objects):
        if not isinstance(obj, dict):
            raise ValueError('Invalid source object')
        unit_sources = obj.get('source_ids', [obj.get('id')])
        if (
            not isinstance(unit_sources, list)
            or not unit_sources
            or not all(isinstance(n, str) and n.strip() for n in unit_sources)
            or len(set(unit_sources)) != len(unit_sources)
            or source_ids & set(unit_sources)
            or obj.get('id') != unit_sources[0]
        ):
            raise ValueError('Source decision units use distinct frozen source IDs; id is the first source_id')
        if source_definitions is not None:
            definitions = {item['id']: item for item in source_definitions}
            if not set(unit_sources) <= set(definitions):
                raise ValueError('Match only the independently frozen source IDs; never invent another source object')
            frozen = definitions[obj['id']]['source_path']
            if 'source_path' in obj and obj['source_path'] != frozen:
                raise ValueError('The independently observed source path is locked')
            obj = {**obj, 'source_path': frozen}
        ident = obj.get('id')
        members = obj.get('candidate_ids')
        try:
            path = np.asarray(obj.get('source_path', []), float)
        except (TypeError, ValueError) as exc:
            raise ValueError('source_path must contain original-pixel coordinate pairs') from exc
        if not isinstance(ident, str) or not ident.strip() or ident in source_ids:
            raise ValueError('Every physical source path needs a unique source ID')
        if (
            path.ndim != 2
            or path.shape[1:] != (2,)
            or not 2 <= len(path) <= 64
            or not np.isfinite(path).all()
            or np.any(path < box[:2] - 1)
            or np.any(path > box[2:] + 1)
            or np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < 1
        ):
            raise ValueError('source_path must trace a visible SOURCE route in the given original-pixel crop')
        # Context aliases only account for SOURCE units without a C.
        # Represented units already have explicit native ownership.
        context_ids = obj.get('context_ids', []) if not members else []
        context_only = members == [] and obj.get('keep_ids') == [] and bool(context_ids)
        # Unrepresented SOURCE context has no authority over any native C.
        # Two-candidate calls observe SOURCE in this same request; their
        # passive context follows the same rule as an independent inventory.
        cropped_context = (
            members == []
            and obj.get('keep_ids') == []
            and not context_ids
            and not set(unit_sources) & set(required_source_ids)
        )
        if (
            not isinstance(context_ids, list)
            or not all(isinstance(n, str) for n in context_ids)
            or len(set(context_ids)) != len(context_ids)
            or not set(context_ids) <= set(context_by_id or {})
            or context_only
            and seen_context & set(context_ids)
        ):
            raise ValueError(
                'Only listed read-only native context may account for a source object without competing candidates'
            )
        if (
            not isinstance(members, list)
            or not members
            and not (context_only or cropped_context)
            or not all(isinstance(n, str) for n in members)
            or len(set(members)) != len(members)
            or not set(members) <= set(candidates)
            or seen & set(members)
        ):
            assigned = [
                n
                for item in objects
                if isinstance(item, dict) and isinstance(item.get('candidate_ids'), list)
                for n in item['candidate_ids']
                if isinstance(n, str)
            ]
            repeated = sorted(n for n in set(assigned) if assigned.count(n) > 1)
            unknown = sorted(set(assigned) - set(candidates))
            missing = sorted(set(candidates) - set(assigned))
            raise ValueError(
                'Assign every native candidate exactly once. '
                f'Repeated candidate_ids={repeated}; unknown={unknown}; omitted={missing}. '
                'List each C in only one SOURCE unit, including rejected recoveries. '
                'Correct the allocation using the same locked SOURCE paths and native evidence; '
                'candidate_ids includes competitors, while keep_ids lists survivors only.'
            )
        selected = validate_selection(
            obj,
            members,
            allow_empty=context_only or cropped_context,
            required=set(required) & set(members),
            branch_by_id=branch_by_id,
        )
        # Relabelling the same traced SOURCE route cannot evade binary choice.
        sampled = resample([path])
        for other in paths:
            if max(float(distances(sampled, [other]).max()), float(distances(other, [sampled]).max())) <= 1:
                raise ValueError('Repeated source_path: put all recoveries of that physical route in one source object')
        paths.append(sampled)
        source_ids.update(unit_sources)
        seen.update(members)
        if context_only:
            seen_context.update(context_ids)
        if cropped_context:
            unrepresented.update(unit_sources)
        assignments.update({n: index for n in members})
        obj = {
            **selected,
            'id': ident,
            'source_ids': unit_sources,
            'source_path': path.tolist(),
            'candidate_ids': members,
            'context_ids': context_ids,
        }
        if source_definitions is not None:
            obj['source_definitions'] = [definitions[n] for n in unit_sources]
        result.setdefault('source_objects', []).append(obj)
    return assignments, unrepresented


def validate_source_selection(
    raw: Dict[str, Any],
    candidates: Dict[str, Any],
    *,
    branch_by_id: Dict[str, Any],
    source_box: List[Any],
    required: Sequence[Any] = (),
    dependencies: Sequence[Any] = (),
    source_definitions: Optional[List[Any]] = None,
    required_source_ids: Sequence[Any] = (),
    context_by_id: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The comparison window may contain several independent source routes.

    Keep binary ownership per observed source path, not per transitive proximity
    component. Anchors describe SOURCE pixels and never alter native geometry.
    """
    # Some clients echo the input envelope and put their actual response in
    # its explicit output field. Unwrap only when no top-level decision is
    # present, then apply exactly the same conservation/source checks below.
    wrapped = (
        isinstance(raw, dict)
        and 'keep_ids' not in raw
        and isinstance(raw.get('output'), dict)
        and 'keep_ids' in raw['output']
    )
    if wrapped:
        raw = raw['output']
    result = validate_selection(raw, candidates, required=required)
    if wrapped:
        result['response_envelope'] = 'output'
    objects = raw.get('source_objects')
    if not isinstance(objects, list) or not objects:
        raise ValueError('Enumerate physical source_objects before matching native candidates')
    box = np.asarray(source_box, float)
    seen = set()
    source_ids = set()
    assignments, unrepresented = assign_source_units(
        box=box,
        branch_by_id=branch_by_id,
        candidates=candidates,
        context_by_id=context_by_id,
        objects=objects,
        required=required,
        required_source_ids=required_source_ids,
        result=result,
        seen=seen,
        source_definitions=source_definitions,
        source_ids=source_ids,
    )
    # The top-level keep_ids already decides every C in this comparison.
    # A globally rejected recovery owns no surviving SOURCE geometry. Do not
    # invent an owner just to complete its metadata; every survivor is still
    # required in exactly one observed SOURCE unit.
    unassigned = set(candidates) - seen
    if (
        unassigned
        and source_definitions is not None
        and {item['id'] for item in source_definitions} - (source_ids - unrepresented)
    ):
        raise ValueError(
            'An unassigned rejected recovery requires complete independent SOURCE accounting; '
            'retain a survivor or listed native context for every observed SOURCE object, '
            'or assign the rejected C to its observed SOURCE unit.'
        )
    if unassigned and source_definitions is None:
        raise ValueError(
            'Unassigned rejected candidate IDs '
            + ','.join(sorted(unassigned))
            + ' require an independent SOURCE inventory'
        )
    result['unassigned_rejected_candidate_ids'] = sorted(unassigned - set(result['keep_ids']))
    if unassigned & set(result['keep_ids']):
        raise ValueError(
            'Assign omitted native candidate IDs '
            + ','.join(sorted(set(candidates) - seen))
            + ' to their SOURCE decision units, including rejected recoveries. Every listed C must occur exactly once in candidate_ids; keep_ids lists only survivors.'
        )
    if not set(required_source_ids) <= source_ids:
        raise ValueError(
            'Account for every fully observed source object with a survivor or listed read-only context; missing: '
            + ','.join(sorted(set(required_source_ids) - source_ids))
        )
    kept = {n for obj in result['source_objects'] for n in obj['keep_ids']}
    if kept != set(result['keep_ids']):
        raise ValueError('keep_ids must equal the per-source survivor union')
    for component in dependencies:
        if len({assignments[n] for n in set(component) & seen}) > 1:
            raise ValueError(
                'A native contour, its segment edits and directly shared native spans cannot belong to different source objects; combine their SOURCE IDs in one decision unit and choose one branch covering the complete unit'
            )
    if source_definitions is not None:
        result['unassigned_source_ids'] = sorted(
            ({item['id'] for item in source_definitions} - source_ids) | unrepresented
        )
    return result
