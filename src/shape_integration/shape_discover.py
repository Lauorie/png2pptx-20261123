"""Ask for the shapes of one figure and check the plan that comes back."""

from typing import Any, Dict, List

import copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from native_qwen.element_protocol import protocol, validator as global_validator
from .reply_ids import with_distinct_ids
from .common import *
from .scope import SHAPE_SCOPE, SHAPE_SCOPE_VERSION


def validate_plan(raw: Dict[str, Any], size: List[Any]) -> Dict[str, Any]:
    if (
        not isinstance(raw, dict)
        or set(raw) != {'regions', 'uncertain'}
        or not isinstance(raw['regions'], list)
        or not raw['regions']
    ):
        raise ValueError('Return nonempty regions and uncertain')
    raw = copy.deepcopy(raw)
    seen = set()
    for r in raw['regions']:
        if (
            not isinstance(r, dict)
            or set(r) != {'id', 'bbox_2d', 'description'}
            or not isinstance(r['id'], str)
            or not r['id']
            or r['id'] in seen
        ):
            raise ValueError('Invalid region identity/fields')
        if not all(c.isalnum() or c in '_-' for c in r['id']):
            raise ValueError('Unsafe region ID')
        # Coarse regions sometimes use the half-open image boundary despite
        # the pixel-center prompt. Convert ONLY that exact outer endpoint;
        # do not clip arbitrary out-of-range boxes or alter fitted geometry.
        box = r['bbox_2d']
        if isinstance(box, list) and len(box) == 4:
            for axis in (0, 1):
                if box[axis + 2] == size[axis]:
                    box[axis + 2] = size[axis] - 1
        if not valid_box(r['bbox_2d'], size):
            raise ValueError(f'Invalid region bounds; maximum x={size[0]-1},y={size[1]-1}')
        if not isinstance(r['description'], str):
            raise ValueError('Description must be text')
        seen.add(r['id'])
    if not isinstance(raw['uncertain'], list) or any(not isinstance(s, str) for s in raw['uncertain']):
        raise ValueError('uncertain must be strings')
    return raw


def discover(source_path, input_path, root, runtime):
    """Cache first-pass discovery/layout so SAM can run before local review."""
    root.mkdir(parents=True, exist_ok=True)
    source = Image.open(source_path).convert('RGB')
    input_image = Image.open(input_path)
    gs = list(input_image.size)
    ss = list(source.size)
    config = runtime.config
    issues = []
    save(root / 'status.json', {'state': 'global_and_layout', 'updated_utc': now()})
    system, p = protocol(gs, 'shape_bbox', 'absolute')
    p.update(scope=SHAPE_SCOPE, shape_scope_version=SHAPE_SCOPE_VERSION)
    p['kind_examples'] = ['rectangle', 'rounded_rectangle', 'ellipse', 'polygon', 'compound_symbol', 'projected_3d']
    p['kind_rule'] = 'kind is a short visual type and a localization hint, not a fitted primitive.'
    p['task'] = 'Locate schematic shapes. Return one JSON object with objects, more_pending and uncertain.'

    def global_call() -> Dict[str, Any]:
        return runtime.call(
            root / 'calls',
            'global',
            system,
            p,
            [('Clean full figure', input_path)],
            with_distinct_ids(global_validator(gs, 'shape_bbox', 'absolute'), 'objects'),
            config['global_max_tokens'],
        )

    template = read(Path(__file__).with_name('layout_prompt.json'))
    plan_prompt = template['prompt']
    plan_prompt['input_size'] = gs
    plan_prompt['coordinates'] = (
        f'Only this image pixel centers. bbox_2d=[xmin,ymin,xmax,ymax], x=0..{gs[0]-1}, y=0..{gs[1]-1}. Width/height are not valid maximum endpoints.'
    )

    def plan_call() -> Dict[str, Any]:
        return runtime.call(
            root / 'calls',
            'layout',
            template['system'],
            plan_prompt,
            [('Clean full figure', input_path)],
            lambda raw: validate_plan(raw, gs),
            config['plan_max_tokens'],
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        gjob = pool.submit(global_call)
        pjob = pool.submit(plan_call)
        raw = gjob.result()
        try:
            plan = pjob.result()
        except Exception as exc:
            issues.append({'stage': 'layout', 'reason': str(exc), 'fallback': 'full_image_review'})
            plan = {
                'regions': [
                    {
                        'id': 'R1',
                        'bbox_2d': [0, 0, gs[0] - 1, gs[1] - 1],
                        'description': 'Full image fallback after failed layout',
                    }
                ],
                'uncertain': [str(exc)],
            }
    return raw, plan, issues
