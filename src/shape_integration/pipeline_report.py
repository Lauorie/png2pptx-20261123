"""Reports and audits of the shape pipeline, per figure and per run."""

from typing import Any, Dict, List

import os
from pathlib import Path
from PIL import Image
from .common import read, save, sha, now, usage
from .fitting.coordinates import coordinate_mode, NORM1000_CONVENTION


def case_report(folder: Path, scene: Dict[str, Any], records: Dict[str, Any], state: str) -> Dict[str, Any]:
    used = usage(folder)
    save(folder / 'usage.json', used)
    summary = {
        'id': scene['case_id'],
        'state': state,
        **scene['counts'],
        'usage': used['totals'],
        'coverage': scene['coverage'],
        'visual_accuracy_verified': False,
    }
    save(folder / 'summary.json', summary)
    lines = [
        '# 逐图拟合结果',
        '',
        f'状态：`{state}`。模型通过与数值拟合成功均不等于人工视觉验收。',
        '',
        '[Scene](scene.json) · [最终 PNG](geometry_final.png) · [最终 SVG](geometry_final.svg) · [最终 PPTX](geometry_final.pptx) · [仅模型通过 PPTX](geometry_accepted.pptx)',
        '',
        '最终结果保留控制器选定的可用几何；数值失败、重复几何或原图与 SAM 支持的轮廓明显退化时可保留较早修订。预算耗尽、未决或拒绝状态不影响收录，原状态与停止原因继续保留。',
        '',
        '![整图拟合叠加](fit_overlay.png)',
        '',
        '| 对象 | 状态 | 当前几何修订 | 查看 |',
        '| --- | --- | --- | --- |',
    ]
    for oid, obj in scene['objects'].items():
        rev = obj.get('selected_revision')
        link = f'[记录](objects/{oid}/record.json)'
        if rev:
            link += f' · [四图对照](objects/{oid}/{rev}/comparison.png)'
        lines.append(f'| {oid} | {obj["state"]} | {rev or "—"} | {link} |')
    for oid, obj in scene['objects'].items():
        rev = obj.get('selected_revision')
        if rev:
            d = f'objects/{oid}/{rev}'
            status_path = folder / d / 'status.json'
            call = read(status_path).get('observation_call') if status_path.exists() else None
            call = call or 'calls/observe_00'
            raw_link = f'{d}/{call}/content.txt'
            if (folder / d / 'reused_revision.json').exists() and read(folder / d / 'reused_revision.json')[
                'fit_reused'
            ]:
                origin = Path(read(folder / d / 'reused_revision.json')['path'])
                raw_link = os.path.relpath(origin / call / 'content.txt', folder)
            lines += [
                '',
                f'## {oid}',
                '',
                f'[Prompt]({d}/prompt.json) · [原始输出]({raw_link}) · [原图坐标拟合]({d}/fit_original.json)',
                '',
                f'![{oid} 局部拟合]({d}/comparison.png)',
            ]
    (folder / 'REPORT.zh-CN.md').write_text('\n'.join(lines) + '\n')
    return summary


def append_styling(workspace, folder, item, scene, summary, runtime, config, pool, render_slots, pixel_slots=None):
    """A style failure cannot erase completed geometry or its review states."""
    from .styling import options
    from .styling.controller import run_case as style_case

    assets_path = folder / 'dedup/image_boxes_original.json'
    assets = read(assets_path)['assets'] if assets_path.exists() else []
    try:
        result = style_case(
            scene,
            workspace / item['original'],
            folder / 'styling',
            runtime,
            options(config),
            pool,
            render_slots,
            assets=assets,
            pixel_slots=pixel_slots,
        )
    except Exception as exc:
        result = {'state': 'failed', 'error': str(exc)}
        save(folder / 'styling/runner_error.json', result)
    summary = {**summary, 'styling': result}
    save(folder / 'fitting/summary.json', summary)
    return summary


def report(root: Path, items: List[Any], summaries: Dict[str, Any], prepare_only: bool) -> Dict[str, Any]:
    rows = [summaries.get(i['id'], {'id': i['id'], 'state': 'pending'}) for i in items]
    used = usage(root / 'cases')
    save(root / 'usage.json', used)
    state = 'running' if len(summaries) < len(items) else 'prepared' if prepare_only else 'completed'
    if len(summaries) == len(items) and any(r['state'] in ('failed', 'completed_with_unresolved') for r in rows):
        state = 'completed_with_unresolved' if not prepare_only else 'preparation_with_failures'
    summary = {
        'state': state,
        'cases': rows,
        'totals': {
            k: sum(r.get(k, 0) for r in rows)
            for k in [
                'candidates',
                'terminal_objects',
                'accepted_by_model',
                'successful_parts',
                'failed_parts',
                'unresolved_objects',
            ]
        },
        'usage': used['totals'],
        'updated_utc': now(),
        'visual_accuracy_verified': False,
    }
    save(root / 'summary.json', summary)
    lines = [
        '# Shape 完整拟合 pipeline',
        '',
        f'状态：`{state}`。当前运行用量：输入 {used["totals"]["input_tokens"]:,}，输出 {used["totals"]["output_tokens"]:,}（包含 reasoning）。',
        '',
        '复用定位的来源与哈希在 manifest.json；历史定位 token 不计入本次新调用。每次观察处理一个对象的全部 parts；修改和重裁剪分别留存。',
        '',
        'geometry_final 为最终导出，包含各状态对象已有的可用几何；仅模型通过的筛选视图单独保存。模型接受数不是视觉准确率，原状态、停止原因与预算耗尽记录均保留。',
        '',
        '| 图 | 状态 | 候选 | 已结束 | 模型通过 | 有效 parts | 未解决对象 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in rows:
        lines.append(
            f'| [{r["id"]}](cases/{r["id"]}/fitting/REPORT.zh-CN.md) | {r["state"]} | '
            + ' | '.join(
                str(r.get(k, '—'))
                for k in [
                    'candidates',
                    'terminal_objects',
                    'accepted_by_model',
                    'successful_parts',
                    'unresolved_objects',
                ]
            )
            + ' |'
        )
    for r in rows:
        case = root / 'cases' / r['id']
        final = next(
            (
                case / p
                for p in (
                    'texts/combined.pptx',
                    'image_composition/combined.pptx',
                    'arrows/combined.pptx',
                    'styling/styled.pptx',
                )
                if (case / p).is_file()
            ),
            None,
        )
        if final is not None:
            lines += ['', f'[{r["id"]} 最终组合 PPT]({final.relative_to(root)})']
        p = f'cases/{r["id"]}/fitting/fit_overlay.png'
        if (root / p).exists():
            lines += ['', f'## {r["id"]}', '', f'![{r["id"]} 拟合叠图]({p})']
    (root / 'REPORT.zh-CN.md').write_text('\n'.join(lines) + '\n')
    return summary


def audit(root: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    checked = []
    for p in (root / 'cases').glob('*/fitting/objects/*/revision_*/job.json'):
        job = read(p)
        frame = job['frame']
        prompt = read(p.parent / 'prompt.json')['prompt']
        size = frame['actual_crop_input_size_px']
        for name, expected in job['input_sha256'].items():
            if sha(p.parent / name) != expected:
                raise ValueError('Prepared image/prompt/frame changed')
        if not config['fitting']['crop_min_long_edge'] <= max(size) <= config['fitting']['crop_max_long_edge']:
            raise ValueError('Fitting crop size outside configured range')
        for name in ['clean.png', 'overlay.png']:
            with Image.open(p.parent / name) as image:
                assert list(image.size) == size
        assert coordinate_mode(job) == coordinate_mode(config['fitting'])
        if coordinate_mode(job) == 'norm1000':
            assert prompt['local_coordinates'] == {'convention': NORM1000_CONVENTION}
        else:
            assert (
                prompt['local_coordinates']['width_px'] == size[0]
                and prompt['local_coordinates']['height_px'] == size[1]
            )
        assert not {'frame', 'candidate', 'bbox_2d', 'global_size', 'identity_bbox_local'} & set(prompt)
        checked.append({'job': str(p.relative_to(root)), 'size': size, 'policy': frame['sizing']['policy']})
    return {
        'passed': True,
        'fitting_inputs': checked,
        'observation_requests': len(
            list((root / 'cases').glob('*/fitting/objects/*/revision_*/calls/observe_*/request.json'))
        ),
        'no_image_editing': not list((root / 'cases').glob('*/images/calls/editor/*/request.json')),
    }
