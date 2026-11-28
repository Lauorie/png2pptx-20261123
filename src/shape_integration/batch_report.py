"""Audit, report and freeze a finished batch of figures."""

import shutil
from PIL import Image, ImageDraw, ImageFont
from .common import *


def audit_run(root):
    rows = []
    for f in (root / 'cases').glob('*/shapes/calls/review_*/request.json'):
        req = read(f)
        p = req['prompt']
        ims = req['images']
        assert len(ims) == 2
        assert all(set(o) == {'id', 'label', 'kind', 'role'} for o in p['candidates'])
        assert not ({'region', 'frame', 'global_size', 'source_size', 'crop_offset', 'bbox_hint'} & set(p))
        assert all(sha(x['path']) == x['sha256'] for x in ims)
        sizes = [list(Image.open(x['path']).size) for x in ims]
        assert sizes[0] == sizes[1] == p['local_image_size']
        assert max(sizes[0]) == 2048
        rows.append(
            {
                'case': f.parents[3].name,
                'call': f.parent.name,
                'two_aligned_images': True,
                'no_numeric_old_bbox_or_global_transform': True,
                'image_hashes_verified': True,
            }
        )
    edits = list((root / 'cases').glob('*/images/calls/editor/*/request.json'))
    assert not edits
    conflict_calls = list((root / 'cases').glob('*/dedup/model_review/calls/*/request.json'))
    for f in conflict_calls:
        req = read(f)
        p = req['prompt']
        assert len(req['images']) == 2
        assert all(set(c) == {'shape_id', 'image_ids'} for c in p['candidates'])
        assert not {'bbox_2d', 'iou', 'frame', 'source', 'target'} & set(p)
        assert all(sha(x['path']) == x['sha256'] for x in req['images'])
    return {
        'passed': True,
        'local_review_calls_checked': len(rows),
        'local_requests': rows,
        'image_edit_calls': 0,
        'fitting_calls': 0,
        'model_conflict_review_calls': len(conflict_calls),
    }


def report(root, items, summaries):
    ordered = [summaries[i['id']] for i in items if i['id'] in summaries]
    totals = {
        k: sum(s.get(k, 0) for s in ordered)
        for k in [
            'global_shapes',
            'enhanced_shapes',
            'image_assets',
            'rule_removed',
            'model_removed',
            'image_removed',
            'final_shapes',
            'model_conflict_review_candidates',
            'model_conflict_review_calls',
        ]
    }
    state = {
        'state': 'completed' if len(ordered) == len(items) else 'running',
        'processed': len(ordered),
        'total': len(items),
        'cases': ordered,
        'totals': totals,
        'updated_utc': now(),
    }
    if len(ordered) == len(items) and any(s['state'] == 'failed' for s in ordered):
        state['state'] = 'completed_with_failures'
    elif len(ordered) == len(items) and any(s['state'] == 'prepared' for s in ordered):
        state['state'] = 'prepared'
    elif len(ordered) == len(items) and any(s['state'] == 'completed_with_unresolved' for s in ordered):
        state['state'] = 'completed_with_unresolved'
    save(root / 'summary.json', state)
    lines = [
        '# 定位与 image 去重',
        '',
        f'已处理 {len(ordered)}/{len(items)} 张。模型审核模式下，先按严格 IoU 门槛筛选，再批量审核冲突候选；其余直接保留。存疑或审核失败也保留并记录。本轮不运行拟合。',
        '',
        '| 图 | 初检 | 增强后 | image | 去重删除 | 最终 shape | shape 问题记录 | image 覆盖 / 边界 | 查看 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for s in ordered:
        if s['state'] == 'failed':
            lines.append(f'| {s["id"]} | — | — | — | — | — | — | failed | [状态](cases/{s["id"]}/status.json) |')
            continue
        lines.append(
            f'| {s["id"]} | {s["global_shapes"]} | {s["enhanced_shapes"]} | {s["image_assets"]} | {s.get("image_removed",s["rule_removed"])} | {s["final_shapes"]} | {s["shape_issues"]} | {s["image_coverage_status"]} / {s["image_boundary_status"]} | [前后图](cases/{s["id"]}/comparison.png) · [image](cases/{s["id"]}/image_overlay.png) |'
        )
    lines += [
        '',
        '数量和模型状态不代表视觉准确率。未解决项、无效响应和局部失败均保留在逐图目录中。',
        '',
        '每张图的 `geometry.json` 是本轮去重后的原图坐标候选；`shapes/history.json` 为逐 ID 决定；`dedup/decisions.json` 与 `pairwise_iou.csv` 为去重证据。',
        '',
        '模型模式的 IoU 仅决定审核候选，不直接决定删除；原图、候选框、prompt 和原始响应保存在 `dedup/model_review/`。无图片或对象 ID 特例。',
    ]
    for s in ordered:
        if s['state'] == 'failed':
            continue
        lines += [
            '',
            f'## {s["id"]}',
            '',
            '定位对比（从左到右：全图初检、子图增强、image 冲突过滤后）：',
            '',
            f'![{s["id"]} 定位与去重对比](cases/{s["id"]}/comparison.png)',
            '',
            'image 检测框：',
            '',
            f'![{s["id"]} image 检测结果](cases/{s["id"]}/image_overlay.png)',
        ]
    (root / 'REPORT.zh-CN.md').write_text('\n'.join(lines) + '\n')
    return state


def freeze(workspace, root, config, items, localization_source=None):
    files = (
        list((workspace / 'src').rglob('*.py'))
        + list((workspace / 'src').rglob('*.json'))
        + list((workspace / 'vendor/native_qwen').glob('*.py'))
        + [workspace / 'run.py']
    )
    linked = list((workspace / 'vendor/png2pptx').rglob('*.py'))
    hashes = {str(p.relative_to(workspace)): sha(p) for p in files + linked}
    frozen = {
        'config': config,
        'images': items,
        'code_sha256': hashes,
        'image_code_symlink_target': str((workspace / 'vendor/png2pptx').resolve()),
        'predictions_reused': localization_source is not None,
    }
    if localization_source is not None:
        frozen['localization_source'] = localization_source
    if (root / 'manifest.json').exists():
        if read(root / 'manifest.json') != frozen:
            raise ValueError('Cannot resume after code/config/input changes; use a new run')
    else:
        save(root / 'manifest.json', frozen)
        for p in files + linked:
            dest = root / 'code_snapshot' / p.relative_to(workspace)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    return frozen
