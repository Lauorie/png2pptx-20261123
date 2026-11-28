"""Write the records, summary and report of one styled figure."""

from typing import Any, Dict, List, Set
from pathlib import Path

import copy
from ..common import save, sha, digest, now


SCHEDULING_PROTOCOL = 'semantic_then_native_fit_reviewed_commit.21'


def write_case_report(
    *,
    calls: Dict[str, Any],
    checks: Dict[str, Any],
    evidence: Dict[str, Any],
    folder: Path,
    group_audit: Dict[str, Any],
    grouped: Set[Any],
    identity: Dict[str, Any],
    latest: Dict[str, Any],
    model_enabled: bool,
    options: Dict[str, Any],
    records: Dict[str, Any],
    relations: Dict[str, Any],
    scene: Dict[str, Any],
    selected: Set[Any],
    snapshots: List[Any],
    styles: Dict[str, Any],
    supports: Dict[str, Any],
    table: Dict[str, Any],
    work_units: List[Any],
) -> Dict[str, Any]:
    """Write the per-part records, the summary and the report of one styled figure; return the summary."""
    for key, record in records.items():
        value = checks.get(key, {}).get('value')
        state = (
            'context_only'
            if key not in selected
            else 'rules_only'
            if not model_enabled
            else 'styled_unreviewed'
            if not options.get('critic_enabled', True)
            else 'critic_' + value['verdict']
            if value
            else 'unresolved'
        )
        if (
            state == 'critic_accept'
            and not evidence[key]['line'].get('dash_reliable')
            and record.get('pattern_observation', {}).get('source_pattern') == 'unknown'
        ):
            state = 'critic_uncertain'
        record.update(
            state=state,
            style=copy.deepcopy(styles[key]),
            critic=checks.get(key, {}),
            line=copy.deepcopy(evidence[key]['line']),
        )
        record.setdefault('selected_style_revision', 'revision_00')
        record['invisible_geometry'] = styles[key]['fill'] is None and styles[key]['stroke'] is None
    final = str(latest['root'].relative_to(folder))
    save(
        folder / 'styles.json',
        {
            'schema_version': 'shape_integration.styles.2',
            'input': identity,
            'length_unit': 'original_source_pixels',
            'minimum_stroke_width_px': options['minimum_stroke_width_px'],
            'state': 'finished',
            'maximum_stroke_width_pt': options.get('maximum_stroke_width_pt'),
            'selected_revision': final,
            'parts': records,
            'style_groups': [{**g, 'style': styles[g['representative']]} for g in group_audit['groups']],
            'visual_accuracy_verified': False,
        },
    )
    unresolved = [k for k in selected if records[k]['state'] != 'critic_accept']
    order_conflicts = (
        relations['order_conflicts']
        + relations.get('internal_style_conflicts', [])
        + relations.get('order_feedback_conflicts', [])
    )
    summary = {
        'state': 'rules_only'
        if not model_enabled
        else 'completed_with_unresolved'
        if unresolved or relations['pending'] or order_conflicts
        else 'completed',
        'parts': len(table),
        'targeted_parts': len(selected),
        'critic_accepted': sum(records[k]['state'] == 'critic_accept' for k in selected),
        'unresolved_parts': len(unresolved),
        'relation_unresolved': len(relations['pending']),
        'order_conflicts': len(order_conflicts),
        'gradients': sum(isinstance(styles[k]['fill'], dict) for k in selected),
        'line_measured_parts': sum(bool(evidence[k]['line'].get('present')) for k in table),
        'line_fixed_width': 0,
        'line_fixed_pattern': 0,
        'native_fitted_strokes': sum(
            bool(evidence[k]['line'].get('measured')) and styles[k]['stroke'] is not None for k in table
        ),
        'filled_compact_parts': sum(evidence[k]['line'].get('role') == 'filled_compact' for k in table),
        'internal_paint_edges': len(relations.get('internal_style_edges', [])),
        'source_colour_corrections': sum(
            any(e.get('stage') == 'source_stroke_colour_validation' and e.get('changed') for e in records[k]['history'])
            for k in table
        ),
        'sam_supported_parts': len(supports),
        'model_calls': calls,
        'renders': len(snapshots),
        'component_style_groups': len(group_audit['groups']),
        'grouped_components': len(grouped),
        'grouping_errors': len(group_audit['errors']),
        'scheduling_protocol': SCHEDULING_PROTOCOL,
        'completed_units': len(work_units),
        'selected_revision': final,
        'styles_sha256': sha(folder / 'styles.json'),
        'updated_utc': now(),
        'visual_accuracy_verified': False,
    }
    if digest(scene) != identity['scene_sha256']:
        raise AssertionError('Style recovery mutated geometry')
    save(folder / 'summary.json', summary)
    lines_md = [
        '# 样式恢复结果',
        '',
        f'状态：`{summary["state"]}`。模型接受不等于视觉准确率。',
        '',
        f'目标部件 {len(selected)}，critic 接受 {summary["critic_accepted"]}，未决 {len(unresolved)}；几何状态不变。',
        f'模型调用 {calls}；整图渲染 {len(snapshots)} 次。',
        '',
        '[样式与状态](styles.json) · [组件分组](component_groups/groups.json) · [遮挡关系](occlusion.json) · '
        '[可编辑 PPTX](styled.pptx) · [SVG](styled.svg) · [矢量 PDF](native.pdf)',
        '',
        '![原图与实际 PPT 渲染](comparison.png)',
        '',
        '| 对象/部件 | 样式状态 | 来源 |',
        '| --- | --- | --- |',
    ]
    for k in relations['flat_order']:
        if k in selected:
            lines_md.append(
                f'| {table[k]["object_id"]}/{table[k]["id"]} | {records[k]["state"]} | {records[k]["origin"]} |'
            )
    (folder / 'REPORT.zh-CN.md').write_text('\n'.join(lines_md) + '\n')
    return summary
