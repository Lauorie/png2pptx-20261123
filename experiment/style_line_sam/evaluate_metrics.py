"""Pixel metrics, difference regions and cost totals used by evaluate."""

import math
import numpy as np
from PIL import Image
from scipy import ndimage
from clients import read  # noqa: E402
from shape_integration.styling import lines  # noqa: E402


def lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def stroke_metrics(src_m, out_m):
    row = {'source_present': src_m.get('present'), 'render_present': out_m.get('present')}
    if src_m.get('present') and out_m.get('present'):
        ink_s = src_m['width_px'] * src_m['contrast']
        ink_r = out_m['width_px'] * out_m['contrast']
        row['log_ink_ratio'] = abs(math.log(max(ink_r, 1e-3) / max(ink_s, 1e-3)))
        if src_m['width_px'] >= 2 and out_m['width_px'] >= 2:
            row['color_delta_e'] = float(
                np.linalg.norm(lab(lines.rgb(src_m['color'])) - lab(lines.rgb(out_m['color'])))
            )
        if src_m.get('dash_reliable'):
            row['pattern_match'] = (src_m['dash'] == 'solid') == (out_m.get('dash') == 'solid')
            row['exact_pattern_match'] = src_m['dash'] == out_m.get('dash')
            if src_m['dash'] != 'solid' and 'coverage' in out_m:
                row['dashed_coverage_error'] = abs(src_m['coverage'] - out_m['coverage'])
            if src_m['dash'] != 'solid' and out_m.get('dash_pattern_px') and src_m.get('dash_pattern_px'):
                row['log_period_ratio'] = abs(math.log(sum(out_m['dash_pattern_px']) / sum(src_m['dash_pattern_px'])))
    return row


def stat(function, values):
    values = list(values)
    return float(function(values)) if values else None


def summarize_pixels(per_case, arms):
    out = {}
    for arm in arms:
        rows = [r[arm] for case in per_case.values() for r in case.values()]
        presence = [r for r in rows if r['source_present'] is not None and r['render_present'] is not None]
        pick = lambda field: [r[field] for r in rows if field in r]
        out[arm] = {
            'parts': len(rows),
            'eligible_counts': {
                'presence': len(presence),
                **{
                    field: len(pick(field))
                    for field in (
                        'log_ink_ratio',
                        'color_delta_e',
                        'pattern_match',
                        'exact_pattern_match',
                        'dashed_coverage_error',
                        'log_period_ratio',
                        'fill_delta_e',
                    )
                },
            },
            'stroke_presence_agreement': stat(
                np.mean, [bool(r['source_present']) == bool(r['render_present']) for r in presence]
            ),
            'median_log_ink_ratio': stat(np.median, pick('log_ink_ratio')),
            'ink_within_25pct': stat(np.mean, [v <= math.log(1.25) for v in pick('log_ink_ratio')]),
            'median_stroke_delta_e': stat(np.median, pick('color_delta_e')),
            'solid_vs_dashed_agreement': stat(np.mean, pick('pattern_match')),
            'exact_line_kind_agreement': stat(np.mean, pick('exact_pattern_match')),
            'median_dashed_coverage_error': stat(np.median, pick('dashed_coverage_error')),
            'dashed_period_within_20pct': stat(np.mean, [v <= math.log(1.2) for v in pick('log_period_ratio')]),
            'median_fill_delta_e': stat(np.median, pick('fill_delta_e')),
            'fill_delta_e_over_10': stat(np.mean, [v > 10 for v in pick('fill_delta_e')]),
        }
    a, b = arms
    paired = {'ink': [0, 0, 0], 'fill': [0, 0, 0], 'dash_duty': [0, 0, 0]}
    for case in per_case.values():
        for r in case.values():
            for metric, field, tol in (
                ('ink', 'log_ink_ratio', 0.05),
                ('fill', 'fill_delta_e', 1.0),
                ('dash_duty', 'dashed_coverage_error', 0.05),
            ):
                if field in r[a] and field in r[b]:
                    d = r[a][field] - r[b][field]
                    paired[metric][0 if d < -tol else 1 if d > tol else 2] += 1
    out['paired_parts'] = {k: {f'{a}_better': v[0], f'{b}_better': v[1], 'equal': v[2]} for k, v in paired.items()}
    return out


def diff_regions(a, b, count=3, pad=24):
    diff = np.abs(np.asarray(a, float) - np.asarray(b, float)).sum(axis=-1)
    diff = ndimage.gaussian_filter(diff, 3)
    mask = diff > 30
    labels, n = ndimage.label(mask)
    if not n:
        return []
    weights = ndimage.sum(diff, labels, range(1, n + 1))
    boxes = []
    for index in np.argsort(-weights)[:count]:
        ys, xs = np.nonzero(labels == index + 1)
        x0, y0, x1, y1 = xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad
        side = max(x1 - x0, y1 - y0, 96)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        boxes.append(
            [
                int(max(0, cx - side / 2)),
                int(max(0, cy - side / 2)),
                int(min(a.width, cx + side / 2)),
                int(min(a.height, cy + side / 2)),
            ]
        )
    return boxes


def fit(image, long_edge=2048):
    scale = min(1.0, long_edge / max(image.size))
    return (
        image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        if scale < 1
        else image
    )


def costs(run, arm):
    root = run / 'arms' / arm / 'cases'
    rows = {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'service_seconds': 0.0, 'by_mode': {}}
    for timing in root.rglob('timing.json'):
        t = read(timing)
        usage = t.get('usage') or {}
        mode = next(
            (
                p.split('_')[0]
                for p in timing.parts[::-1]
                if p.split('_')[0] in ('select', 'critic', 'refine', 'relations', 'group')
            ),
            'other',
        )
        rows['calls'] += 1
        rows['prompt_tokens'] += usage.get('prompt_tokens', 0)
        rows['completion_tokens'] += usage.get('completion_tokens', 0)
        rows['service_seconds'] += t.get('service_seconds', 0)
        rows['by_mode'][mode] = rows['by_mode'].get(mode, 0) + 1
    summaries = [read(p) for p in root.glob('*/styling/summary.json')]
    rows['states'] = {}
    for s in summaries:
        rows['states'][s['state']] = rows['states'].get(s['state'], 0) + 1
    rows['critic_accepted'] = sum(s['critic_accepted'] for s in summaries)
    rows['targeted_parts'] = sum(s['targeted_parts'] for s in summaries)
    render_roots = [
        folder
        for p in root.glob('*/styling/summary.json')
        for folder in [p.parent / 'rules_baseline', *(p.parent / 'snapshots').glob('snapshot_*')]
    ]
    rows['renders'] = sum(
        1
        for folder in render_roots
        if (folder / 'export.json').exists() and read(folder / 'export.json').get('native_rendered')
    )
    walls = [read(p).get('arm_wall_seconds', 0) for p in root.glob('*/styling/arm_case.json')]
    rows['case_wall_seconds_sum'] = float(sum(walls))
    return rows
