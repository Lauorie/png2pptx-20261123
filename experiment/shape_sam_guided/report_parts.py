"""Rendering, scene lookup, scene audit and usage totals used by report."""

from collections import Counter
import io
from pathlib import Path
import zipfile
import cairosvg
from PIL import Image
from core import read, sha


def render(scene, crop=None, long_edge=2048):
    x0, y0, x1, y1 = crop or [0, 0, *scene['source_size']]
    w, h = x1 - x0, y1 - y0
    scale = long_edge / max(w, h)
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    rows = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="{x0-.5} {y0-.5} {w} {h}">',
        f'<rect x="{x0-.5}" y="{y0-.5}" width="{w}" height="{h}" fill="white"/>',
    ]
    for p in scene['parts'].values():
        if p['status'] != 'ok':
            continue
        path = ' '.join(c[0] + ' ' + ' '.join(format(v, '.12g') for v in c[1:]) for c in p['commands'])
        rows.append(f'<path d="{path}" fill="none" stroke="#006bea" stroke-width="1.2" stroke-linejoin="round"/>')
    rows.append('</svg>')
    return Image.open(
        io.BytesIO(cairosvg.svg2png(bytestring=''.join(rows).encode(), output_width=size[0], output_height=size[1]))
    ).convert('RGB')


def scene_path(root, item, config, method):
    if method == 'historical':
        return (
            Path(config['baseline_root'])
            / 'runs'
            / config['baseline_run']
            / 'cases'
            / item['id']
            / 'fitting/scene.json'
        )
    return root / method / 'cases' / item['id'] / 'fitting/scene.json'


def audit_scene(path):
    scene = read(path)
    for key, p in scene['parts'].items():
        if p['object_id'] not in scene['objects']:
            raise ValueError('Dangling object reference')
        if any(k not in scene['points'] for k in p.get('point_keys', [])):
            raise ValueError('Dangling point reference')
        if key not in scene['paths'] and p['status'] == 'ok':
            raise ValueError('Missing path')
    for obj in scene['objects'].values():
        if any(k not in scene['parts'] for k in obj['part_keys']):
            raise ValueError('Dangling part reference')
    ppt = path.with_name('geometry_final.pptx')
    with zipfile.ZipFile(ppt) as archive:
        xml = archive.read('ppt/slides/slide1.xml').decode()
        if '<p:pic>' in xml:
            raise ValueError('Unexpected bitmap in geometry PPT')
    return {
        'scene_sha256': sha(path),
        'ppt_sha256': sha(ppt),
        'objects': len(scene['objects']),
        'parts': sum(p['status'] == 'ok' for p in scene['parts'].values()),
        'picture_shapes': 0,
    }


def usage_stats(root):
    totals = Counter()
    by_stage = Counter()
    service = 0.0
    queue = 0.0
    revisions = Counter()
    for p in root.rglob('response_0.json'):
        r = read(p)
        u = r.get('usage') or {}
        totals['calls'] += 1
        for name in ['prompt_tokens', 'completion_tokens', 'total_tokens']:
            totals[name] += u.get(name, 0)
        by_stage[p.parent.name.rsplit('_', 1)[0]] += 1
        timing = p.with_name('timing.json')
        if timing.exists():
            t = read(timing)
            service += t.get('service_seconds', 0)
            queue += t.get('queue_seconds', 0)
    for p in (root / 'cases').glob('*/fitting/objects/*/record.json'):
        row = read(p)
        revisions['corrections'] += row.get('corrections', 0)
        revisions['context_rounds'] += row.get('context_rounds', 0)
        revisions['objects'] += 1
    replayed = list(root.rglob('replay.json'))
    replay_tokens = sum(read(p).get('reference_usage', {}).get('total_tokens', 0) for p in replayed)
    return {
        'totals': dict(totals),
        'calls_by_stage': dict(by_stage),
        'summed_service_seconds': service,
        'summed_queue_seconds': queue,
        **dict(revisions),
        'replayed_calls': len(replayed),
        'replayed_total_tokens': replay_tokens,
        'logical_calls': totals['calls'] + len(replayed),
        'logical_total_tokens': totals['total_tokens'] + replay_tokens,
    }
