"""What the shape pipeline takes in: the source manifest and imported localizations."""

from typing import Any, Dict, List
from pathlib import Path

import shutil
from .common import read, save, sha, valid_box
from .fitting.control import safe_id


IMPORT_FILES = [
    'geometry.json',
    'summary.json',
    'dedup/image_boxes_original.json',
    'dedup/decisions.json',
    'dedup/removed.json',
    'shapes/history.json',
    'shapes/geometry.json',
    'shapes/global_overlay.png',
    'shapes/enhanced_overlay.png',
    'shapes/summary.json',
    'images/status.json',
    'images/inventory.json',
    'final_overlay.png',
    'image_overlay.png',
    'comparison.png',
]


def source_manifest(source: Path, items: List[Any]) -> Dict[str, Any]:
    if source is None:
        return None
    m = read(source / 'manifest.json')
    old = {x['id']: x for x in m['images']}
    hashes = {'manifest.json': sha(source / 'manifest.json')}
    for item in items:
        if old.get(item['id']) != item:
            raise ValueError('Localization input provenance changed: ' + item['id'])
        case = source / 'cases' / item['id']
        for name in ['geometry.json', 'summary.json', 'dedup/image_boxes_original.json']:
            if not (case / name).is_file():
                raise ValueError('Localization missing required artifact: ' + str(case / name))
        for name in IMPORT_FILES:
            p = case / name
            if p.is_file():
                hashes[str(p.relative_to(source))] = sha(p)
    return {
        'path': str(source.resolve()),
        'sha256': hashes,
        'reused_stages': ['shape_localization', 'image_detection', 'image_iou_dedup'],
    }


def import_localization(folder: Path, source: Path, item: Dict[str, Any], provenance: Dict[str, Any]) -> Dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    prefix = 'cases/' + item['id'] + '/'
    for relative, digest in provenance['sha256'].items():
        if not relative.startswith(prefix):
            continue
        src = source / relative
        dst = folder / relative[len(prefix) :]
        if sha(src) != digest:
            raise ValueError('Localization changed during import')
        if dst.exists():
            if sha(dst) != digest:
                raise ValueError('Imported localization artifact changed')
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    save(
        folder / 'localization_source.json',
        {
            'path': str(source / 'cases' / item['id']),
            'usage_note': 'Original localization usage stays in source summary; current usage counts new calls only.',
        },
    )
    return read(folder / 'summary.json')


def validate_candidates(data: Dict[str, Any], item: Dict[str, Any]) -> None:
    if data['image_size'] != item['source_size'] or data.get('coordinate_system') != 'image_pixel_centers':
        raise ValueError('Candidate coordinate frame mismatch')
    ids = [safe_id(o['id']) for o in data['objects']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate candidate ID')
    if any(not valid_box(o['bbox_2d'], item['source_size']) for o in data['objects']):
        raise ValueError('Invalid source candidate bbox')
