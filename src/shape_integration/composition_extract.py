"""Cut the picture regions a composed slide needs out of the source."""

from typing import Any, Dict, List, Sequence

import math
import re
import shutil
from pathlib import Path
from PIL import Image
from .common import read, save, sha


PROTOCOL = 'shape_integration.complete.1'


def valid_rect(box: List[Any], size: Sequence[Any], *, integer: bool = False) -> bool:
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(x) in ((int,) if integer else (int, float)) and math.isfinite(x) for x in box)
        and 0 <= box[0] < box[2] <= size[0]
        and 0 <= box[1] < box[3] <= size[1]
    )


def crop_box(asset: Dict[str, Any], inventory: Dict[str, Any], size: Sequence[Any]) -> List[Any]:
    box = asset.get('source_box_half_open')
    if box is None:
        if 'bbox_2d' in asset:
            b = asset['bbox_2d']
            # Pixel-center transport can put an edge up to half a pixel
            # outside the source. Never fall back to a differently scaled
            # detector bbox merely because of that rounding convention.
            if (
                not isinstance(b, list)
                or len(b) != 4
                or any(
                    type(v) not in (int, float) or not math.isfinite(v) or v < -0.5 or v > size[i % 2] + 0.5
                    for i, v in enumerate(b)
                )
            ):
                raise ValueError('Invalid source image bbox')
            b = [max(0, min(v, size[i % 2])) for i, v in enumerate(b)]
            if not valid_rect(b, size):
                raise ValueError('Invalid source image bbox')
            box = [
                math.floor(b[0]),
                math.floor(b[1]),
                min(size[0], math.ceil(b[2]) + 1),
                min(size[1], math.ceil(b[3]) + 1),
            ]
        else:
            from png2pptx.images.detect import source_box

            if not valid_rect(asset.get('bbox'), inventory.get('input_size', size)):
                message = 'Invalid source image bbox' if 'bbox_2d' in asset else 'Invalid image inventory bbox'
                raise ValueError(message)
            box = source_box(asset['bbox'], inventory.get('input_size', size), size)
    if not valid_rect(box, size, integer=True):
        raise ValueError('Invalid source_box_half_open for ' + asset['id'])
    return box


def extract(workspace: Path, item: Dict[str, Any], registry: Path, folder: Path) -> List[Any]:
    """Use matching exported RGBA when present, otherwise exact original pixels."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(workspace) / item['original']
    inventory = read(registry)
    if sha(source) != item['source_sha256'] or inventory.get('source_sha256') != item['source_sha256']:
        raise ValueError('Raster source hash differs from image inventory')
    if not isinstance(inventory.get('assets'), list):
        raise ValueError('Image registry needs an assets array')
    ids = [a['id'] for a in inventory['assets']]
    if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not re.fullmatch(r'I\d+', i) for i in ids):
        raise ValueError('Image IDs must be unique I-number identifiers')
    source_case = Path(registry).parent.parent
    records = []
    with Image.open(source) as opened:
        image = opened.convert('RGBA')
        if list(image.size) != item['source_size']:
            raise ValueError('Raster source size differs')
        for asset in inventory['assets']:
            ident = asset['id']
            box = crop_box(asset, inventory, image.size)
            local = folder / 'assets' / ident
            local.mkdir(parents=True, exist_ok=True)
            crop = image.crop(box)
            crop.save(local / 'source_crop.png')
            result_path = source_case / 'images/assets' / ident / 'result.json'
            previous = read(result_path) if result_path.is_file() else asset
            exported = previous.get('rgba')
            method = 'source_crop'
            placement = box
            notes = []
            rgba_source = None
            if previous.get('export_enabled'):
                # Identity includes the original crop, not merely a reused I ID.
                bound_sha = previous.get('source_sha256')
                stage_path = source_case / 'images/image_stage.json'
                if bound_sha is None and stage_path.is_file():
                    bound_sha = read(stage_path).get('image', {}).get('source_sha256')
                if bound_sha != item['source_sha256'] or previous.get('source_box_half_open') != box:
                    raise ValueError('Exported RGBA is bound to a different image crop: ' + ident)
                if not exported:
                    raise ValueError('Exported RGBA path missing: ' + ident)
                rgba_source = Path(exported)
                if not rgba_source.is_absolute():
                    rgba_source = result_path.parent / rgba_source
                if not rgba_source.is_file() or sha(rgba_source) != previous.get('rgba_sha256'):
                    raise ValueError('Exported RGBA missing or changed: ' + ident)
                placement = previous.get('placement_source_half_open')
                if not valid_rect(placement, image.size):
                    raise ValueError('Invalid exported RGBA placement: ' + ident)
                shutil.copy2(rgba_source, local / 'image.png')
                method = 'existing_rgba'
                notes.extend(previous.get('quality_flags', []))
            else:
                crop.save(local / 'image.png')
                if asset.get('background') == 'alpha':
                    notes.append('alpha_unavailable_original_rectangle_preserved')
            with Image.open(local / 'image.png') as check:
                if check.convert('RGBA').getchannel('A').getbbox() is None:
                    raise ValueError('Empty image asset: ' + ident)
                raster_size = list(check.size)
            boundary = asset.get('boundary_review', {})
            row = {
                'id': ident,
                'category': asset.get('category'),
                'target': asset.get('target'),
                'keep': asset.get('keep'),
                'remove': asset.get('remove'),
                'background': asset.get('background'),
                'path': str((local / 'image.png').resolve()),
                'sha256': sha(local / 'image.png'),
                'source_box_half_open': box,
                'placement_source_half_open': placement,
                'raster_size': raster_size,
                'extraction_method': method,
                'boundary_status': boundary.get('status', 'unknown'),
                'boundary_reason': boundary.get('reason'),
                'quality_flags': notes,
                'source_registry': str(Path(registry).resolve()),
                'source_registry_sha256': sha(registry),
                'source_sha256': item['source_sha256'],
                'rgba_source': str(rgba_source) if rgba_source else None,
                'extraction_record': str(result_path) if rgba_source else None,
                'extraction_record_sha256': sha(result_path) if rgba_source and result_path.is_file() else None,
                'visual_accuracy_verified': False,
            }
            save(local / 'record.json', row)
            records.append(row)
    save(
        folder / 'assets.json',
        {
            'protocol': PROTOCOL,
            'source_sha256': item['source_sha256'],
            'source_size': item['source_size'],
            'assets': records,
        },
    )
    return records
