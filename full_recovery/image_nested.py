"""Merge nested picture proposals that share a native owner into one commit."""

from typing import Any, List, Optional, Tuple

from pathlib import Path
from PIL import Image
from shapely.geometry import box


def consolidate_nested_assets(assets: List[Any], folder: Optional[Path] = None) -> Tuple[Any, ...]:
    """One raster commit for nested proposals with the same native leaves.

    A larger registered crop can overlap a separately recovered source icon.
    Preserve both pixel products in one commit, with the smaller verified
    source pixels above the larger asset. Placement containment alone cannot
    prove that an editor retained the smaller target.
    Partial intersections remain explicit conflicts, never bbox deletions.
    """
    from copy import deepcopy

    live = deepcopy(assets)
    receipts = []
    for small in list(live):
        if small not in live or not small.get('replace_names'):
            continue
        refs = set(small['replace_names'])
        if small.get('pending_edit') or small.get('realization_failure'):
            continue
        bounds = box(*small['placement_source_half_open'])
        options = [
            large
            for large in live
            if large is not small
            and not large.get('pending_edit')
            and not large.get('realization_failure')
            and refs <= set(large.get('replace_names', []))
            and set(small.get('replace_arrows', [])) <= set(large.get('replace_arrows', []))
            and box(*large['placement_source_half_open']).covers(bounds)
            and box(*large['placement_source_half_open']).area > bounds.area
        ]
        if not options:
            continue
        large = min(options, key=lambda a: box(*a['placement_source_half_open']).area)
        if folder is None or not small.get('edit', {}).get('source_pixels_preserved'):
            continue
        if not small.get('path') or not large.get('path'):
            continue
        # One shared native target is removed once. Alpha compositing keeps
        # the source-locked inner mark even if the larger crop's cleanup
        # explicitly removed it as an external overlay.
        from .json_files import sha

        with Image.open(large['path']) as opened:
            combined = opened.convert('RGBA')
        with Image.open(small['path']) as opened:
            inner = opened.convert('RGBA')
        lb = large['placement_source_half_open']
        sb = small['placement_source_half_open']
        sx = combined.width / (lb[2] - lb[0])
        sy = combined.height / (lb[3] - lb[1])
        target = (max(1, round((sb[2] - sb[0]) * sx)), max(1, round((sb[3] - sb[1]) * sy)))
        inner = inner.resize(target, Image.Resampling.LANCZOS)
        combined.alpha_composite(inner, (round((sb[0] - lb[0]) * sx), round((sb[1] - lb[1]) * sy)))
        destination = Path(folder) / 'nested_assets' / (large['id'] + '_' + small['id'] + '.png')
        destination.parent.mkdir(parents=True, exist_ok=True)
        combined.save(destination)
        large.update(path=str(destination.resolve()), sha256=sha(destination))
        large['registry_ids'] = sorted(set(large.get('registry_ids', [])) | set(small.get('registry_ids', [])))
        live.remove(small)
        receipts.append(
            {
                'retired_asset': small['id'],
                'retained_asset': large['id'],
                'reason': 'Shared native replacement committed once; source-locked inner pixels retained above larger image',
                'source_inner_pixels_preserved': True,
            }
        )
    return live, receipts
