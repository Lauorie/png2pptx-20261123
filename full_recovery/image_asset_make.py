"""Make the picture for one owner: crop or edit the source, clean it, check it, record it."""

from typing import Any, Tuple
from pathlib import Path
import shutil
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import box, LineString
from .handoff import json_part_id, arrow_strokes
from .image_scope import (
    clip_asset_scope,
    clip_owned_crop,
    clip_source_edge,
    remove_frame_copies,
)  # noqa: F401  older modules import them from here


ASSET_SCOPE_PROTOCOL = 'visual_unit.19'


def icon_edit_request(
    *,
    all_keys: Any,
    arrows: Any,
    asset_box: Any,
    b: Any,
    clean: Any,
    d: Any,
    edit_context: Any,
    frames: Any,
    labels: Any,
    preserve_icon_pixels: Any,
    registered: Any,
) -> Tuple[Any, Any]:
    """For a single registered icon that is to be edited, build its edit request and source enclosure; otherwise both are None."""
    edit_request = None
    source_enclosure = None
    if registered and not all_keys and len(registered) == 1 and d['role'] == 'icon' and d['method'] == 'edit':
        from .source_enclosures import ellipse as source_ellipse

        source_enclosure = source_ellipse(clean, asset_box)
    if d['method'] == 'edit':
        local_box = lambda bounds: [bounds[i] - edit_context[i % 2] for i in range(4)]
        edit_request = {
            'target': d['edit_target'],
            'remove_overlays': d.get('remove_overlays', []),
            'native_labels': [
                {'text': t['text'], 'box': local_box(t['bbox'])}
                for t in labels
                if box(*edit_context).intersection(box(*t['bbox'])).area > 0
            ],
            'native_frames': bool(frames or source_enclosure),
            'edit_box': local_box(asset_box) if edit_context != b else None,
        }
        if source_enclosure:
            edit_request['source_enclosure'] = source_enclosure
            edit_request['target'] = '仅保留原生外框内部的复杂图形；外框只作定位参照。' + edit_request['target']
        if d['role'] == 'icon' and (preserve_icon_pixels or registered and not all_keys):
            edit_request['source_pixels_policy'] = 'explicit_cleanup_masks.1'
            edit_request['removal_paths'] = []
            for arrow in arrows:
                if arrow['id'] in d.get('replace_arrows', []):
                    continue
                paths = arrow_strokes(arrow)
                if not paths:
                    continue
                points = np.concatenate(paths)
                bb = np.r_[points.min(0), points.max(0)]
                if box(*asset_box).buffer(1).covers(box(*bb)):
                    continue  # Internal source content belongs to the image.
                if not any(LineString(p).intersects(box(*asset_box)) for p in paths if len(p) > 1):
                    continue
                edit_request['removal_paths'].extend(
                    {
                        'points': [[float(p[0] - edit_context[0]), float(p[1] - edit_context[1])] for p in path],
                        'width_px': arrow.get('style', {}).get('width_px') or 1.0,
                        'native_id': arrow['id'],
                    }
                    for path in paths
                    if len(path) > 1
                )
    return edit_request, source_enclosure


def make_image_asset(
    *,
    arrows,
    cached_assets,
    clean,
    clear_image_copies,
    d,
    defer_cleanup,
    editor,
    frames,
    ident,
    image_scope,
    keys,
    labels,
    local,
    native_ellipsis,
    oid,
    pixel_box,
    preserve_icon_pixels,
    registered,
    save,
    scene,
    sha,
    styles,
    target_box,
    transparent_exterior,
):
    """Make the picture a reviewer chose for one owner; on failure keep what was valid before and say why."""
    asset_box = image_scope(d)
    all_keys = keys
    keys = d['replace_parts']
    # Sampling bounds are integer; ownership clipping retains the exact
    # original target, including targets without a native enclosure.
    b = pixel_box(asset_box)
    edit_context = (
        pixel_box(target_box) if d['method'] == 'edit' and d.get('edit_box') and registered and not all_keys else b
    )
    edit_request, source_enclosure = icon_edit_request(
        all_keys=all_keys,
        arrows=arrows,
        asset_box=asset_box,
        b=b,
        clean=clean,
        d=d,
        edit_context=edit_context,
        frames=frames,
        labels=labels,
        preserve_icon_pixels=preserve_icon_pixels,
        registered=registered,
    )
    # An explicitly supplied successful asset is reusable only for the
    # same source, target, placement request, role and replacement set.
    previous_asset = None
    for asset in cached_assets:
        if (
            asset.get('owner') == oid
            and asset.get('source_sha256') == scene['source_sha256']
            and asset.get('scope_protocol') == ASSET_SCOPE_PROTOCOL
            and asset.get('source_box_half_open') == b
            and asset.get('role') == d['role']
            and asset.get('extraction_method') == d['method']
            and set(asset.get('registry_ids', [])) == set(d['registry_ids'])
            and set(asset.get('replace_parts', [])) == set(keys)
            and set(asset.get('replace_arrows', [])) == set(d.get('replace_arrows', []))
            and asset.get('edit', {}).get('separate_foreground_parts', []) == d.get('foreground_parts', [])
            and asset.get('edit', {}).get('preserved_native_frames', []) == frames
            and Path(asset['path']).is_file()
            and sha(asset['path']) == asset['sha256']
        ):
            if asset.get('edit_request') == edit_request:
                d.update(asset=asset, reused_validated_asset=True)
                return d
            # A rejected new edit must not erase an image-only target.
            # Only the description may differ: native text ownership,
            # crop, foreground, replacement sets and bytes stay fixed.
            old_request = asset.get('edit_request') or {}
            if (
                not all_keys
                and edit_request is not None
                and (
                    not edit_request.get('source_pixels_policy') or asset.get('edit', {}).get('source_pixels_preserved')
                )
                and all(
                    old_request.get(k) == edit_request.get(k) for k in ('native_labels', 'native_frames', 'edit_box')
                )
            ):
                previous_asset = asset
    try:
        crop = clean.crop(edit_context)
        crop.save(local / 'source.png')
        path = local / 'image.png'
        placement = b
        if defer_cleanup and d['method'] == 'edit':
            crop.convert('RGBA').save(path)
            d['asset'] = {
                'id': 'U_' + ident,
                'owner': oid,
                'role': d['role'],
                'path': str(path.resolve()),
                'sha256': sha(path),
                'scope_protocol': ASSET_SCOPE_PROTOCOL,
                'edit_request': edit_request,
                'native_enclosure': source_enclosure,
                'native_ellipsis': native_ellipsis,
                'source_size': scene['source_size'],
                'source_sha256': scene['source_sha256'],
                'source_box_half_open': b,
                'placement_source_half_open': edit_context,
                'edit_context_half_open': edit_context,
                'pending_edit': True,
                'replace_parts': keys,
                'replace_names': [scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in keys],
                'replace_arrows': d.get('replace_arrows', []),
                'extraction_method': d['method'],
                'registry_ids': d['registry_ids'],
                'edit': {
                    'pending_source_ownership': True,
                    'owned_box': asset_box,
                    'preserved_native_frames': frames,
                    'separate_foreground_parts': d.get('foreground_parts', []),
                },
            }
            return d
        if d['method'] == 'edit':
            edited = local / 'edited.png'
            try:
                receipt = editor.edit(crop, edit_request, edited, role=d['role'])
            except Exception:
                if not edit_request.get('source_pixels_policy'):
                    raise
                receipt = {'source_offset_xy': [0, 0], 'source_extent_wh': list(crop.size), 'requests': 1}
                edited = None
            if edit_request.get('source_pixels_policy'):
                from .image_edit import source_locked_icon

                opened = Image.open(edited) if edited is not None else None
                try:
                    locked, audit = source_locked_icon(
                        crop, opened, [*receipt['source_offset_xy'], *receipt['source_extent_wh']], edit_request
                    )
                finally:
                    if opened is not None:
                        opened.close()
                locked.save(local / 'source_locked.png')
                edited = local / 'source_locked.png'
                receipt.update(audit, source_offset_xy=[0, 0], source_extent_wh=list(crop.size))
            shutil.copy2(edited, path)
            x, y = [edit_context[i] + receipt['source_offset_xy'][i] for i in (0, 1)]
            w, h = receipt['source_extent_wh']
            placement = [x, y, x + w, y + h]
            clipped = clip_source_edge(path, placement, clean.size, edit_context)
            if clipped != placement:
                receipt = {
                    **receipt,
                    'slide_clip': {
                        'before': placement,
                        'after': clipped,
                        'original_editor_output': str(edited.resolve()),
                    },
                }
            placement = clipped
        else:
            existing = (
                registered[0]
                if len(registered) == 1 and registered[0].get('extraction_method') == 'existing_rgba'
                else None
            )
            if existing:
                with Image.open(existing['path']) as im:
                    result = im.convert('RGBA')
                placement = existing['placement_source_half_open']
            else:
                result = transparent_exterior(crop, tolerance=0, adaptive=False)
            boundary = None
            if not existing:
                result, boundary = clip_owned_crop(result, b, scene, styles, keys, owned_box=asset_box)
            result.save(path)
            receipt = {
                'method': 'source_crop',
                'alpha_method': 'border_connected_white',
                'native_crop_boundary': boundary,
                'requests': 0,
            }
        foreground = d.get('foreground_parts', []) if d['role'] != 'background' else []
        with Image.open(path) as im:
            scoped = clip_asset_scope(im.convert('RGBA'), placement, asset_box, scene, styles, frames, foreground, keys)
        if (
            not all_keys
            and registered
            and d['method'] == 'edit'
            and d.get('edit_box')
            and not box(*asset_box).covers(box(*target_box))
        ):
            # Editing an interior must not regenerate or discard the
            # registered outer silhouette. Retain those source pixels.
            outer = [
                int(np.floor(target_box[0])),
                int(np.floor(target_box[1])),
                int(np.ceil(target_box[2])),
                int(np.ceil(target_box[3])),
            ]
            original = transparent_exterior(clean.crop(outer), tolerance=0, adaptive=False)
            erase = ImageDraw.Draw(original)
            erase.rectangle(
                (
                    asset_box[0] - outer[0],
                    asset_box[1] - outer[1],
                    asset_box[2] - outer[0],
                    asset_box[3] - outer[1],
                ),
                fill=(0, 0, 0, 0),
            )
            size = (max(1, round(placement[2] - placement[0])), max(1, round(placement[3] - placement[1])))
            original.alpha_composite(
                scoped.resize(size, Image.Resampling.LANCZOS),
                (round(placement[0] - outer[0]), round(placement[1] - outer[1])),
            )
            scoped = clip_asset_scope(original, outer, target_box, scene, styles, foreground=foreground)
            placement = outer
            receipt['unedited_registry_pixels_preserved'] = True
        if source_enclosure:
            from .source_enclosures import clip_interior

            scoped = clip_interior(scoped, placement, source_enclosure)
            receipt['source_enclosure'] = source_enclosure
        # A registry may own only an enclosure's interior. Its source
        # crop can still copy the retained outer frame where fitted
        # and original boundaries differ. Remove that source ring,
        # rather than clipping the complete icon to the fitted frame.
        scoped, frame_copies = remove_frame_copies(scoped, placement, clean, scene, frames, keys)
        if frame_copies:
            receipt['removed_retained_frame_copies'] = frame_copies
        scoped, ellipsis_cleanup = clear_image_copies(scoped, placement, native_ellipsis)
        if ellipsis_cleanup:
            receipt['native_ellipsis_cleanup'] = ellipsis_cleanup
        scoped.save(path)
        receipt.update(owned_box=asset_box, preserved_native_frames=frames, separate_foreground_parts=foreground)
        d['asset'] = {
            'id': 'U_' + ident,
            'owner': oid,
            'role': d['role'],
            'path': str(path.resolve()),
            'sha256': sha(path),
            'scope_protocol': ASSET_SCOPE_PROTOCOL,
            'edit_request': edit_request,
            'native_enclosure': source_enclosure,
            'native_ellipsis': native_ellipsis,
            'source_size': scene['source_size'],
            'source_sha256': scene['source_sha256'],
            'source_box_half_open': b,
            'placement_source_half_open': placement,
            'replace_parts': keys,
            'replace_names': [scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in keys],
            'replace_arrows': d.get('replace_arrows', []),
            'extraction_method': d['method'],
            'registry_ids': d['registry_ids'],
            'edit': receipt,
        }
    except Exception as exc:
        d.update(action='keep_native' if keys else 'unresolved', asset_error=str(exc))
        if previous_asset is not None:
            d.update(
                action='image',
                asset=previous_asset,
                fallback_previous_asset=True,
                fallback_reason='New edit rejected; same source/scope/native ownership, previous validated pixels preserved',
            )
        save(local / 'asset_failure.json', d)
    return d
