"""Check the choice a reviewer made for one owner, and the pixel scope that choice implies."""

from typing import Any, Dict, List, Sequence, Tuple
from PIL import Image

import re
import numpy as np
from shapely.geometry import box, LineString
from .handoff import json_part_id, strokes
from .texture_patterns import PATTERNS, polygon
from .part_extent import part_extent


def resolve_edit_box(
    *,
    b: Any,
    d: Any,
    image_scope: Any,
    keys: Any,
    labels: Any,
    registered: Any,
    replace: Any,
    scene: Dict[str, Any],
    target_box: Any,
) -> Tuple[Any, Any]:
    """Validate the edit box a reviewer asked for and return the existing asset and the labels it keeps."""
    requested = d.get('edit_box')
    if requested == '' or requested == []:
        d.pop('edit_box', None)
        requested = None
    # The full observation crop is context, not a requested local
    # repair. Accept that exact full-crop spelling as whole-target
    # editing; the committed pixels still use target_box.
    if d.get('method') == 'edit' and requested == b:
        d.pop('edit_box', None)
        requested = None
    if requested is not None:
        if (
            not isinstance(requested, list)
            or len(requested) != 4
            or not all(isinstance(x, (int, float)) and np.isfinite(x) for x in requested)
        ):
            raise ValueError('edit_box must be four finite source coordinates')
        if (
            requested[2] <= requested[0]
            or requested[3] <= requested[1]
            or not box(*target_box).buffer(1).covers(box(*requested))
        ):
            raise ValueError(
                'edit_box leaves target_box. For whole-target editing omit edit_box; source_box is observation context only.'
            )
    replacement_scope = box(*image_scope(d)).buffer(1)
    if any(not replacement_scope.covers(part_extent(scene['parts'][k]['bbox_2d'])) for k in replace):
        raise ValueError(
            'Image scope does not cover complete replace_parts. Expand edit_box to cover those parts, or retain the parts outside the edit region.'
        )
    if requested and not keys and registered and d['method'] == 'edit':
        # Retained source pixels must not reintroduce native labels.
        # Their underlying pigment belongs to the editor, not a
        # later transparent rectangle cut from the restored icon.
        if any(
            not replacement_scope.covers(box(*t['bbox']).intersection(box(*target_box)))
            for t in labels
            if box(*t['bbox']).intersection(box(*target_box)).area > 0
        ):
            raise ValueError(
                'Local edit must include native labels inside the retained target. Expand edit_box to remove those labels and restore their underlying background; do not erase label rectangles.'
            )
    existing = len(registered) == 1 and registered[0].get('extraction_method') == 'existing_rgba'
    # Observation padding is not retained image ownership. Labels
    # outside the final clip cannot require generative removal.
    retained_labels = [label for label in labels if box(*image_scope(d)).intersection(box(*label['bbox'])).area > 0]
    return existing, retained_labels


def validate_owner_choice(
    d,
    *,
    aliases,
    allowed,
    b,
    clean,
    contained,
    editor,
    foreign,
    foreign_aliases,
    frames,
    image_scope,
    keys,
    labels,
    network,
    oid,
    owner_frames,
    ownership,
    pixel_box,
    protected_keys,
    registered,
    scene,
    surfaces,
    target_box,
    transparent_exterior,
):
    """Check one reviewer reply against the owner's parts, frames and scope; raise ValueError with the correction to ask for."""
    if (
        not isinstance(d, dict)
        or d.get('action') not in ('keep_native', 'native_pattern', 'image')
        or not d.get('reason')
    ):
        raise ValueError('Choose one action and visible reason')
    if not keys and d['action'] == 'native_pattern':
        raise ValueError('Native pattern requires an existing surface')
    if isinstance(d.get('replace_parts'), list):
        if not all(isinstance(k, str) for k in d['replace_parts']):
            raise ValueError('replace_parts must contain part IDs')
        d['replace_parts'] = [aliases.get(k, k) for k in d['replace_parts']]
    if isinstance(d.get('surface_part'), str):
        d['surface_part'] = aliases.get(d['surface_part'], d['surface_part'])
    if d['action'] == 'image':
        if not allowed:
            raise ValueError('This owner must stay native')
        if d.get('role') not in ('background', 'texture', 'icon') or d.get('method') not in ('crop', 'edit'):
            raise ValueError('Choose image role and method')
        if d['method'] == 'edit' and editor is None:
            raise ValueError('Editor unavailable')
        if d['method'] == 'edit':
            if not isinstance(d.get('edit_target'), str) or not d['edit_target'].strip():
                raise ValueError('Describe the non-text edit_target')
            if not isinstance(d.get('remove_overlays', []), list) or not all(
                isinstance(v, str) for v in d.get('remove_overlays', [])
            ):
                raise ValueError('remove_overlays must list external overlays')
        owned = d.get('replace_arrows', [] if not contained else None)
        if (
            not isinstance(owned, list)
            or any(not isinstance(v, str) for v in owned)
            or not set(owned) <= {a['id'] for a in contained}
        ):
            raise ValueError('image requires replace_arrows from contained candidates (or explicit [])')
        if d['role'] == 'background' and owned:
            raise ValueError('Background cannot own foreground arrows')
        if owned and any(p.get('owner') == 'arrow' for p in ownership.get('delegated_parts', [])):
            raise ValueError('Source-delegated arrows retain native ownership; image cannot reclaim them')
        d['replace_arrows'] = list(dict.fromkeys(owned))
        replace = d.get('replace_parts', [] if not keys else None)
        if not isinstance(replace, list) or not set(replace) <= set(keys) - set(frames) - set(protected_keys):
            raise ValueError('Image replace_parts must name only failed, unprotected parts')
        d['replace_parts'] = replace
        if network:
            if d.get('role') == 'icon' or d['replace_arrows']:
                raise ValueError(
                    'Connected units keep editable nodes and native connections; only local background or texture can be imaged'
                )
            if (
                not replace
                or set(replace) == set(keys)
                or any(
                    scene['parts'][k].get('kind') in ('ellipse', 'rectangle', 'rounded_rectangle')
                    and k not in owner_frames
                    for k in replace
                )
            ):
                raise ValueError(
                    'Local image must replace only the background/texture part, retaining node bodies and connections'
                )
        foreground = d.get('foreground_parts', [])
        if not isinstance(foreground, list) or not all(isinstance(k, str) for k in foreground):
            raise ValueError('foreground_parts must be a list of overlapping part IDs')
        foreground = [foreign_aliases.get(k, k) for k in foreground]
        if not set(foreground) <= {p['key'] for p in foreign}:
            raise ValueError('Unknown foreground part')
        d['foreground_parts'] = foreground
        existing, retained_labels = resolve_edit_box(
            b=b,
            d=d,
            image_scope=image_scope,
            keys=keys,
            labels=labels,
            registered=registered,
            replace=replace,
            scene=scene,
            target_box=target_box,
        )
        if d['method'] == 'crop' and retained_labels and not existing:
            # Check feasibility in the existing decision validator so
            # its normal correction can select edit. Do not accept an
            # impossible removal request and discard the asset later.
            bounds = pixel_box(image_scope(d))
            alpha = np.asarray(transparent_exterior(clean.crop(bounds), tolerance=0, adaptive=False).getchannel('A'))
            for text in labels:
                g = box(*text['bbox']).intersection(box(*bounds))
                if g.is_empty or g.area < 4:
                    continue
                x0, y0, x1, y1 = g.bounds
                mask = alpha[
                    max(0, int(y0 - bounds[1])) : int(np.ceil(y1 - bounds[1])),
                    max(0, int(x0 - bounds[0])) : int(np.ceil(x1 - bounds[0])),
                ]
                if mask.size and np.mean(mask > 0) > 0.1:
                    raise ValueError(
                        'Crop contains separate native text; choose edit to remove the label while preserving the target, or keep_native when available.'
                    )
    if d['action'] == 'native_pattern':
        key = d.get('surface_part')
        replace = d.get('replace_parts')
        if (
            key not in surfaces
            or not isinstance(replace, list)
            or not set(replace) <= set(keys) - set(surfaces) - set(protected_keys)
        ):
            raise ValueError('Pattern needs an owned surface and only unprotected open hatch parts')
        surface = polygon(scene['parts'][key])
        for k in replace:
            lines = strokes(scene['parts'][k].get('commands', []))
            if not lines or not all(surface.buffer(1).covers(LineString(p)) for p in lines):
                raise ValueError('Hatch leaves surface')
        if d.get('pattern') not in PATTERNS or any(
            not re.fullmatch('#[0-9a-fA-F]{6}', str(d.get(k, ''))) for k in ('foreground', 'background')
        ):
            raise ValueError('Use a native pattern and RGB colors')
        d['shape_name'] = oid + '/' + json_part_id(key)
        d['replace_names'] = [scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in replace]
    return d


def chosen_image_scope(
    d: Dict[str, Any], *, keys: Sequence[str], scene: Dict[str, Any], target_box: Sequence[float]
) -> Sequence[float]:
    """The source box a choice covers: its edit box, the parts it replaces, or the whole target."""
    if d.get('edit_box'):
        return d['edit_box']
    replace = d['replace_parts']
    if replace and set(replace) != set(keys):
        bounds = [scene['parts'][k]['bbox_2d'] for k in replace]
        return [
            min(v[0] for v in bounds),
            min(v[1] for v in bounds),
            max(v[2] for v in bounds),
            max(v[3] for v in bounds),
        ]
    return target_box


def whole_pixel_box(scope: Sequence[float], *, clean: Image.Image) -> List[int]:
    """A source box widened to whole pixels and clipped to the image."""
    return [
        max(0, int(np.floor(scope[0]))),
        max(0, int(np.floor(scope[1]))),
        min(clean.width, int(np.ceil(scope[2]))),
        min(clean.height, int(np.ceil(scope[3]))),
    ]
