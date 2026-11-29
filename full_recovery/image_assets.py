"""One owner, one visual decision, one raster commit (including old registries)."""

from typing import Any, Dict, Set, Tuple

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely.geometry import box, LineString
from shapely.ops import unary_union

from .foreground_candidates import overlapping as foreground_candidates
from .handoff import json_part_id, strokes, arrow_strokes
from .texture_layer import above_covering, behind_contained, opaque_boxes
from .texture_patterns import PATTERNS, polygon, texture_candidates
from png2pptx.images.ownership import IMAGE_OWNERSHIP
from .image_commit import commit  # noqa: F401  older modules import them from here
from .image_scope import (
    clip_asset_scope,
    clip_owned_crop,
    clip_source_edge,
    compact_unit,
    connected_owner,
    matched_subowners,
    native_frames,
    owner_matches,
    registry_groups,
    remove_frame_copies,
)  # noqa: F401  older modules import them from here
from .image_nested import consolidate_nested_assets  # noqa: F401  older modules import them from here
import functools
from .image_review_owner import ASSET_SCOPE_PROTOCOL, review_owner  # noqa: F401  older modules import them from here
from .part_extent import part_extent


def nominate_registry_parts(
    *, ids: Any, scene: Dict[str, Any], unmatched: Any
) -> Tuple[Set[Any], Set[Any], Dict[str, Any]]:
    """Find the objects delegated to images or left incomplete, and the parts each registered image covers."""
    ids.update(oid for oid in scene['objects'] if compact_unit(scene, oid))
    # A selected partial fit can retain a correct frame while omitting its
    # payload. Its existing completeness record nominates the same visual
    # decision; prose claiming delegation does not create an image task.
    incomplete = {oid for oid, obj in scene['objects'].items() if obj.get('completeness_status') == 'incomplete'}
    ids.update(incomplete)
    # A failed observation has no part to trigger texture/icon heuristics.
    # Its localized target still needs the same single representation decision.
    ids.update(
        oid
        for oid, obj in scene['objects'].items()
        if not obj.get('part_keys')
        and obj.get('state') in ('unresolved', 'rejected', 'failed')
        and (bounds := obj.get('candidate', {}).get('bbox_2d'))
        and (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) <= 0.025 * np.prod(scene['source_size'])
    )
    # Image delegation still needs an asset task, including matched registry
    # images with no native parts. Only other branches bypass image realization.
    delegated_only = {
        oid
        for oid, obj in scene['objects'].items()
        if not obj.get('part_keys')
        and (receipt := obj.get('declared_ownership'))
        and receipt.get('delegated_parts')
        and not receipt.get('retained_roles')
        and not any(p.get('owner') == 'image' for p in receipt['delegated_parts'])
    }
    ids.difference_update(delegated_only)
    # A small registered illustration may span several native owners. Give
    # that single existing image task the exact enclosed parts, instead of
    # separately replacing its small sub-icon and then inserting the whole crop.
    registry_parts = {}
    for a in unmatched:
        region = box(*a['source_box_half_open'])
        if a.get('category') not in ('complex_icon', 'illustration') or region.area > 0.025 * np.prod(
            scene['source_size']
        ):
            continue
        keys = [k for k, p in scene['parts'].items() if region.buffer(3).covers(part_extent(p['bbox_2d']))]
        keys = [
            k
            for k in keys
            if not any(
                box(*other['bbox_2d']).covers(part_extent(scene['parts'][k]['bbox_2d']))
                and not region.buffer(3).covers(box(*other['bbox_2d']))
                for other in scene['parts'].values()
                if other.get('native_parameters_original')
                and other.get('kind') in ('ellipse', 'rectangle', 'rounded_rectangle')
                and other is not scene['parts'][k]
            )
        ]
        if keys:
            registry_parts[a['id']] = keys
    return delegated_only, incomplete, registry_parts


def gather_reviews(
    *,
    delegated_only: Any,
    folder: Path,
    images: Any,
    incomplete: Any,
    one: Any,
    preserved: Any,
    scene: Dict[str, Any],
    sha: Any,
    tasks: Any,
    transparent_exterior: Any,
    unfitted: Any,
) -> Dict[str, Any]:
    """Review the image tasks four at a time and assemble the result of the texture review."""
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [(oid, reg, pool.submit(one, oid, reg)) for oid, reg in tasks]
        for oid, reg, future in pending:
            try:
                results.append(future.result())
            except (ValueError, RuntimeError) as exc:
                results.append(
                    {
                        'owner': oid,
                        'registry_ids': [a['id'] for a in reg],
                        'action': 'keep_native'
                        if any(p['object_id'] == oid for p in scene['parts'].values())
                        else 'unresolved',
                        'reason': str(exc),
                        'unresolved': True,
                    }
                )
    assets = []
    for a in preserved:
        row = {
            **a,
            'owner': None,
            'role': 'photo' if a['category'] == 'natural_photo' else 'icon',
            'source_size': scene['source_size'],
            'replace_parts': [],
            'registry_preserved_without_rejudgment': True,
        }
        if a['category'] == 'complex_icon' and a.get('extraction_method') == 'source_crop':
            # Preserve the known target pixels and original placement. Only
            # border-connected white becomes transparent; no generative retry.
            try:
                with Image.open(a['path']) as im:
                    rgba = transparent_exterior(im, tolerance=0, adaptive=False)
                path = folder / (a['id'] + '_alpha.png')
                rgba.save(path)
                row.update(path=str(path.resolve()), sha256=sha(path), extraction_method='source_crop_alpha')
            except ValueError:
                pass
        assets.append(row)
    assets.extend(r['asset'] for r in results if r.get('asset'))
    patterns = [r for r in results if r.get('action') == 'native_pattern']
    pattern_keys = {k for r in patterns for k in r['replace_parts']}
    dropped = pattern_keys | {k for a in assets for k in a['replace_parts']}
    unresolved = {i for r in results if r.get('action') == 'unresolved' for i in r['registry_ids']}
    result = {
        'protocol': 'unified_image_scoped_ownership.9',
        'assets': assets,
        'native_patterns': patterns,
        'delegated_only_owners_not_reintroduced': sorted(delegated_only),
        'incomplete_owner_candidates': sorted(incomplete),
        'unfitted_shape_keys': sorted(unfitted),
        'drop_shape_keys': sorted(dropped),
        'drop_arrow_names': sorted({n for a in assets for n in a.get('replace_arrows', [])}),
        # Whole-owner raster replacement commits before arrow merge; only
        # pattern strokes still require the native segment-removal path.
        'drop_shape_names': sorted(scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in pattern_keys),
        'reviews': results,
        'model_calls': sum(not r.get('model_call_skipped') for r in results),
        'registry_ids_consumed': [a['id'] for a in images if a['id'] not in unresolved],
        'unresolved_registry_ids': sorted(unresolved),
        'separate_legacy_image_insertion': False,
    }
    return result


def review(
    scene,
    styles,
    arrows,
    texts,
    source,
    native_preview,
    folder,
    runtime,
    *,
    images=(),
    selected=None,
    protected_keys=(),
    editor=None,
    cached_assets=(),
    defer_cleanup=False,
    preserve_icon_pixels=False,
):
    """The old registry is evidence for this decision, not a later insertion queue."""
    from shape_integration.common import save, sha
    from .image_edit import transparent_exterior

    # Failed fits remain in the source scene for geometry repair, but have no
    # native footprint to compare, replace or protect. Keep their owners and
    # localized source bounds: an empty/partial owner still needs review.
    unfitted = {k: p for k, p in scene['parts'].items() if p.get('status', 'ok') != 'ok' or p.get('bbox_2d') is None}
    if unfitted:
        scene = {**scene, 'parts': {k: p for k, p in scene['parts'].items() if k not in unfitted}}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        clean = im.convert('RGB')
    with Image.open(native_preview) as im:
        native = im.convert('RGB')
    if native.size != clean.size:
        raise ValueError('Asset review requires original coordinates')
    from .source_ellipsis import observe as observe_ellipsis, clear_image_copies

    native_ellipsis = observe_ellipsis(clean, texts, arrows)
    matched, unmatched = owner_matches(scene, images)
    ids = set(texture_candidates(scene, editor is not None) if selected is None else selected)
    ids.update(matched)
    delegated_only, incomplete, registry_parts = nominate_registry_parts(ids=ids, scene=scene, unmatched=unmatched)
    covered = {k for keys in registry_parts.values() for k in keys}
    # A matched image can contain subowners too. Include their complete native
    # footprint in the same representation decision, within the existing crop.
    matched_parts = matched_subowners(scene, matched, covered, protected_keys)
    covered.update(k for keys in matched_parts.values() for k in keys)
    ids = {
        oid
        for oid in ids
        if not (owned := {k for k, p in scene['parts'].items() if p['object_id'] == oid})
        or not owned - set(native_frames(scene, list(owned))) - set(protected_keys) <= covered
    }

    # No native competitor means there is no representation choice to repeat.
    # Preserve already registered photos/icons; decoration backgrounds still
    # need foreground removal and cannot take this pass-through path.
    def needs_cleanup(asset: Dict[str, Any]) -> bool:
        region = box(*asset['source_box_half_open'])
        if any(t.get('bbox_2d') and region.intersection(box(*t['bbox_2d'])).area > 4 for t in texts):
            return True
        return any(
            isinstance(styles.get(k, {}).get('fill'), str)
            and region.intersection(box(*p['bbox_2d'])).area > 4
            and not box(*p['bbox_2d']).covers(region)
            for k, p in scene['parts'].items()
        )

    # A registered raster/illustration is already source evidence.  If its
    # crop contains neither native text nor a competing foreground surface,
    # retaining that exact crop is the only representation decision needed.
    # Sending it through the model can return keep_native and silently drop
    # the whole asset (particularly for small scientific panels).  Keep the
    # same cleanup and registry-scope gates used by icons; no asset identity
    # or case-specific rule is involved here.
    source_asset_categories = {'natural_photo', 'complex_icon', 'illustration', 'scientific_raster'}
    preserved = [
        a
        for a in unmatched
        if (a.get('category') in source_asset_categories and not needs_cleanup(a)) and a['id'] not in registry_parts
    ]
    tasks = [(oid, matched.get(oid, [])) for oid in sorted(ids)]
    tasks.extend(
        (None, group) for group in registry_groups([a for a in unmatched if a not in preserved], registry_parts)
    )

    one = functools.partial(
        review_owner,
        arrows=arrows,
        cached_assets=cached_assets,
        clean=clean,
        clear_image_copies=clear_image_copies,
        covered=covered,
        defer_cleanup=defer_cleanup,
        editor=editor,
        folder=folder,
        incomplete=incomplete,
        matched_parts=matched_parts,
        native=native,
        native_ellipsis=native_ellipsis,
        preserve_icon_pixels=preserve_icon_pixels,
        protected_keys=protected_keys,
        registry_parts=registry_parts,
        runtime=runtime,
        save=save,
        scene=scene,
        sha=sha,
        styles=styles,
        texts=texts,
        transparent_exterior=transparent_exterior,
        unfitted=unfitted,
    )

    result = gather_reviews(
        delegated_only=delegated_only,
        folder=folder,
        images=images,
        incomplete=incomplete,
        one=one,
        preserved=preserved,
        scene=scene,
        sha=sha,
        tasks=tasks,
        transparent_exterior=transparent_exterior,
        unfitted=unfitted,
    )
    save(folder / 'audit.json', result)
    return result
