"""Bound what a picture owns: its crop, its frames, and the parts it may replace."""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import box, LineString
from shapely.ops import unary_union
from .handoff import strokes, arrow_strokes
from .texture_patterns import polygon
from .part_extent import part_extent


def clip_source_edge(path: Path, placement: List[Any], canvas: Sequence[Any], source_box: List[Any]) -> List[Any]:
    """Keep the original slide clipping, without stretching edited pixels."""
    b = np.asarray(placement, float)
    size = np.asarray(canvas, float)
    outside = [b[0] < 0, b[1] < 0, b[2] > size[0], b[3] > size[1]]
    if not any(outside):
        return list(placement)
    allowed = [source_box[0] == 0, source_box[1] == 0, source_box[2] == canvas[0], source_box[3] == canvas[1]]
    if any(o and not a for o, a in zip(outside, allowed)):
        raise ValueError('Edited silhouette leaves source target/slide')
    with Image.open(path) as im:
        scale = (b[2:] - b[:2]) / np.asarray(im.size)
        lo = np.maximum(0, np.ceil(-b[:2] / scale)).astype(int)
        hi = np.minimum(im.size, np.floor((size - b[:2]) / scale)).astype(int)
        if np.any(hi <= lo):
            raise ValueError('Edited target lies outside slide')
        cropped = im.crop((*lo, *hi))
    cropped.save(path)
    return [*(b[:2] + lo * scale), *(b[:2] + hi * scale)]


def clip_owned_crop(
    rgba: Image.Image,
    source_box: List[Any],
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    keys: List[Any],
    *,
    owned_box: Optional[List[Any]] = None,
) -> Tuple[Any, ...]:
    """Exclude crop padding beyond an existing complete enclosure.

    The crop decision retains source pixels inside an already fitted frame;
    nearby incoming arrowheads must not be baked into its padded rectangle.
    The enclosure must also cover the source-owned target, which can contain
    missing native parts. The observation crop may include external padding.
    Edited silhouettes and targets without a complete enclosure stay unchanged.
    """
    paths = [p for k in keys for p in strokes(scene['parts'][k].get('commands', [])) if len(p) > 1]
    if not paths:
        return rgba, None
    points = np.concatenate(paths)
    lower = points.min(0)
    upper = points.max(0)
    options = []
    for k in keys:
        surface = polygon(scene['parts'][k])
        if surface is None:
            continue
        bounds = surface.bounds
        margin = max(1.0, (styles.get(k, {}).get('width_px') or 0) / 2 + 1)
        if owned_box is not None:
            lo = np.asarray(bounds[:2]) - margin
            hi = np.asarray(bounds[2:]) + margin
            if np.any(np.asarray(owned_box[:2]) < lo) or np.any(np.asarray(owned_box[2:]) > hi):
                continue
        if np.any(np.asarray(bounds[:2]) > lower + 1) or np.any(np.asarray(bounds[2:]) < upper - 1):
            continue
        if all(surface.buffer(1).covers(LineString(p)) for p in paths):
            options.append((surface.area, k, surface))
    if not options:
        return rgba, None
    _, key, surface = min(options, key=lambda v: v[0])
    boundary = surface.buffer(max(1.0, (styles.get(key, {}).get('width_px') or 0) / 2 + 1))
    mask = Image.new('L', rgba.size, 0)
    draw = ImageDraw.Draw(mask)
    x, y = source_box[:2]
    sx = rgba.width / (source_box[2] - x)
    sy = rgba.height / (source_box[3] - y)
    draw.polygon([((px - x) * sx, (py - y) * sy) for px, py in boundary.exterior.coords], fill=255)
    alpha = np.minimum(np.asarray(rgba.getchannel('A')), np.asarray(mask))
    result = rgba.copy()
    result.putalpha(Image.fromarray(alpha))
    return result, key


def native_frames(scene: Dict[str, Any], keys: List[Any]) -> List[Any]:
    """Keep the unit's outer enclosure, not every repeated cell inside it."""
    result = []
    for key in keys:
        part = scene['parts'][key]
        if part.get('kind') not in ('rectangle', 'rounded_rectangle', 'ellipse') or not part.get(
            'native_parameters_original'
        ):
            continue
        surface = polygon(part)
        if surface is None:
            continue
        others = [k for k in keys if k != key]

        def contained(k: str) -> bool:
            other = scene['parts'][k]
            footprint = polygon(other)
            if footprint is None:
                paths = [LineString(p) for p in strokes(other.get('commands', [])) if len(p) > 1]
                footprint = unary_union(paths) if paths else box(*other['bbox_2d'])
            return surface.covers(footprint)

        if others and all(contained(k) for k in others):
            result.append(key)
    return result


def clip_asset_scope(
    rgba: Image.Image,
    placement: List[Any],
    target_box: List[Any],
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    frames: Sequence[Any] = (),
    foreground: Sequence[Any] = (),
    owned_parts: Sequence[Any] = (),
) -> Image.Image:
    """Clip pixels, never resize the editor's object or repaint native borders."""
    region = box(*target_box)
    enclosed = [(key, polygon(scene['parts'][key])) for key in frames]
    enclosed = [(key, surface) for key, surface in enclosed if surface is not None]
    if (
        owned_parts
        and enclosed
        and all(
            any(surface.covers(part_extent(scene['parts'][key]['bbox_2d'])) for _, surface in enclosed)
            for key in owned_parts
        )
    ):
        # Several failed symbols inside separate native cells own those cell
        # interiors, not the grid/frames between their union bounding box.
        region = region.intersection(
            unary_union(
                [
                    surface.buffer(-max(1.0, (styles.get(key, {}).get('width_px') or 0) / 2 + 1))
                    for key, surface in enclosed
                    if any(surface.covers(part_extent(scene['parts'][part]['bbox_2d'])) for part in owned_parts)
                ]
            )
        )
    for key in frames:
        surface = polygon(scene['parts'][key])
        if surface is not None:
            margin = max(1.0, (styles.get(key, {}).get('width_px') or 0) / 2 + 1)
            if surface.buffer(1).covers(region):
                region = region.intersection(surface.buffer(-margin))
            else:
                region = region.difference(surface.boundary.buffer(margin))
    for key in foreground:
        surface = polygon(scene['parts'][key])
        if (
            surface is not None
            and isinstance(styles.get(key, {}).get('fill'), (str, dict))
            and styles.get(key, {}).get('fill_opacity', 1) == 1
        ):
            region = region.difference(surface.buffer((styles.get(key, {}).get('width_px') or 0) / 2))
        else:
            lines = [LineString(path) for path in strokes(scene['parts'][key].get('commands', [])) if len(path) > 1]
            if lines:
                region = region.difference(
                    unary_union(lines).buffer(max(1.0, (styles.get(key, {}).get('width_px') or 1) / 2 + 1))
                )
    from shapely import contains_xy

    x = placement[0] + (np.arange(rgba.width) + 0.5) * (placement[2] - placement[0]) / rgba.width
    y = placement[1] + (np.arange(rgba.height) + 0.5) * (placement[3] - placement[1]) / rgba.height
    inside = contains_xy(region, x[None, :], y[:, None])
    result = rgba.copy()
    result.putalpha(Image.fromarray(np.where(inside, np.asarray(rgba.getchannel('A')), 0).astype('uint8')))
    if result.getchannel('A').getbbox() is None:
        raise ValueError('No pixels remain inside the owned image scope')
    return result


def owner_matches(scene: Dict[str, Any], images: Sequence[Any]) -> Tuple[Any, ...]:
    """Match proposals to localized objects, never to a containing network."""
    matches = {}
    unmatched = []
    for image in images:
        a = box(*image['source_box_half_open'])
        scores = []
        for oid, obj in scene['objects'].items():
            candidate = obj.get('candidate', {})
            b = candidate.get('bbox_2d')
            if not b:
                continue
            parts = [p for p in scene['parts'].values() if p.get('object_id') == oid]
            if not parts and obj.get('state') not in ('unresolved', 'rejected', 'failed'):
                continue
            # A containing frame cannot stand in for its registered interior.
            # Bbox overlap nominates an owner only when it actually has native
            # content inside that image's replacement footprint. Word labels
            # such as "network" or "icon" do not establish this relation.
            scoped = [box(*p['bbox_2d']) for p in parts if a.buffer(3).covers(part_extent(p['bbox_2d']))]
            if parts and not scoped:
                continue
            g = box(*b)
            score = a.intersection(g).area / max(a.union(g).area, 1)
            # A registered icon can occupy only part of a compound card. Bind
            # it to that owner so it cannot be inserted again beside a whole-
            # card replacement. The review below limits replacement to its parts.
            if scoped:
                footprint = unary_union(scoped)
                score = max(score, a.intersection(footprint).area / max(a.union(footprint).area, 1))
            if score >= 0.45:
                scores.append((score, oid))
        scores.sort(reverse=True)
        if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.05):
            matches.setdefault(scores[0][1], []).append(image)
        else:
            unmatched.append(image)
    return matches, unmatched


def remove_frame_copies(
    rgba: Image.Image,
    placement: List[Any],
    source: Image.Image,
    scene: Dict[str, Any],
    frames: List[Any],
    replaced: List[Any] = (),
) -> Tuple[Any, ...]:
    """Remove measured source copies of retained native enclosure strokes."""
    from .source_enclosures import retained_rim, remove_retained_rim

    copies = []
    for key in frames:
        if key in replaced:
            continue
        measured = retained_rim(source, scene['parts'][key])
        if measured is None:
            continue
        rgba, removed = remove_retained_rim(rgba, placement, measured)
        if removed['removed_nontransparent_pixels']:
            copies.append({'native_frame': key, **removed})
    return rgba, copies


def compact_unit(scene: Dict[str, Any], oid: str) -> bool:
    """Nominate bounded composite units without a description-word classifier."""
    obj = scene['objects'][oid].get('candidate', {})
    b = obj.get('bbox_2d')
    if not b or obj.get('kind') != 'compound_symbol':
        return False
    return b[2] > b[0] and b[3] > b[1] and (b[2] - b[0]) * (b[3] - b[1]) <= 0.025 * np.prod(scene['source_size'])


def connected_owner(scene: Dict[str, Any], oid: Optional[str], keys: List[Any], arrows: Sequence[Any] = ()) -> bool:
    """Use the geometry observation's roles, including delegated connections.

    Area nominates a review; it cannot turn a connected node group into a
    single image. A leaf illustration with no connections remains eligible.
    """
    from shape_integration.fitting.connectivity import fitted_connections

    parts = {k: scene['parts'][k] for k in keys}
    owners = {p.get('object_id') for p in parts.values()} | {oid}
    receipts = [scene['objects'].get(owner, {}).get('declared_ownership') for owner in owners if owner is not None]
    # The source roles distinguish a geometric solid's intrinsic edges from
    # a node-link network. Infer routes only for legacy owners without roles.
    if any(not r for r in receipts) and fitted_connections(parts)['routes']:
        return True
    receipts = [r for r in receipts if r]
    links = any(
        r in ('connection', 'directional_connection', 'directional_head')
        for receipt in receipts
        for r in receipt.get('retained_roles', {}).values()
    )
    delegated = any(p.get('owner') == 'arrow' for r in receipts for p in r.get('delegated_parts', []))
    links = links or delegated and any(r.get('unit') == 'neural_network' for r in receipts)
    # Missing delegated headless links still own the network's connections.
    # An absent arrow product cannot authorize rasterizing its native nodes.
    links = links or any(
        p.get('owner') == 'arrow' and p.get('role') == 'connection'
        for r in receipts
        for p in r.get('delegated_parts', [])
    )
    from shape_integration.fitting.connectivity import node_catalog, node_pair

    nodes, boxes = node_catalog(parts)
    # Delegation can describe an external arrow leaving an image. Only a route
    # joining two nodes in this visual unit establishes internal connectivity.
    if not links and delegated:
        links = any(
            node_pair(path, nodes, boxes)
            for arrow in arrows
            if arrow.get('beziers') or ('start' in arrow and 'end' in arrow)
            for path in arrow_strokes(arrow)
        )
    endpoints = nodes + boxes
    distinct = []
    for key, center, radius in endpoints:
        if not any(np.linalg.norm(center - old) < 2 for old in distinct):
            distinct.append(center)
    return bool(links and len(distinct) > 1)


def matched_subowners(
    scene: Dict[str, Any], matched: Dict[str, Any], covered: Set[Any] = (), protected_keys: Tuple[Any, ...] = ()
) -> Dict[str, Any]:
    """Nominate complete subowners inside an already matched image's bounds."""
    result = {}
    claimed = set(covered)
    by_owner = {oid: [k for k, p in scene['parts'].items() if p['object_id'] == oid] for oid in scene['objects']}
    for oid, assets in matched.items():
        regions = [
            box(*a['source_box_half_open']) for a in assets if a.get('category') in ('complex_icon', 'illustration')
        ]
        for child, keys in by_owner.items():
            if child in matched or not keys or set(keys) & claimed:
                continue
            if any(all(region.covers(part_extent(scene['parts'][k]['bbox_2d'])) for k in keys) for region in regions):
                eligible = [k for k in keys if k not in protected_keys]
                result.setdefault(oid, []).extend(eligible)
                claimed.update(eligible)
    return result


def registry_groups(assets: List[Any], parts: Dict[str, Any]) -> List[Any]:
    """Review shared native replacement claims once, before generating pixels."""
    groups = []
    for asset in assets:
        keys = set(parts.get(asset['id'], []))
        members = [asset]
        remaining = []
        for group, claimed in groups:
            if keys & claimed:
                members.extend(group)
                keys.update(claimed)
            else:
                remaining.append((group, claimed))
        groups = [*remaining, (members, keys)]
    # Recompute the leader's complete leaf set; the review already supports
    # several registered source regions belonging to one representation task.
    for members, keys in groups:
        if keys:
            parts[members[0]['id']] = sorted(keys)
    return [members for members, keys in groups]
