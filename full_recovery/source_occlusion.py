"""Order lines and the shapes they cross by what the source shows in front."""

from pathlib import Path

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import math
import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from PIL import Image
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from .stroke_geometry import arrow_strokes, resample  # noqa: F401  older modules import them from here
from .scene_parts import json_part_id, surviving_scene  # noqa: F401  older modules import them from here
from .source_occlusion_band import occlude_band  # noqa: F401  older modules import them from here


def note_fills_over_face(
    *,
    audit: Any,
    backdrop: Any,
    before: Any,
    face: Any,
    fills: Any,
    rgb: Any,
    row: Any,
    scene: Dict[str, Any],
    text_union: Any,
) -> None:
    """Note every fill whose expected colour the source shows over the face beside the text."""
    for key, owner, geom, pigment, opacity in fills:
        target = face.intersection(geom).buffer(-2)
        if target.is_empty or target.area < 16:
            continue
        expected = opacity * pigment + (1 - opacity) * backdrop
        if np.linalg.norm(expected - backdrop) < 30:
            continue
        x0, y0, x1, y1 = target.bounds
        xx, yy = np.meshgrid(np.linspace(x0, x1, 24), np.linspace(y0, y1, 24))
        points = np.c_[xx.ravel(), yy.ravel()]
        valid = np.array([target.contains(Point(p)) and not text_union.covers(Point(p)) for p in points])
        xy = np.rint(points[valid]).astype(int)
        if len(xy) < 12:
            continue
        xy[:, 0] = np.clip(xy[:, 0], 0, rgb.shape[1] - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, rgb.shape[0] - 1)
        pixels = rgb[xy[:, 1], xy[:, 0]].astype(float)
        front = np.linalg.norm(pixels - expected, axis=1)
        back = np.linalg.norm(pixels - backdrop, axis=1)
        support = float(np.mean((front < 45) & (front + 12 < back)))
        if support < 0.8:
            continue
        name = owner + '/' + scene['parts'][key].get('id', json_part_id(key))
        before.append(name)
        audit.append(
            {
                'arrow': row['id'],
                'shape_part': key,
                'shape_owner': owner,
                'placement_requested': True,
                'applied': False,
                'reason': 'source_visible_native_fill_in_filled_contour',
                'supported_fraction': support,
                'source_samples': len(xy),
            }
        )


def occlude_row(
    *,
    audit: Any,
    excluded: Any,
    fills: Any,
    part_placements: Any,
    placements: Any,
    rgb: Any,
    row: Any,
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    text_union: Any,
) -> None:
    """One pass of source_occlusion: decide, from the source pixels, what covers the placed text of one row."""
    if row['id'] in excluded:
        return
    if row.get('kind') == 'block_arrow':
        # Source-visible native details stay in front of an opaque block
        # contour. This reuses the same stroke-in-face evidence as shape
        # internal paint order; it never removes or changes either object.
        from shapely.geometry import LineString
        from shape_integration.styling.occlusion import visible_stroke_in_face

        paints = list(row.get('style', {}).get('shape_parts', {}).values())
        pigment = [p.get('fill') for p in paints]
        if not all(isinstance(p, str) for p in pigment):
            return
        colors = set(pigment)
        contours = [Polygon(c) for c in row.get('contours', ()) if len(c) >= 3]
        if (
            not part_placements
            or not paints
            or len(colors) != 1
            or not all(isinstance(c, str) for c in colors)
            or any(p.get('fill_opacity', 1) != 1 for p in paints)
            or not contours
            or any(not c.is_valid for c in contours)
        ):
            return
        face = unary_union(contours)
        fill = {'fill': next(iter(colors))}
        before = []
        # Filled labels can have the same border pigment as the block.
        # Observe their interior paint as well as the existing edge test.
        backdrop = np.array([int(fill['fill'][i : i + 2], 16) for i in (1, 3, 5)])
        note_fills_over_face(
            audit=audit,
            backdrop=backdrop,
            before=before,
            face=face,
            fills=fills,
            rgb=rgb,
            row=row,
            scene=scene,
            text_union=text_union,
        )
        for key, part in scene['parts'].items():
            style = styles.get(key, {})
            if part.get('status') != 'ok' or not style.get('stroke'):
                continue
            lines = [LineString(p) for p in strokes(part.get('commands', ())) if len(p) > 1]
            if not lines:
                continue
            support = visible_stroke_in_face(unary_union(lines), face, style, fill, rgb)
            if support is None:
                continue
            name = part['object_id'] + '/' + part.get('id', json_part_id(key))
            before.append(name)
            audit.append(
                {
                    'arrow': row['id'],
                    'shape_part': key,
                    'shape_owner': part['object_id'],
                    'placement_requested': True,
                    'applied': False,
                    'reason': 'source_visible_native_stroke_in_filled_contour',
                    'source_support': support,
                }
            )
        if before:
            placements[row['id']] = {'before': sorted(set(before)), 'after': []}
        return
    routes = arrow_strokes(row)
    length = sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in routes)
    q = resample(routes, min(2048, max(80, math.ceil(length))))
    if not len(q):
        return
    xy = np.rint(q).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, rgb.shape[1] - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, rgb.shape[0] - 1)
    pixels = rgb[xy[:, 1], xy[:, 0]].astype(float)
    color = row.get('style', {}).get('color')
    if not isinstance(color, str):
        return
    ink = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    ink_distance = np.linalg.norm(pixels - ink, axis=1)
    points = [Point(p) for p in q]
    # A fitted centerline can miss a one-pixel source stroke. Inspect a
    # bounded normal band, rather than treating background at that one
    # coordinate as proof that a shape hides the complete native route.
    tangent = np.gradient(q, axis=0)
    norm = np.linalg.norm(tangent, axis=1)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]] / np.maximum(norm[:, None], 1e-8)
    radius = max(2.0, min(6.0, (row.get('style', {}).get('width_px') or 1.0) * 0.9 + 1.0))
    offsets = np.arange(-radius, radius + 0.25, 0.5)
    band = np.rint(q[:, None] + normal[:, None] * offsets[None, :, None]).astype(int)
    band[:, :, 0] = np.clip(band[:, :, 0], 0, rgb.shape[1] - 1)
    band[:, :, 1] = np.clip(band[:, :, 1], 0, rgb.shape[0] - 1)
    band_pixels = rgb[band[:, :, 1], band[:, :, 0]].astype(float)
    band_ink = np.linalg.norm(band_pixels - ink, axis=2)
    labelled = np.array([text_union.contains(p) for p in points]) if not text_union.is_empty else np.zeros(len(q), bool)
    before = []
    after = []
    for key, owner, geom, fill, opacity in fills:
        occlude_band(
            after=after,
            audit=audit,
            band_ink=band_ink,
            band_pixels=band_pixels,
            before=before,
            fill=fill,
            fills=fills,
            geom=geom,
            ink=ink,
            ink_distance=ink_distance,
            key=key,
            labelled=labelled,
            opacity=opacity,
            owner=owner,
            part_placements=part_placements,
            pixels=pixels,
            placements=placements,
            points=points,
            q=q,
            radius=radius,
            rgb=rgb,
            routes=routes,
            row=row,
            scene=scene,
        )
    if part_placements and before:
        placements[row['id']] = {'before': sorted(set(before)), 'after': sorted(set(after))}


def source_occlusion(
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    arrows: List[Any],
    source: Optional[Path],
    excluded: Set[Any],
    *,
    part_placements: bool = False,
    texts: Sequence[Any] = (),
) -> Tuple[Any, ...]:
    """Place a line behind a filled object only where source pixels hide it."""
    if source is None:
        return {}, []
    with Image.open(source) as image:
        rgb = np.asarray(image.convert('RGB'))
    from shapely import affinity
    from shapely.geometry import box as text_box

    text_regions = []
    for text in texts:
        if 'frame_px' not in text:
            continue
        x, y, w, h = text['frame_px']
        geometry = text_box(x, y, x + w, y + h)
        text_regions.append(affinity.rotate(geometry, text.get('rotation_deg', 0), origin=(x + w / 2, y + h / 2)))
    text_union = unary_union(text_regions)
    fills = []
    for key, p in scene['parts'].items():
        s = styles.get(key, {})
        if p.get('status') != 'ok' or not isinstance(s.get('fill'), str):
            continue
        opacity = s.get('fill_opacity', 1)
        if opacity <= 0:
            continue
        cs = p.get('commands', [])
        if not cs or cs[-1][0] != 'Z':
            continue
        contours = strokes(cs)
        if p.get('kind') == 'cylinder' and len(contours) == 2:
            contours = contours[-1:]  # Native rim seam is not a second filled face.
        if len(contours) != 1:
            continue
        geom = Polygon(contours[0])
        if not geom.is_valid or geom.area <= 0:
            continue
        inner = geom.buffer(-max(0.5, (s.get('width_px') or 0) / 2))
        if not inner.is_empty:
            color = np.array([int(s['fill'][i : i + 2], 16) for i in (1, 3, 5)])
            fills.append((key, p['object_id'], inner, color, opacity))
    placements = {}
    audit = []
    for row in arrows:
        occlude_row(
            audit=audit,
            excluded=excluded,
            fills=fills,
            part_placements=part_placements,
            placements=placements,
            rgb=rgb,
            row=row,
            scene=scene,
            styles=styles,
            text_union=text_union,
        )
    return placements, audit
