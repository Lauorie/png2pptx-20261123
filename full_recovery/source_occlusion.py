"""Order lines and the shapes they cross by what the source shows in front."""

import math
import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from PIL import Image
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from .stroke_geometry import arrow_strokes, resample  # noqa: F401  older modules import them from here
from .scene_parts import json_part_id, surviving_scene  # noqa: F401  older modules import them from here


def source_occlusion(scene, styles, arrows, source, excluded, *, part_placements=False, texts=()):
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
        if row['id'] in excluded:
            continue
        if row.get('kind') == 'block_arrow':
            # Source-visible native details stay in front of an opaque block
            # contour. This reuses the same stroke-in-face evidence as shape
            # internal paint order; it never removes or changes either object.
            from shapely.geometry import LineString
            from shape_integration.styling.occlusion import visible_stroke_in_face

            paints = list(row.get('style', {}).get('shape_parts', {}).values())
            pigment = [p.get('fill') for p in paints]
            if not all(isinstance(p, str) for p in pigment):
                continue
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
                continue
            face = unary_union(contours)
            fill = {'fill': next(iter(colors))}
            before = []
            # Filled labels can have the same border pigment as the block.
            # Observe their interior paint as well as the existing edge test.
            backdrop = np.array([int(fill['fill'][i : i + 2], 16) for i in (1, 3, 5)])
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
            continue
        routes = arrow_strokes(row)
        length = sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in routes)
        q = resample(routes, min(2048, max(80, math.ceil(length))))
        if not len(q):
            continue
        xy = np.rint(q).astype(int)
        xy[:, 0] = np.clip(xy[:, 0], 0, rgb.shape[1] - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, rgb.shape[0] - 1)
        pixels = rgb[xy[:, 1], xy[:, 0]].astype(float)
        color = row.get('style', {}).get('color')
        if not isinstance(color, str):
            continue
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
        labelled = (
            np.array([text_union.contains(p) for p in points]) if not text_union.is_empty else np.zeros(len(q), bool)
        )
        before = []
        after = []
        for key, owner, geom, fill, opacity in fills:
            part = scene['parts'][key]
            measured = part.get('diagnostics_local', {}).get('source_primitive_registration', {})
            if measured.get('perimeter_support', 0) >= 0.8 and opacity == 1:
                # Source-measured opaque nodes retain their visible perimeter
                # above an attached native head. The centerline alone can end
                # outside the node while its oval/triangle paint overlaps it.
                width = row.get('style', {}).get('width_px') or 1.0
                ends = [Point(path[index]) for path in routes for index in (0, -1)]
                attached = any(geom.buffer(3 * width).covers(point) for point in ends)
                probe = geom.buffer(-max(1.0, width / 2))
                if attached and not probe.is_empty:
                    b = np.asarray(probe.bounds)
                    lo = np.maximum(0, np.floor(b[:2])).astype(int)
                    hi = np.minimum(rgb.shape[1::-1], np.ceil(b[2:])).astype(int)
                    yy, xx = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
                    inside_face = np.array(
                        [probe.contains(Point(x, y)) for x, y in zip(xx.ravel(), yy.ravel())]
                    ).reshape(xx.shape)
                    values = rgb[lo[1] : hi[1], lo[0] : hi[0]][inside_face].astype(float)
                    contrast = np.linalg.norm(ink - fill)
                    visible_ink = (
                        (np.linalg.norm(values - ink, axis=1) + 12 < np.linalg.norm(values - fill, axis=1))
                        if contrast > 35
                        else np.zeros(len(values), bool)
                    )
                    if (
                        len(values) >= 12
                        and np.mean(np.linalg.norm(values - fill, axis=1) < 20) >= 0.9
                        and visible_ink.mean() < 0.05
                    ):
                        name = owner + '/' + part.get('id', json_part_id(key))
                        before.append(name)
                        audit.append(
                            {
                                'arrow': row['id'],
                                'shape_owner': owner,
                                'shape_part': key,
                                'placement_requested': True,
                                'applied': False,
                                'reason': 'complete_source_node_perimeter_above_attached_native_head',
                            }
                        )
                        continue
            # The normal search band must stay inside the opaque face. Its
            # own black border is not evidence of a shaft crossing its fill.
            core = geom.buffer(-radius)
            inside = np.array([core.contains(p) for p in points]) & ~labelled
            if inside.sum() < 3:
                continue
            part = scene['parts'][key]
            name = owner + '/' + part.get('id', json_part_id(key))
            band_fill = np.linalg.norm(band_pixels - fill, axis=2)
            if opacity < 1:
                # A translucent face attenuates a rear connector rather than
                # hiding it. Use the known paint mixture, not opaque-fill proof.
                mixture = opacity * fill + (1 - opacity) * ink
                band_mix = np.linalg.norm(band_pixels - mixture, axis=2)
                tinted = np.any((band_mix < 35) & (band_mix + 12 < band_ink) & (band_mix + 12 < band_fill), axis=1)
                raw_visible = np.any((band_ink < 35) & (band_ink + 12 < band_mix), axis=1)
                if np.mean(tinted[inside]) >= 0.65 and np.mean(raw_visible[inside]) < 0.1:
                    if part_placements:
                        before.append(name)
                    else:
                        placements.setdefault(row['id'], []).append(owner)
                    audit.append(
                        {
                            'arrow': row['id'],
                            'shape_owner': owner,
                            'shape_part': key,
                            'applied': not part_placements,
                            'placement_requested': part_placements,
                            'reason': 'source_translucent_face_tints_stroke',
                            'fill_opacity': opacity,
                            'source_tinted_samples': int(np.sum(inside & tinted)),
                        }
                    )
                elif np.any(inside & raw_visible):
                    after.append(name)
                continue
            visible = np.any((band_ink < 70) & (band_ink + 12 < band_fill), axis=1)
            hidden = (np.linalg.norm(pixels - fill, axis=1) + 12 < ink_distance) & ~visible
            # An isolated crossing glyph can cover several resampled points.
            # Require source-visible ink to persist along the route beyond its
            # normal search corridor, or cover a substantial part of this face.
            # Express the run in source pixels, independent of sample density.
            evidence = inside & visible
            edge = np.diff(np.r_[False, evidence, False].astype(int))
            starts = np.flatnonzero(edge == 1)
            ends = np.flatnonzero(edge == -1)
            step = float(np.median(np.linalg.norm(np.diff(q, axis=0), axis=1)))
            span = max(3.0, 2 * radius + (row.get('style', {}).get('width_px') or 1.0))
            persistent = any(
                b - a >= 3 and float(np.linalg.norm(np.diff(q[a:b], axis=0), axis=1).sum()) + step >= span
                for a, b in zip(starts, ends)
            )
            source_visible = persistent or float(np.mean(visible[inside])) >= 0.1
            if np.mean(hidden[inside]) < 0.9 or source_visible:
                if source_visible:
                    after.append(name)
                continue
            # Absence near a fitted route cannot prove that an opaque face
            # hides it when the entire route lies inside that face. There is
            # no observed entry/exit boundary to establish occlusion; a small
            # localization error otherwise hides long lines under panels.
            # Leave such existence/geometry questions to source ownership.
            if all(geom.covers(p) for p in points):
                audit.append(
                    {
                        'arrow': row['id'],
                        'shape_owner': owner,
                        'shape_part': key,
                        'applied': False,
                        'placement_requested': False,
                        'reason': 'contained_route_without_occlusion_boundary_evidence',
                        'source_band_radius_px': radius,
                        'source_visible_samples': int(np.sum(inside & visible)),
                    }
                )
                continue
            if part_placements:
                before.append(name)
                audit.append(
                    {
                        'arrow': row['id'],
                        'shape_owner': owner,
                        'shape_part': key,
                        'occluded_samples': int(inside.sum()),
                        'applied': False,
                        'placement_requested': True,
                        'reason': 'source_fill_hides_stroke_part',
                        'source_band_radius_px': radius,
                        'source_visible_samples': int(np.sum(inside & visible)),
                        'source_visible_minimum_span_px': span,
                        'source_visible_contiguous': persistent,
                        'text_covered_samples_excluded': int(labelled.sum()),
                        'application_check': 'composition.source_occlusion_placements',
                    }
                )
                continue
            # A whole compound cannot be moved in front if its opaque panel
            # would also hide source-visible portions of this same route.
            blocked = False
            for other, oid, body, pigment, other_opacity in fills:
                if oid != owner or other == key:
                    continue
                covered = np.array([body.contains(p) for p in points]) & ~inside
                if np.sum(covered & visible) >= 3:
                    blocked = True
                    break
            audit.append(
                {
                    'arrow': row['id'],
                    'shape_owner': owner,
                    'shape_part': key,
                    'occluded_samples': int(inside.sum()),
                    'applied': not blocked,
                    'reason': 'source_fill_hides_stroke' if not blocked else 'interleaving_compound_kept_unresolved',
                }
            )
            if not blocked:
                placements.setdefault(row['id'], []).append(owner)
        if part_placements and before:
            placements[row['id']] = {'before': sorted(set(before)), 'after': sorted(set(after))}
    return placements, audit
