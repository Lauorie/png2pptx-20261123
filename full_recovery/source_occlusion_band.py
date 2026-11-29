"""Test one band of source pixels beside placed text for the paint that covers it."""

from typing import Any, Dict
import numpy as np
from shapely.geometry import Point
from .scene_parts import json_part_id, surviving_scene  # noqa: F401  older modules import them from here


def occlude_band(
    *,
    after: Any,
    audit: Any,
    band_ink: Any,
    band_pixels: Any,
    before: Any,
    fill: Any,
    fills: Any,
    geom: Any,
    ink: Any,
    ink_distance: Any,
    key: Any,
    labelled: Any,
    opacity: Any,
    owner: Any,
    part_placements: Any,
    pixels: Any,
    placements: Any,
    points: Any,
    q: Any,
    radius: Any,
    rgb: Any,
    routes: Any,
    row: Any,
    scene: Dict[str, Any],
) -> None:
    """One pass of occlude_row: test one band of source pixels beside the text for the paint that covers it."""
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
            inside_face = np.array([probe.contains(Point(x, y)) for x, y in zip(xx.ravel(), yy.ravel())]).reshape(
                xx.shape
            )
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
                return
    # The normal search band must stay inside the opaque face. Its
    # own black border is not evidence of a shaft crossing its fill.
    core = geom.buffer(-radius)
    inside = np.array([core.contains(p) for p in points]) & ~labelled
    if inside.sum() < 3:
        return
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
        return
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
        return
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
        return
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
        return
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
