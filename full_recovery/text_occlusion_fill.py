"""Decide where a label backing may be painted without erasing visible source strokes."""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from shapely.geometry import box
from .handoff import arrow_strokes
from .text_occlusion_geometry import (
    arrow_region,
    head_region,
    part_geometry,
    part_strokes,
    region,
)  # noqa: F401  older modules import them from here


def visible_padding_stroke(
    row: Dict[str, Any], source: np.ndarray, color: str, paths: List[Any], stroke: Optional[str], width: int
) -> bool:
    """Never erase source-visible continuation outside the observed glyph box."""
    if not stroke or 'bbox_2d' not in row:
        return False
    protected = region(row).difference(box(*row['bbox_2d']).buffer(1.0))
    if protected.is_empty:
        return False
    from .handoff import resample
    from shapely.geometry import Point

    q = resample(paths, 512)
    if len(q) < 2:
        return False
    use = np.array([protected.contains(Point(p)) for p in q])
    if use.sum() < 3:
        return False
    tangent = np.gradient(q, axis=0)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-8)
    offsets = np.arange(-max(1.0, min(3.0, width)), max(1.0, min(3.0, width)) + 0.25, 0.5)
    xy = np.rint(q[:, None] + normal[:, None] * offsets[None, :, None]).astype(int)
    xy[:, :, 0] = np.clip(xy[:, :, 0], 0, source.shape[1] - 1)
    xy[:, :, 1] = np.clip(xy[:, :, 1], 0, source.shape[0] - 1)
    pixels = source[xy[:, :, 1], xy[:, :, 0]].astype(float)
    pigment = np.array([int(stroke[i : i + 2], 16) for i in (1, 3, 5)])
    fill = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    ink = np.linalg.norm(pixels - pigment, axis=2)
    back = np.linalg.norm(pixels - fill, axis=2)
    visible = np.any((ink < 60) & (ink + 12 < back), axis=1) & use
    # Three adjacent source-supported samples, not one crossing pixel.
    return bool(np.any(visible[:-2] & visible[1:-1] & visible[2:]))


def visible_source_stroke(
    row: Dict[str, Any],
    source: np.ndarray,
    color: str,
    paths: List[Any],
    stroke: Optional[str],
    width: int,
    glyph_pixels: Optional[np.ndarray] = None,
) -> bool:
    """An approved backing cannot erase an independently visible source stroke.

    A native glyph mask explains text ink only inside this occurrence's source
    box. Evidence needs a continuous run in physical source pixels, so repeated
    resampling of one crossing pixel cannot become an occlusion constraint.
    """
    if not stroke or not paths:
        return False
    import cv2
    from shapely.geometry import Point

    pigment = np.array([int(stroke[i : i + 2], 16) for i in (1, 3, 5)])
    fill = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    glyph_mask = None
    if glyph_pixels is not None and row.get('bbox_2d'):
        if glyph_pixels.shape != source.shape:
            raise ValueError('Glyph and source evidence grids differ')
        glyph_mask = np.zeros(source.shape[:2], dtype='uint8')
        x0, y0, x1, y1 = map(int, row['bbox_2d'])
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(source.shape[1], x1 + 1), min(source.shape[0], y1 + 1)
        if x1 > x0 and y1 > y0:
            glyph_mask[y0:y1, x0:x1] = np.max(255 - glyph_pixels[y0:y1, x0:x1].astype(float), axis=2) > 30
        glyph_mask = cv2.dilate(glyph_mask, np.ones((3, 3), 'uint8'))
    mask = region(row)
    for path in paths:
        points = np.asarray(path, float)
        if len(points) < 2:
            continue
        pieces = []
        for a, b in zip(points[:-1], points[1:]):
            count = max(2, int(np.ceil(np.linalg.norm(b - a))) + 1)
            pieces.append(a + np.linspace(0, 1, count, endpoint=False)[:, None] * (b - a))
        q = np.vstack(pieces)
        tangent = np.gradient(q, axis=0)
        normal = np.c_[-tangent[:, 1], tangent[:, 0]] / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-8)
        radius = max(1.0, min(3.0, width / 2 + 1.0))
        xy = np.rint(q[:, None] + normal[:, None] * np.arange(-radius, radius + 0.25, 0.5)[None, :, None]).astype(int)
        valid = (
            (xy[:, :, 0] >= 0) & (xy[:, :, 0] < source.shape[1]) & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < source.shape[0])
        )
        xy[:, :, 0] = np.clip(xy[:, :, 0], 0, source.shape[1] - 1)
        xy[:, :, 1] = np.clip(xy[:, :, 1], 0, source.shape[0] - 1)
        pixels = source[xy[:, :, 1], xy[:, :, 0]].astype(float)
        ink = np.linalg.norm(pixels - pigment, axis=2)
        back = np.linalg.norm(pixels - fill, axis=2)
        supported = valid & (ink < 60) & (ink + 12 < back)
        if glyph_mask is not None:
            supported &= glyph_mask[xy[:, :, 1], xy[:, :, 0]] == 0
        inside = np.array([mask.contains(Point(p)) for p in q])
        visible = inside & supported.any(1)
        changes = np.diff(np.r_[False, visible, False].astype(int))
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if b - a >= 3 and np.linalg.norm(np.diff(q[a:b], axis=0), axis=1).sum() >= max(3.0, 2 * radius + width):
                return True
    return False


def safe_fill(
    row: Dict[str, Any],
    approved: List[Any],
    color: str,
    scene: Dict[str, Any],
    styles: Dict[str, Any],
    arrows: List[Any],
    rows: List[Any],
    images: Sequence[Any] = (),
    *,
    approved_arrows: Sequence[Any] = (),
    source_pixels: Optional[np.ndarray] = None,
    glyph_pixels: Optional[np.ndarray] = None,
) -> Optional[str]:
    mask = region(row)
    for arrow in arrows:
        if mask.intersects(arrow_region(arrow)):
            if arrow['id'] not in approved_arrows or arrow.get('kind') == 'block_arrow':
                return 'protected_arrow:' + arrow['id']
            if mask.intersects(head_region(arrow)):
                return 'protected_arrow_head:' + arrow['id']
            if arrow.get('style', {}).get('state') == 'geometry_preview':
                # Default gray preview paint cannot prove source invisibility.
                # Keep glyphs transparent until import establishes real paint.
                return 'unresolved_arrow_source_paint:' + arrow['id']
            if source_pixels is not None and visible_padding_stroke(
                row,
                source_pixels,
                color,
                arrow_strokes(arrow),
                arrow.get('style', {}).get('color'),
                arrow.get('style', {}).get('width_px') or 1.0,
            ):
                return 'source_visible_arrow_in_text_padding:' + arrow['id']
            if source_pixels is not None and visible_source_stroke(
                row,
                source_pixels,
                color,
                arrow_strokes(arrow),
                arrow.get('style', {}).get('color'),
                arrow.get('style', {}).get('width_px') or 1.0,
                glyph_pixels,
            ):
                return 'source_visible_arrow_under_text_backing:' + arrow['id']
    for other in rows:
        if (
            not row.get('background_box_px')
            and other['id'] != row['id']
            and mask.intersection(region(other)).area > 0.5
        ):
            return 'protected_other_text:' + other['id']
    for image in images:
        if mask.intersection(box(*image['bbox_2d'])).area > 0.5:
            return 'protected_image:' + image.get('id', image.get('name', 'image'))
    for key, part in scene['parts'].items():
        if part.get('status') != 'ok':
            continue
        line, poly = part_geometry(part)
        style = styles.get(key, {})
        if (
            key not in approved
            and style.get('stroke')
            and mask.intersects(line.buffer((style.get('width_px') or 1) / 2 + 0.5))
        ):
            return 'protected_shape_stroke:' + key
        if (
            key in approved
            and source_pixels is not None
            and visible_padding_stroke(
                row, source_pixels, color, part_strokes(part), style.get('stroke'), style.get('width_px') or 1.0
            )
        ):
            return 'source_visible_border_in_text_padding:' + key
        if (
            key in approved
            and source_pixels is not None
            and visible_source_stroke(
                row,
                source_pixels,
                color,
                part_strokes(part),
                style.get('stroke'),
                style.get('width_px') or 1.0,
                glyph_pixels,
            )
        ):
            return 'source_visible_shape_under_text_backing:' + key
        # Filling a differently coloured/transparent face would change its
        # appearance even when no boundary is crossed.
        fill = style.get('fill')
        if poly is not None and fill and mask.intersection(poly).area > 0.5:
            if not isinstance(fill, str) or fill.upper() != color.upper() or style.get('fill_opacity', 1) < 1:
                return 'protected_shape_fill:' + key
    return None
