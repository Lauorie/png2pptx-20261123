"""Measure a stroke from the pixels across it: the paint on either side, the alpha profile, the fitted width and colour."""

from typing import Any, Tuple
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize_scalar
from . import lines


def sample(array: np.ndarray, xy: np.ndarray, order: int = 1) -> np.ndarray:
    xy = np.asarray(xy)
    if array.ndim == 2:
        return map_coordinates(array, [xy[..., 1], xy[..., 0]], order=order, mode='nearest')
    return np.stack(
        [map_coordinates(array[..., c], [xy[..., 1], xy[..., 0]], order=order, mode='nearest') for c in range(3)],
        axis=-1,
    )


def side_backgrounds(rgb: np.ndarray, offsets: np.ndarray, stroke: np.ndarray) -> np.ndarray:
    """Estimate each background over source-pixel lengths, not sample counts.

    At native SAM resolution four samples cover less than half a source
    pixel. A neighboring thin line can fill that entire probe. A four-pixel
    side window keeps the background median independent of sampling density.
    """
    offsets = np.asarray(offsets, float)
    span = min(4.0, float(offsets[-1] - offsets[0]) / 4)
    broad = np.stack(
        [
            np.median(rgb[:, offsets <= offsets[0] + span], axis=1),
            np.median(rgb[:, offsets >= offsets[-1] - span], axis=1),
        ],
        axis=1,
    )
    edge = np.stack([np.median(rgb[:, :4], axis=1), np.median(rgb[:, -4:], axis=1)], axis=1)
    # A broad foreground can fill most of the side window. Its stroke colour
    # is not background; retain the contrasting far edge when it is observed.
    use_edge = (np.linalg.norm(broad - stroke, axis=-1) < 25.0) & (np.linalg.norm(edge - stroke, axis=-1) > 25.0)
    result = np.where(use_edge[..., None], edge, broad)
    # A nearby enclosing frame can put BOTH far probes beyond its fill. Then
    # the inner stroke, intervening grey fill and outer stroke form one alpha
    # band. Prefer a stable local background only when an independently darker
    # central stroke separates it from the target, never the stroke's own core.
    central = rgb[:, abs(offsets) <= 2.0]
    if not central.shape[1]:
        return result
    distances = np.linalg.norm(central - stroke, axis=-1)
    core = central[np.arange(len(rgb)), np.argmin(distances, axis=1)]
    for side, sign in enumerate((-1, 1)):
        band = (offsets * sign >= 3.0) & (offsets * sign <= 6.0)
        if band.sum() < 4:
            continue
        values = rgb[:, band]
        local = np.median(values, axis=1)
        spread = np.quantile(np.linalg.norm(values - local[:, None], axis=-1), 0.9, axis=1)
        old = result[:, side]
        ray = stroke - old
        projection = ((local - old) * ray).sum(-1) / np.maximum((ray * ray).sum(-1), 1.0)
        use = (spread < 8) & (np.linalg.norm(local - old, axis=-1) > 20) & (projection > 0) & (projection < 0.8)
        use &= (np.linalg.norm(core - local, axis=-1) > 25) & (
            np.linalg.norm(core - stroke, axis=-1) + 25 < np.linalg.norm(local - stroke, axis=-1)
        )
        result[:, side] = np.where(use[:, None], local, old)
    return result


def profile_alpha(rgb: np.ndarray, offsets: np.ndarray, stroke: np.ndarray) -> Tuple[Any, ...]:
    """Colour-conditioned alpha; off-colour shadow/text is unknown foreground."""
    rgb = np.asarray(rgb, np.float32)
    sides = side_backgrounds(rgb, offsets, stroke)
    bg = np.where((offsets <= 0)[None, :, None], sides[:, :1], sides[:, 1:])
    delta = np.asarray(stroke, np.float32) - bg
    den = np.maximum((delta * delta).sum(-1), 1.0)
    raw = ((rgb - bg) * delta).sum(-1) / den
    # A darker crossing on the same colour ray is not an empty dash gap.
    residual = np.linalg.norm(rgb - (bg + np.maximum(raw, 0)[..., None] * delta), axis=-1)
    # A raster border pixel may mix stroke AND both side backgrounds. A hard
    # background switch at the fitted path creates a false hole when geometry
    # is fractionally offset. Project onto the two-background colour triangle.
    left = sides[:, 0]
    right = sides[:, 1]
    u = np.asarray(stroke, np.float32) - left
    v = right - left
    uu = (u * u).sum(-1)
    vv = (v * v).sum(-1)
    uv = (u * v).sum(-1)
    det = uu * vv - uv * uv
    eligible = (vv > 25**2) & (det > 0.005 * np.maximum(uu * vv, 1))
    if eligible.any():
        for background in (left, right):
            direction = np.asarray(stroke, np.float32) - background
            t = np.maximum(
                ((rgb - background[:, None]) * direction[:, None]).sum(-1)
                / np.maximum((direction * direction).sum(-1)[:, None], 1),
                0,
            )
            error = np.linalg.norm(rgb - background[:, None] - t[..., None] * direction[:, None], axis=-1)
            use = eligible[:, None] & (error < residual)
            raw = np.where(use, t, raw)
            residual = np.minimum(residual, np.where(eligible[:, None], error, np.inf))
        z = rgb - left[:, None]
        zu = (z * u[:, None]).sum(-1)
        zv = (z * v[:, None]).sum(-1)
        a = (zu * vv[:, None] - zv * uv[:, None]) / np.maximum(det[:, None], 1)
        b = (zv * uu[:, None] - zu * uv[:, None]) / np.maximum(det[:, None], 1)
        error = np.linalg.norm(z - a[..., None] * u[:, None] - b[..., None] * v[:, None], axis=-1)
        use = eligible[:, None] & (a >= 0) & (b >= 0) & (a + b <= 1) & (error < residual)
        raw = np.where(use, a, raw)
        residual = np.where(use, error, residual)
        # Background-only mixtures must not become a fictitious border.
        t = np.clip(zv / np.maximum(vv[:, None], 1), 0, 1)
        error = np.linalg.norm(z - t[..., None] * v[:, None], axis=-1)
        use = eligible[:, None] & (error < residual)
        raw = np.where(use, 0, raw)
        residual = np.where(use, error, residual)
    valid = residual < 28.0
    alpha = np.clip(raw, 0.0, 1.0)
    alpha[~valid] = 0.0
    return alpha, valid, sides


def select_by_modal_width(
    *, centres: Any, mask: Any, mask_known: Any, offsets: Any, rows: Any, step: Any, width_preference: Any, widths: Any
) -> np.ndarray:
    """Select the profiles whose width lies near the most common width."""
    bins = np.rint(widths / 0.2).astype(int)
    counts = np.bincount(bins)
    mode = float(np.argmax(counts) * 0.2)
    # A cast shadow affects only part of a closed boundary. Prefer a narrower
    # persistent core only when it is a competing mode with substantial support.
    modes = []
    for value in np.flatnonzero(counts):
        centre = value * 0.2
        mass = np.abs(widths - centre) <= max(0.3, 0.2 * centre)
        if mass.sum() >= max(8, 0.25 * len(widths)):
            modes.append((centre, int(mass.sum())))
    if modes:
        narrow = min(modes)[0]
        if width_preference == 'increase':
            mode = max(modes)[0]
        elif width_preference == 'decrease':
            mode = narrow
        elif mode > 1.5 * max(narrow, 0.1):
            mode = narrow
        # Resolve competing RGB modes against independent, finite SAM bands.
        # A filled silhouette touching the profile boundary is not a band.
        mask_modes = []
        for j, i in enumerate(rows):
            if not mask_known[i]:
                continue
            spans = [
                (a, b)
                for a, b in lines.runs(mask[i] > 0.5)
                if a > 0 and b < len(offsets) and abs((offsets[a] + offsets[b - 1]) / 2 - centres[j]) <= 1.5
            ]
            if spans:
                a, b = min(spans, key=lambda ab: abs((offsets[ab[0]] + offsets[ab[1] - 1]) / 2 - centres[j]))
                mask_modes.append((b - a) * step)
        if len(mask_modes) >= 12:
            mw = float(np.median(mask_modes))
            agreeing = [value for value, mass in modes if abs(value - mw) <= max(0.75, 0.35 * mw)]
            # The critic already inspected CLEAN and the actual render. A
            # wider SAM band must not undo its explicit narrower-mode choice.
            if width_preference == 'decrease':
                agreeing = [v for v in agreeing if v <= mode + 1e-9]
            elif width_preference == 'increase':
                agreeing = [v for v in agreeing if v >= mode - 1e-9]
            if agreeing and np.median(abs(np.asarray(mask_modes) - mw)) <= max(0.3, 0.25 * mw):
                mode = min(agreeing, key=lambda value: abs(value - mw))
    selected = np.abs(widths - mode) <= max(0.3, 0.25 * mode)
    if selected.sum() < 4:
        selected = np.ones(len(widths), bool)
    return selected


def calibrate_stroke(*, offsets: Any, requested_stroke: Any, rgb: Any, stroke: Any) -> Tuple[Any, Any]:
    """Calibrate the stroke colour against the backgrounds measured on both sides."""
    sides = side_backgrounds(rgb, offsets, requested_stroke)
    side_left = sides[:, 0]
    side_right = sides[:, 1]
    backgrounds = (side_left + side_right) / 2
    direction = requested_stroke - backgrounds
    den = np.maximum((direction * direction).sum(-1), 1.0)
    projection = ((rgb - backgrounds[:, None]) * direction[:, None]).sum(-1) / den[:, None]
    residual = np.linalg.norm(
        rgb - backgrounds[:, None] - np.maximum(projection, 0)[..., None] * direction[:, None], axis=-1
    )
    # A side background can lie beyond a pale requested colour when the two
    # sides differ. It is not an opaque stroke core: require contrast against
    # BOTH backgrounds before using a pixel to recalibrate the pigment.
    core_contrast = np.minimum(
        np.linalg.norm(rgb - side_left[:, None], axis=-1), np.linalg.norm(rgb - side_right[:, None], axis=-1)
    )
    plausible = (
        (abs(offsets)[None] <= 5) & (residual < np.maximum(8.0, 0.08 * np.sqrt(den))[:, None]) & (core_contrast > 25.0)
    )
    score = np.where(plausible, projection - 0.015 * abs(offsets)[None], -1e6)
    indexes = np.argmax(score, axis=1)
    peak_projection = projection[np.arange(len(rgb)), indexes]
    enough = score.max(axis=1) > 0.5
    calibrated = False
    if enough.sum() >= 12 and np.median(peak_projection[enough]) > 1.15:
        cores = rgb[np.arange(len(rgb))[enough], indexes[enough]]
        observed = np.median(cores, axis=0)
        if (
            np.linalg.norm(observed - requested_stroke) > 25
            and np.median(np.linalg.norm(cores - observed, axis=-1)) < 30
        ):
            stroke = observed
            calibrated = True
    return calibrated, stroke


def fit_profiles(rgb, offsets, mask, mask_known, stroke, scale=10.5, review=False, width_preference=None):
    """Robust native-crop fit with separate RGB and SAM residuals."""
    offsets = np.asarray(offsets, float)
    step = float(offsets[1] - offsets[0])
    requested_stroke = np.asarray(stroke, np.float32)
    calibrated, stroke = calibrate_stroke(offsets=offsets, requested_stroke=requested_stroke, rgb=rgb, stroke=stroke)
    alpha, valid, _ = profile_alpha(rgb, offsets, stroke)
    widths, centres, rows, peaks = [], [], [], []
    for i, a in enumerate(alpha):
        candidates = []
        for left, right in lines.runs((a > 0.25) & valid[i]):
            centre = (offsets[left] + offsets[right - 1]) / 2
            if left > 0 and right < len(offsets) and abs(centre) <= 5.0:
                candidates.append((abs(centre) - 2 * float(a[left:right].max()), left, right))
        if not candidates:
            continue
        _, left, right = min(candidates)
        while left > 0 and a[left - 1] > 0.04 and valid[i, left - 1]:
            left -= 1
        while right < len(a) and a[right] > 0.04 and valid[i, right]:
            right += 1
        if left == 0 or right == len(a):
            continue
        width = float(a[left:right].sum() * step)
        if width <= 0.05:
            continue
        centres.append(float(np.sum(offsets[left:right] * a[left:right]) / max(a[left:right].sum(), 1e-6)))
        widths.append(width)
        rows.append(i)
        peaks.append(float(a[left:right].max()))
    if len(rows) < 4:
        return {'measured': False, 'reason': 'insufficient_colour_matched_stroke', 'samples': len(rows)}
    widths = np.asarray(widths)
    centres = np.asarray(centres)
    peaks = np.asarray(peaks)
    rows = np.asarray(rows)
    # A weak antialias fragment is not a second physical border-width mode.
    # Relative strength preserves genuinely faint/subpixel strokes when the
    # entire boundary is faint, while preferring complete observed profiles.
    strong = peaks >= 0.7 * np.quantile(peaks, 0.9)
    weak_profiles = int((~strong).sum())
    if strong.sum() >= max(8, 0.25 * len(rows)):
        widths = widths[strong]
        centres = centres[strong]
        rows = rows[strong]
    selected = select_by_modal_width(
        centres=centres,
        mask=mask,
        mask_known=mask_known,
        offsets=offsets,
        rows=rows,
        step=step,
        width_preference=width_preference,
        widths=widths,
    )
    keep = np.flatnonzero(selected)
    rgb_width = float(np.median(widths[selected]))
    aligned = np.asarray([np.interp(offsets + centres[j], offsets, alpha[rows[j]], left=0, right=0) for j in keep])
    observed_rgb = np.median(aligned, axis=0)
    observed_mask, mask_widths = [], []
    for j in keep:
        i = rows[j]
        if not mask_known[i]:
            continue
        m = mask[i] > 0.5
        components = [
            (a, b)
            for a, b in lines.runs(m)
            if a > 0 and b < len(offsets) and abs((offsets[a] + offsets[b - 1]) / 2 - centres[j]) <= max(1.5, rgb_width)
        ]
        if not components:
            continue  # A silhouette covering one whole side is not a line-width observation.
        a, b = min(components, key=lambda ab: abs((offsets[ab[0]] + offsets[ab[1] - 1]) / 2 - centres[j]))
        mw = float((b - a) * step)
        if abs(mw - rgb_width) > max(0.75, 0.5 * rgb_width):
            continue  # A filled body or a merged neighbouring stroke has a different role.
        selected_mask = np.zeros_like(m, dtype=float)
        selected_mask[a:b] = 1.0
        mask_centre = (offsets[a] + offsets[b - 1]) / 2
        observed_mask.append(np.interp(offsets + mask_centre, offsets, selected_mask, left=0, right=0))
        mask_widths.append(mw)
    target_mask = np.median(observed_mask, axis=0) if observed_mask else None
    mask_weight = 0.5 if len(observed_mask) >= 4 else 0.0

    def loss(width, return_parts=False):
        # CLEAN is a raster image, with an original-pixel antialias transition.
        pred_rgb = np.clip(width / 2 + 0.5 - np.abs(offsets), 0, 1)
        rgb_loss = float(np.mean(np.minimum(abs(pred_rgb - observed_rgb), 0.3)))
        mask_loss = 0.0
        if target_mask is not None:
            x = np.clip((width / 2 - abs(offsets)) * scale / 0.65, -60, 60)
            pred_mask = 1 / (1 + np.exp(-x))
            mask_loss = float(np.mean(abs(pred_mask - target_mask)))
        total = (1 - mask_weight) * rgb_loss + mask_weight * mask_loss
        return (total, rgb_loss, mask_loss) if return_parts else total

    lower, upper = max(0.08, rgb_width * 0.55), min(16.0, max(rgb_width * 1.55, rgb_width + 0.6))
    if rgb_width > 16.0 or lower >= upper:
        # A broad face/crossing can fill almost the entire sampling corridor.
        # It is outside this line template's supported range, not a width to
        # force to the upper limit. Preserve the semantic width and let the
        # existing source/render critic review the visible stroke.
        return {
            'measured': False,
            'present': True,
            'width_reliable': False,
            'reason': 'observed_profile_outside_supported_width_range',
            'rgb_width_px': round(rgb_width, 4),
            'fit_bounds_px': [lower, upper],
            'supported_width_range_px': [0.08, 16.0],
        }
    fit = minimize_scalar(loss, bounds=(lower, upper), method='bounded', options={'xatol': 0.0005})
    width = float(fit.x)
    total, rgb_loss, mask_loss = loss(width, True)
    spread = float(np.median(abs(widths[selected] - rgb_width)))
    weak_displaced = (
        selected.sum() < 0.35 * len(rgb)
        and np.median(peaks) < 0.5
        and float(np.median(abs(centres[selected]))) > max(2.0, 2 * width)
    )
    return {
        'measured': True,
        'present': True,
        'width_px': round(width, 4),
        'source_colour': lines.hexcolor(stroke),
        'rgb_width_px': round(rgb_width, 4),
        'requested_stroke_colour': lines.hexcolor(requested_stroke),
        'measurement_colour_calibrated': calibrated,
        'native_mask_width_px': round(float(np.median(mask_widths)) * scale, 3) if mask_widths else None,
        'mask_width_source_px': round(float(np.median(mask_widths)), 4) if mask_widths else None,
        'native_to_source_scale': scale,
        'mask_width_samples': len(mask_widths),
        'rgb_width_samples': int(selected.sum()),
        'geometry_offset_px': round(float(np.median(abs(centres[selected]))), 4),
        'signed_geometry_offset_px': round(float(np.median(centres[selected])), 4),
        'width_mad_px': round(spread, 4),
        'width_reliable': bool(
            not weak_displaced and selected.sum() >= max(12, 0.05 * len(rgb)) and spread < max(0.3, width * 0.3)
        ),
        'width_reliability_reasons': ['weak_or_displaced_colour_fragments'] if weak_displaced else [],
        'profile_width_quantiles': [round(float(v), 3) for v in np.quantile(widths, [0.1, 0.25, 0.5, 0.75, 0.9])],
        'selected_mode_fraction': round(float(selected.mean()), 3),
        'weak_antialias_profiles': weak_profiles,
        'loss': round(total, 7),
        'rgb_loss': round(rgb_loss, 7),
        'mask_loss': round(mask_loss, 7),
        'mask_loss_weight': mask_weight,
        'critic_refit': bool(review),
    }
