"""Fit one part: a compact filled shape, or a stroke measured from the source and classified by pattern."""

from typing import Any, Dict, List, Tuple
import numpy as np
from .geometry import closed
from . import lines
from .native_stroke_profiles import fit_profiles, profile_alpha, sample, side_backgrounds  # noqa: F401  older modules import them from here
from .native_stroke_pattern import classify_pattern  # noqa: F401  older modules import them from here


def fit_stroke_or_fill(
    *, compact: bool, excluded: Any, feedback: Any, key: str, self: Any, style: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fit a compact fill, or measure the stroke and classify its pattern; returns the measurement and the fitted style."""
    if compact:
        out, measurement = compact
    elif not style.get('stroke'):
        out = {**style, 'stroke': None, 'width_px': 0.0, 'dash': 'solid'}
        out.pop('dash_pattern_px', None)
        measurement = {'measured': False, 'role': 'no_separate_stroke', 'present': False}
    else:
        feat = self.features(key)
        width_keep = np.ones(len(feat['rgb']), bool) if feat else None
        pattern_rows = feat['pattern_rows'] if feat else None
        if feat and excluded is not None:
            # Visibility belongs to the target contour, not to the whole
            # +/-16px measurement corridor. A neighbouring face inside
            # that corridor must not erase an otherwise visible edge.
            width_keep = ~excluded(feat['profile_points'])
            hidden = excluded(feat['pattern_points'])
            pattern_rows = [{**r, 'corner': r['corner'] | hidden[r['indices']]} for r in feat['pattern_rows']]
        directions = [
            r['expected_stroke_width']
            for r in (feedback or [])
            if r.get('verdict') == 'revise'
            and 'stroke_width' in r.get('affected_fields', [])
            and r.get('expected_stroke_width') in ('increase', 'decrease')
        ]
        direction = directions[0] if directions and len(set(directions)) == 1 else None
        measurement = (
            fit_profiles(
                feat['rgb'][width_keep],
                feat['offsets'],
                feat['mask'][width_keep],
                feat['mask_known'][width_keep],
                lines.rgb(style['stroke']),
                scale=self.scale,
                review=bool(feedback),
                width_preference=direction,
            )
            if feat
            else {'measured': False}
        )
        if direction:
            measurement['source_observed_width_direction'] = direction
        # A fit can converge on neighbouring ink even when too few target
        # profiles survive. Convergence alone must not replace the width.
        usable = bool(measurement.get('measured') and measurement.get('width_reliable'))
        out = {
            **style,
            'width_px': (measurement.get('width_px') if usable else None) or style.get('width_px') or 1.0,
        }
        measurement['width_measurement_applied'] = usable
        if not usable:
            measurement['width_fallback_reason'] = 'insufficient_reliable_target_profiles'
        previous_width = style.get('width_px')
        if direction and previous_width:
            wrong = (
                out['width_px'] < previous_width - 0.01
                if direction == 'increase'
                else out['width_px'] > previous_width + 0.01
            )
            if wrong:
                measurement.update(
                    width_revision_applied=False,
                    width_revision_reason='no_supported_mode_in_requested_direction',
                    retained_width_px=previous_width,
                )
                out['width_px'] = previous_width
        if feat and measurement.get('measured'):
            pattern = classify_pattern(
                feat['pattern_rgb'],
                feat['pattern_offsets'],
                lines.rgb(measurement['source_colour']),
                pattern_rows,
                measurement.get('signed_geometry_offset_px', 0.0),
                out['width_px'],
                feat['pattern_mask'],
                feat['pattern_mask_known'],
            )
            if 'on_lengths' in pattern:
                sam_pattern = pattern.pop('sam_pattern_candidate', None)
                classified = lines.classify(
                    pattern.pop('on_lengths'),
                    pattern.pop('gap_lengths'),
                    pattern['coverage'],
                    pattern['coverage'],
                    out['width_px'],
                )
                if not classified.get('dash_reliable') and sam_pattern:
                    classified = {**sam_pattern, 'pattern_origin': 'sam_template_matched_to_source_rgb'}
                measurement.update(pattern, **classified)
            else:
                measurement.update(pattern)
            # Periodic pixels are not enough: a displaced contour crossing
            # text or a weak wrong-colour fringe can also look like dots.
            # Require a persistent localized stroke, with independent SAM
            # support or substantial colour-matched cross-sections.
            count = int(width_keep.sum())
            minimum = max(12, 0.05 * count if closed(self.table[key]) else 0)
            localized = bool(
                measurement.get('mask_width_samples', 0) > 0
                or measurement.get('width_reliable')
                and measurement.get('rgb_width_samples', 0) >= minimum
            )
            measurement.update(width_profile_count=count, pattern_stroke_localized=localized)
            if measurement.get('dash_reliable') and measurement.get('dash') != 'solid' and not localized:
                measurement.update(dash='unknown', dash_reliable=False, dash_reason='insufficient_localized_stroke')
            if measurement.get('dash_reliable'):
                out['dash'] = measurement['dash']
                out.pop('dash_pattern_px', None)
                if measurement.get('dash_pattern_px'):
                    out['dash_pattern_px'] = measurement['dash_pattern_px']
            else:
                corrections = [
                    row['expected_line_pattern']
                    for row in (feedback or [])
                    if row.get('verdict') == 'revise'
                    and 'line_pattern' in row.get('affected_fields', [])
                    and row.get('expected_line_pattern') in ('solid', 'dash', 'dot', 'dash_dot')
                ]
                if corrections and len(set(corrections)) == 1:
                    out['dash'] = corrections[0]
                    out.pop('dash_pattern_px', None)
                    measurement['pattern_origin'] = 'critic_category_with_unknown_numeric_pattern'
            if measurement.get('measurement_colour_calibrated'):
                out['stroke'] = measurement['source_colour']
        measurement['role'] = 'stroked_contour'
    return measurement, out


def gather_stroke_support(
    *,
    closest: Any,
    colour: Any,
    contrasts: Any,
    core_backgrounds: Any,
    core_positions: Any,
    cores: Any,
    excluded: Any,
    keys: List[str],
    self: Any,
    total: int,
) -> int:
    """Add up, part by part, the source pixels that support a stroke colour; returns the running total."""
    for key in keys:
        feat = self.features(key)
        if feat is None:
            continue
        rgb = feat['rgb']
        xy = feat['profile_coords']
        offsets = feat['offsets']
        central = abs(offsets) <= 5
        if excluded is not None:
            visible = ~np.asarray(excluded(feat['profile_points']), bool)
            rgb = rgb[visible]
            xy = xy[visible]
            if not len(rgb):
                continue
        local = rgb[:, central]
        sides = side_backgrounds(rgb, offsets, lines.rgb(colour))
        side0 = sides[:, 0]
        side1 = sides[:, 1]
        closest.extend(np.linalg.norm(local - lines.rgb(colour), axis=-1).min(axis=1).tolist())
        contrast = np.minimum(
            np.linalg.norm(local - side0[:, None], axis=-1), np.linalg.norm(local - side1[:, None], axis=-1)
        )
        indexes = np.argmax(contrast - 2 * abs(offsets[central])[None], axis=1)
        peak = contrast[np.arange(len(local)), indexes]
        good = peak > 40
        cores.extend(local[np.arange(len(local))[good], indexes[good]].tolist())
        core_positions.extend(xy[:, central][np.arange(len(local))[good], indexes[good]].tolist())
        core_backgrounds.extend(((side0 + side1) / 2)[good].tolist())
        contrasts.extend(peak[good].tolist())
        total += len(local)
    return total


def apply_visual_pattern(
    *, continuous: bool, feedback: Any, measurement: Dict[str, Any], out: Dict[str, Any], visual: List[str]
) -> None:
    """Let a unanimous visual reading of the line pattern override the measured one."""
    if out.get('stroke') and visual and len(set(visual)) == 1 and not continuous:
        category = visual[0]
        if out.get('dash') != category or category == 'solid':
            out.pop('dash_pattern_px', None)
        out['dash'] = category
        measurement.update(
            pattern_origin=(
                'glm_sam_rgb_visual_observation'
                if any(r.get('sam_visual_evidence') for r in (feedback or []))
                else 'critic_source_render_observation'
            ),
            numeric_pattern=measurement.get('dash', 'unknown'),
            visual_pattern=category,
        )
    elif continuous and visual and any(v != 'solid' for v in visual):
        measurement.update(
            pattern_origin='continuous_source_without_foreign_ink',
            numeric_pattern='solid',
            visual_pattern=visual[0],
        )
