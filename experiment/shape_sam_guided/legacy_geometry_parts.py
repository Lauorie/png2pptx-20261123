"""Colour, style, primitive commands, fit checks and transport used by legacy_geometry."""

from __future__ import annotations
import math
import re
import numpy as np
from shape_integration.fitting.paths import box_commands, ellipse_commands


def color(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', value):
        raise ValueError('Colors must be #RRGGBB or null')
    return value.upper()


def style(raw):
    fill = raw.get('fill')
    if isinstance(fill, dict):
        angle = float(fill['angle_deg'])
        start, end = color(fill['start_color']), color(fill['end_color'])
        if not math.isfinite(angle) or start is None or end is None:
            raise ValueError('A gradient needs two colors and a finite angle')
        fill = {'start_color': start, 'end_color': end, 'angle_deg': angle % 360}
    else:
        fill = color(fill)
    width = float(raw.get('width_px', 1.0))
    if not math.isfinite(width) or not 0 <= width <= 30:
        raise ValueError('Invalid stroke width')
    if raw.get('stroke') is not None and width == 0:
        raise ValueError('A visible stroke requires positive width')
    dash = raw.get('dash', 'solid')
    if dash not in {'solid', 'dash', 'dot', 'dash_dot'}:
        raise ValueError('Invalid stroke dash')
    return {'fill': fill, 'stroke': color(raw.get('stroke')), 'width_px': width, 'dash': dash}


def primitive_commands(parameters):
    if parameters['kind'] == 'ellipse':
        angle = parameters['angle_radians']
        u = [math.cos(angle) * parameters['width'] / 2, math.sin(angle) * parameters['width'] / 2]
        v = [-math.sin(angle) * parameters['height'] / 2, math.cos(angle) * parameters['height'] / 2]
        return ellipse_commands(parameters['center'], u, v)
    return box_commands(
        [*parameters['center'], parameters['width'], parameters['height'], parameters['angle_radians']],
        parameters.get('radius', 0),
    )


def validate_fit_support(parameters, points):
    """Convergence is insufficient when a primitive leaves its observed support."""
    points = np.asarray(points, dtype=float)
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = hi - lo
    diagonal = max(1.0, float(np.linalg.norm(span)))
    center = np.asarray(parameters['center'])
    margin = np.maximum(2.0, span * 0.2)
    if (
        np.any(center < lo - margin)
        or np.any(center > hi + margin)
        or max(parameters['width'], parameters['height']) > 1.6 * diagonal
    ):
        raise ValueError(
            'Primitive fit escapes the observed contour. Reobserve outer boundary points; do not include the center or interior points.'
        )
    diagnostic = parameters.get('point_fit_diagnostics', {})
    rms = diagnostic.get('rms_px', parameters.get('mask_fit_rms_px'))
    if rms is not None and rms > max(2.0, diagonal * 0.05):
        raise ValueError(
            f'Contour fit residual is too large ({rms:.2f}px). Reobserve the complete outer boundary or use a path for a non-primitive shape.'
        )
    parameters['support_check'] = {
        'observed_bbox': [*lo.tolist(), *hi.tolist()],
        'rms_px': rms,
        'diagonal_px': diagonal,
    }


def fit_cuboid(vertices, projection):
    """Fit x=o+a*u+b*v+c*d for an affine cuboid; retain observations if unsupported."""
    if projection != 'affine':
        return vertices, {'applied': False, 'reason': 'perspective or unspecified projection'}
    names = [key for key in vertices if re.fullmatch('[01]{3}', key)]
    if len(names) < 4:
        return vertices, {'applied': False, 'reason': 'fewer than four labeled cuboid vertices'}
    design = np.asarray([[1, *map(int, key)] for key in names], dtype=float)
    if np.linalg.matrix_rank(design) < 4:
        return vertices, {'applied': False, 'reason': 'projected basis is underdetermined'}
    observed = np.asarray([vertices[key] for key in names], dtype=float)
    basis, *_ = np.linalg.lstsq(design, observed, rcond=None)
    fitted = design @ basis
    rms = float(np.sqrt(np.mean(np.sum((observed - fitted) ** 2, axis=1))))
    limit = max(2.0, 0.015 * float(np.linalg.norm(np.ptp(observed, axis=0))))
    if rms > limit:
        return vertices, {'applied': False, 'reason': 'observations violate affine projection', 'rms_px': rms}
    out = dict(vertices)
    out.update({key: point.tolist() for key, point in zip(names, fitted)})
    return out, {'applied': True, 'basis_origin_u_v_d': basis.tolist(), 'rms_px': rms}


def transport(commands, parameters, frame):
    x0, y0, x1, y1 = frame['box']
    width, height = frame['size']
    sx, sy = (x1 - x0) / width, (y1 - y0) / height
    offset = np.asarray([x0 + (sx - 1) / 2, y0 + (sy - 1) / 2])
    out = [
        [
            command[0],
            *[float(value * (sx if i % 2 else sy) + offset[(i - 1) % 2]) for i, value in enumerate(command[1:], 1)],
        ]
        for command in commands
    ]
    native = None
    if parameters:
        angle = parameters['angle_radians']
        axes = np.diag([sx, sy]) @ np.asarray([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        axes = axes @ np.diag([parameters['width'], parameters['height']])
        center = np.asarray(parameters['center']) * [sx, sy] + offset
        if parameters['kind'] == 'ellipse':
            rotation, lengths, _ = np.linalg.svd(axes)
            native = dict(
                center=center.tolist(),
                width=float(lengths[0]),
                height=float(lengths[1]),
                angle_radians=math.atan2(rotation[1, 0], rotation[0, 0]),
            )
        elif abs(float(axes[:, 0] @ axes[:, 1])) < 1e-9 * np.prod(np.linalg.norm(axes, axis=0)):
            if parameters['kind'] != 'rounded_rectangle' or math.isclose(sx, sy, rel_tol=1e-9):
                lengths = np.linalg.norm(axes, axis=0)
                native = dict(
                    center=center.tolist(),
                    width=float(lengths[0]),
                    height=float(lengths[1]),
                    angle_radians=math.atan2(axes[1, 0], axes[0, 0]),
                    radius=parameters.get('radius', 0) * sx,
                )
    return out, native
