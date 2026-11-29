"""Refine the outline of a frame against the source pixels."""

from typing import Any
import math
import numpy as np
from scipy.ndimage import map_coordinates


def best_edge_offset(*, along: Any, gray: Any, is_axis: Any, midpoint: Any, scale: Any, theta: Any) -> Any:
    """Search offsets and angles near one fitted edge for the position the source image supports best."""
    offsets = np.arange(-24 * scale, 24.01 * scale, 0.5 * scale)
    theta_grid = (
        [round(theta / (math.pi / 2)) * (math.pi / 2)] if is_axis else theta + np.radians(np.arange(-20, 20.01, 0.5))
    )
    best = None
    for angle in theta_grid:
        direction = np.array([math.cos(angle), math.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        xy = midpoint + along[:, None, None] * direction + offsets[None, :, None] * normal

        def sample(d: int) -> np.ndarray:
            q = xy + d * scale * normal
            return map_coordinates(gray, [q[:, :, 1], q[:, :, 0]], order=1, mode='constant', cval=255.0)

        contrast = np.maximum(0, np.minimum(sample(-3), sample(3)) - sample(0))
        values = np.minimum(contrast, 100).mean(axis=0)
        coverage_by_offset = (contrast > 12).mean(axis=0)
        quarters_by_offset = np.stack([chunk.mean(axis=0) for chunk in np.array_split(contrast > 12, 4)])
        eligible = coverage_by_offset >= 0.25
        if is_axis:
            eligible &= (
                ((quarters_by_offset >= 0.12).sum(axis=0) >= 2)
                & (quarters_by_offset[0] >= 0.12)
                & (quarters_by_offset[-1] >= 0.12)
            )
        else:
            eligible &= (quarters_by_offset >= 0.12).all(axis=0)
        if not eligible.any():
            continue
        k = int(np.where(eligible, values, -np.inf).argmax())
        good = contrast[:, k] > 12
        coverage = float(good.mean())
        quarters = [float(x.mean()) for x in np.array_split(good, 4)]
        distributed = (
            (sum(q >= 0.12 for q in quarters) >= 2 and quarters[0] >= 0.12 and quarters[-1] >= 0.12)
            if is_axis
            else min(quarters) >= 0.12
        )
        if coverage < 0.25 or not distributed:
            continue
        # Penalise negligible score differences, preserving the observed direction.
        score = float(values[k]) - 0.025 * abs(offsets[k] / scale) - 0.025 * abs(math.degrees(angle - theta))
        if best is None or score > best[0]:
            best = (score, normal, midpoint + offsets[k] * normal, coverage, quarters, float(angle))
    return best


def refine_outline(local, job, clean, evidence=None):
    """Fit source lines of an already observed polygonal callout, keeping topology.

    This cannot turn a rectangle into a callout. Two adjoining oblique pointer
    sides and four axis-aligned body sides must already have been observed.
    """
    from .adapter import bounds, union_bounds

    f = job['frame']
    crop = f['source_crop_half_open']
    size = f['actual_crop_input_size_px']
    scale = max(size[i] / (crop[i + 2] - crop[i]) for i in (0, 1))
    gray = np.asarray(clean.convert('RGB'), float).mean(axis=2)
    audits = []
    reference = None
    if evidence is not None and hasattr(evidence, 'geometry_support'):
        from ..sam_evidence import iou, local_box

        group = evidence.geometry_support(job['candidate'])
        if group and iou(group['representative']['bbox'], job['candidate']['bbox_2d']) >= 0.65:
            reference = local_box(group['representative']['bbox'], crop, size)
    protected = set((job.get('revision_context') or {}).get('preserved_ids', []))
    shared = {
        pid
        for part in local['parts']
        for pid in part.get('observed_point_ids', [])
        if sum(pid in other.get('observed_point_ids', []) for other in local['parts']) > 1
    }
    for part in local['parts']:
        cs = part.get('commands', [])
        if (
            part['id'] in protected
            or shared.intersection(part.get('observed_point_ids', []))
            or part['kind'] != 'path'
            or part['status'] != 'ok'
            or not cs
            or cs[-1][0] != 'Z'
            or any(c[0] not in ('M', 'L', 'Z') for c in cs)
        ):
            continue
        vertices = np.asarray([c[1:3] for c in cs if c[0] in ('M', 'L')], float)
        if np.linalg.norm(vertices[0] - vertices[-1]) < 1e-5:
            vertices = vertices[:-1]
        if not 6 <= len(vertices) <= 12:
            continue
        delta = np.roll(vertices, -1, axis=0) - vertices
        angles = np.arctan2(delta[:, 1], delta[:, 0])
        axis = np.abs(np.sin(2 * angles)) < 0.015
        oblique = np.flatnonzero(~axis)
        if len(oblique) != 2 or axis.sum() < 4 or (oblique[1] - oblique[0]) not in (1, len(vertices) - 1):
            continue
        lines = []
        measurements = []
        failed = False
        for a, b, theta, is_axis in zip(vertices, np.roll(vertices, -1, axis=0), angles, axis):
            length = np.linalg.norm(b - a)
            if length < 14 * scale:
                failed = True
                break
            midpoint = (a + b) / 2
            along = np.linspace(-0.37 * length, 0.37 * length, 120)
            if is_axis and reference is not None:
                normal_axis = 0 if abs(b[0] - a[0]) < abs(b[1] - a[1]) else 1
                choices = [reference[normal_axis], reference[normal_axis + 2]]
                target = min(choices, key=lambda v: abs(v - midpoint[normal_axis]))
                if abs(target - midpoint[normal_axis]) < 64 * scale:
                    midpoint[normal_axis] = target
            best = best_edge_offset(
                along=along, gray=gray, is_axis=is_axis, midpoint=midpoint, scale=scale, theta=theta
            )
            if best is None or best[0] < 12:
                measurements.append(
                    {
                        'failed_edge': len(lines),
                        'a': a.tolist(),
                        'b': b.tolist(),
                        'best_strength': None if best is None else best[0],
                    }
                )
                failed = True
                break
            score, normal, point, coverage, quarters, angle = best
            lines.append((normal, float(normal @ point)))
            measurements.append(
                {'coverage': coverage, 'quarter_coverage': quarters, 'angle_radians': angle, 'strength': score}
            )
        audit = {'part_id': part['id'], 'applied': False, 'sides': measurements}
        if failed:
            audits.append({**audit, 'reason': 'insufficient_distributed_source_support'})
            continue
        fitted = []
        for i in range(len(lines)):
            normals = np.asarray([lines[i - 1][0], lines[i][0]])
            if abs(np.linalg.det(normals)) < 0.15:
                failed = True
                break
            fitted.append(np.linalg.solve(normals, [lines[i - 1][1], lines[i][1]]))
        if failed:
            audits.append({**audit, 'reason': 'unstable_intersection'})
            continue
        fitted = np.asarray(fitted)
        from shapely.geometry import Polygon

        poly = Polygon(fitted)
        displacement = np.linalg.norm(fitted - vertices, axis=1)
        bound = max(32 * scale, min(64 * scale, 0.16 * np.ptp(vertices, axis=0).min()))
        if (
            not poly.is_valid
            or poly.area <= 0
            or displacement.max() > bound
            or np.any(fitted < 0)
            or np.any(fitted > np.asarray(size) - 1)
        ):
            audits.append({**audit, 'reason': 'bounded_topology_guard'})
            continue
        if displacement.max() < 0.35 * scale:
            continue
        part['commands'] = [['M', *fitted[0]], *[['L', *p] for p in fitted[1:]], ['Z']]
        part['bbox_2d'] = bounds(part['commands'])
        audit.update(
            applied=True,
            reason='same_topology_source_line_intersections',
            before_vertices=vertices.tolist(),
            after_vertices=fitted.tolist(),
            original_observation_preserved=True,
        )
        part['diagnostics']['outline_edge_refinement'] = audit
        audits.append(audit)
    local['bbox_2d'] = union_bounds(local['parts'])
    return audits
