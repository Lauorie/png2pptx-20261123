"""Fit fixed-geometry stroke templates in native upsampled SAM crops.

SAM supplies observed foreground cross-sections, rather than a yes/no profile
veto. CLEAN pixels, conditioned on the selected stroke colour, separate the
stroke from fill and shadow. All returned lengths are original-image pixels.
"""

from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from ..common import read, save, sha, digest
from ..fitting.paths import sample_commands
from .geometry import bounds, closed, subpaths, footprint
from . import lines
from .code_family import family_sha
from .native_stroke_profiles import fit_profiles, sample  # noqa: F401  older modules import them from here
from .native_stroke_pattern import classify_pattern  # noqa: F401  older modules import them from here
from .native_stroke_fit import fit_stroke_or_fill  # noqa: F401  older modules import them from here
from .native_stroke_fit import gather_stroke_support  # noqa: F401  older modules import them from here
from .native_stroke_fit import apply_visual_pattern  # noqa: F401  older modules import them from here

PROTOCOL = 'native_sam_rgb_template.27'


class NativeFitter:
    def __init__(self, source, table, evidence_root, case_id, folder):
        self.source = Path(source)
        self.image = Image.open(source).convert('RGB')
        self.source_rgb = np.asarray(self.image, np.float32)
        self.table = table
        self.folder = Path(folder) / 'native_fits'
        path = Path(evidence_root) / case_id / 'line_evidence.json' if evidence_root else None
        if path is not None and not path.is_file():
            raise ValueError('Requested SAM evidence is missing: ' + str(path))
        self.evidence = read(path) if path and path.exists() else {'parts': {}, 'size': 1008}
        if path is not None and self.evidence.get('case') != case_id:
            raise ValueError('SAM evidence case does not match the geometry')
        self.scale = self.evidence['size'] / self.evidence.get('config', {}).get('side', 96)
        self.identity = {
            'source': sha(source),
            'evidence': sha(path) if path and path.exists() else None,
            'protocol': PROTOCOL,
            'code': family_sha(Path(__file__).parent, 'native_stroke'),
        }

    @lru_cache(maxsize=6)
    def tile_rgb(self, directory):
        with Image.open(Path(directory) / 'tile.png') as im:
            return np.asarray(im.convert('RGB'), np.float32)

    @lru_cache(maxsize=12)
    def tile_mask(self, path):
        with Image.open(path) as im:
            return np.asarray(im.convert('L'), np.float32) / 255.0

    def read_pixels(self, key, xy, masks=False):
        xy = np.asarray(xy)
        shape = xy.shape[:-1]
        q = xy.reshape(-1, 2)
        values = sample(self.source_rgb, q)
        ownership = np.zeros(len(q), np.float32)
        known = np.zeros(len(q), bool)
        tiles = self.evidence['parts'].get(key, {}).get('tiles', [])
        # The closest crop centre owns a sample; do not blend masks across parts.
        best = np.full(len(q), np.inf)
        mask_best = np.full(len(q), np.inf)
        for tile in tiles:
            x0, y0, side = tile['box']
            centre = np.array([x0 + side / 2, y0 + side / 2])
            distance = np.sum((q - centre) ** 2, axis=1)
            use = (q[:, 0] >= x0) & (q[:, 0] < x0 + side) & (q[:, 1] >= y0) & (q[:, 1] < y0 + side) & (distance < best)
            scale = self.evidence['size'] / side
            if use.any():
                local = (q[use] - [x0, y0] + 0.5) * scale - 0.5
                values[use] = sample(self.tile_rgb(tile['dir']), local)
                best[use] = distance[use]
            path = tile.get('target_mask')
            if masks and tile['target'] and path:
                valid = (
                    (q[:, 0] >= x0)
                    & (q[:, 0] < x0 + side)
                    & (q[:, 1] >= y0)
                    & (q[:, 1] < y0 + side)
                    & (distance < mask_best)
                )
                if valid.any():
                    local = (q[valid] - [x0, y0] + 0.5) * scale - 0.5
                    ownership[valid] = sample(self.tile_mask(path), local, 0)
                    known[valid] = True
                    mask_best[valid] = distance[valid]
        return values.reshape(*shape, 3), ownership.reshape(shape), known.reshape(shape)

    @lru_cache(maxsize=6)
    def features(self, key):
        part = self.table[key]
        arc = lines.arc_samples(part, 3.0)
        points, normals, pattern_rows = [], [], []
        start = 0
        for row in arc:
            n = len(row['points'])
            points.extend(row['points'])
            normals.extend(np.c_[-row['tangent'][:, 1], row['tangent'][:, 0]])
            pattern_rows.append(
                {'indices': np.arange(start, start + n), 'corner': row['corner'], 'step': row['length'] / n}
            )
            start += n
        if not points:
            return None
        points, normals = np.asarray(points), np.asarray(normals)
        corner = np.concatenate([row['corner'] for row in arc])
        eligible = np.flatnonzero(~corner)
        if len(eligible) < 4:
            eligible = np.arange(len(points))
        ids = eligible[np.linspace(0, len(eligible) - 1, min(384, len(eligible))).astype(int)]
        offsets = np.arange(-16.0, 16.001, 1 / self.scale)
        xy = points[ids, None] + normals[ids, None] * offsets[None, :, None]
        rgb, mask, known = self.read_pixels(key, xy, True)
        pattern_offsets = np.r_[
            np.arange(-16.0, -11.999, 0.5), np.arange(-8.0, 8.001, 0.5), np.arange(12.0, 16.001, 0.5)
        ]
        prgb, pmask, pknown = self.read_pixels(
            key, points[:, None] + normals[:, None] * pattern_offsets[None, :, None], True
        )
        return {
            'rgb': rgb,
            'mask': mask,
            'mask_known': known.any(axis=1),
            'offsets': offsets,
            'profile_coords': xy,
            'profile_points': points[ids],
            'pattern_points': points,
            'pattern_mask': pmask,
            'pattern_mask_known': pknown,
            'pattern_rgb': prgb,
            'pattern_offsets': pattern_offsets,
            'pattern_rows': pattern_rows,
        }

    def compact_fill(self, key, style, excluded=None):
        part = self.table[key]
        if not closed(part):
            return None
        # This shortcut can remove a same-pigment outline used to draw a dot.
        # A contrasting border is a semantic decision, not a width estimate.
        # In particular, an undersized contour samples the fill inside a real
        # border; that absence must not override a source-reviewed stroke.
        fill, stroke = style.get('fill'), style.get('stroke')
        if stroke and (not isinstance(fill, str) or np.linalg.norm(lines.rgb(stroke) - lines.rgb(fill)) > 25):
            return None
        b = bounds(part)
        width, height = b[2] - b[0], b[3] - b[1]
        if min(width, height) < 0.5 or max(width, height) > 24.0 or len(list(subpaths(part))) != 1:
            return None
        colour = style.get('fill') if isinstance(style.get('fill'), str) else style.get('stroke')
        if not colour:
            return None
        scale = 10.5
        origin = np.floor(np.array(b[:2]) - 3)
        size = np.ceil((np.array(b[2:]) + 3 - origin) * scale).astype(int)
        yy, xx = np.indices((size[1], size[0]))
        coords = np.stack([xx, yy], -1) / scale + origin
        rgb, sam, known = self.read_pixels(key, coords, True)
        polygon = Image.new('L', tuple(size), 0)
        pts = sample_commands(part['commands'], 96)
        ImageDraw.Draw(polygon).polygon([tuple(p) for p in (pts - origin) * scale], fill=255)
        body = np.asarray(polygon) > 0
        depth = distance_transform_edt(body) / scale
        inner = depth >= max(0.25, 0.22 * min(width, height))
        if excluded is not None:
            inner &= ~excluded(coords.reshape(-1, 2)).reshape(inner.shape)
        if inner.sum() < 4:
            return None
        outside = (~body) & (distance_transform_edt(~body) / scale > 1.2)
        bg = np.median(rgb[outside], axis=0) if outside.any() else np.full(3, 255.0)
        fg = lines.rgb(colour)
        delta = fg - bg
        den = max(float(delta @ delta), 1.0)
        alpha = np.clip(np.sum((rgb - bg) * delta, -1) / den, 0, 1)
        residual = np.linalg.norm(rgb - (bg + alpha[..., None] * delta), axis=-1)
        coverage = float(((alpha > 0.7) & (residual < 25))[inner].mean())
        edge = body & (depth < 0.75)
        distinct_ring = (
            float(((residual > 35) & (np.linalg.norm(rgb - bg, axis=-1) > 40))[edge].mean()) if edge.any() else 0.0
        )
        if coverage < 0.9 or distinct_ring > 0.15:
            return None
        return {'fill': colour, 'stroke': None, 'width_px': 0.0, 'dash': 'solid'}, {
            'measured': True,
            'role': 'filled_compact',
            'present': False,
            'width_px': 0.0,
            'interior_colour_coverage': round(coverage, 4),
            'distinct_ring_fraction': round(distinct_ring, 4),
            'sam_foreground_fraction': round(float(sam[body].mean()), 4) if known[body].any() else None,
            'geometry_bbox_px': [round(width, 3), round(height, 3)],
            'separate_outline': False,
        }

    def supported_stroke_colour(self, keys, style, *, excluded=None, paint=None):
        """Reject an absent border colour only when a repeated CLEAN core is clear.

        Shared groups pool evidence and receive one colour; numerical widths
        remain independent. Supported light colours are preserved even when a
        darker shadow is nearby.
        """
        colour = style.get('stroke')
        fill = style.get('fill')
        if (
            not colour
            or (fill is not None and not isinstance(fill, str))
            or (isinstance(fill, str) and np.linalg.norm(lines.rgb(colour) - lines.rgb(fill)) < 35)
        ):
            return style, None
        closest = []
        cores = []
        core_positions = []
        core_backgrounds = []
        contrasts = []
        total = 0
        total = gather_stroke_support(
            closest=closest,
            colour=colour,
            contrasts=contrasts,
            core_backgrounds=core_backgrounds,
            core_positions=core_positions,
            cores=cores,
            excluded=excluded,
            keys=keys,
            self=self,
            total=total,
        )
        if len(cores) < 12:
            return style, None
        support = float(np.median(closest))
        core = np.median(cores, axis=0)
        spread = float(np.median(np.linalg.norm(np.asarray(cores) - core, axis=-1)))
        audit = {
            'requested': colour,
            'median_source_distance': round(support, 3),
            'core': lines.hexcolor(core),
            'core_colour_mad': round(spread, 3),
            'core_profiles': len(cores),
            'all_profiles': total,
            'changed': False,
        }
        background = np.median(core_backgrounds, axis=0)
        direction = lines.rgb(colour) - background
        alpha = float(np.dot(core - background, direction) / max(np.dot(direction, direction), 1.0))
        residual = float(np.linalg.norm(core - background - alpha * direction))
        if 0 <= alpha <= 1.15 and residual < 25:
            # A light source core on the same colour ray may be antialiasing,
            # not a different pigment. Let width fitting model its alpha.
            return style, {**audit, 'reason': 'pigment_or_opacity_ambiguous'}
        # Transparent/open contours still need pigment validation. A wrong
        # saturated colour can fit only a weak fringe and collapse the width.
        # Broken lines need not paint a majority of the whole contour.
        coverage = 0.25 if fill is None else 0.55
        distinct_fill = fill is None or np.linalg.norm(core - lines.rgb(fill)) > 35
        if (
            support > 35
            and len(cores) >= coverage * total
            and spread < 30
            and distinct_fill
            and np.linalg.norm(core - lines.rgb(colour)) > 25
        ):
            # An open path has no fill of its own. A displaced grid/cross can
            # therefore sample its containing face and mistake that pigment
            # for a different stroke. The source/render model still owns the
            # semantic colour when the sampled core is an existing face fill.
            # This only vetoes a numerical recolour; it creates no geometry,
            # class ownership rule, or new model call.
            if paint:
                from shapely.geometry import Point

                positions = [Point(p) for p in core_positions]
                for face_key, face_style in paint.items():
                    face_fill = face_style.get('fill')
                    if (
                        face_key in keys
                        or face_key not in self.table
                        or not isinstance(face_fill, str)
                        or face_style.get('fill_opacity', 1.0) < 0.98
                        or np.linalg.norm(core - lines.rgb(face_fill)) > 25
                        or not closed(self.table[face_key])
                    ):
                        continue
                    face, error = footprint(self.table[face_key])
                    if error or face.is_empty or face.area <= 0:
                        continue
                    covered = sum(face.covers(p) for p in positions) / len(positions)
                    if covered >= 0.55:
                        return style, {
                            **audit,
                            'reason': 'observed_core_matches_existing_face_fill',
                            'background_part': face_key,
                            'core_inside_face_fraction': round(covered, 4),
                        }
            audit['changed'] = True
            return {**style, 'stroke': lines.hexcolor(core)}, audit
        return style, audit

    def fit(self, key, style, *, feedback=None, excluded=None, visibility_id=None, source_pattern=None):
        style = {k: v for k, v in style.items() if k != 'issue'}
        identity = {
            **self.identity,
            'part': digest(self.table[key]),
            'semantic_style': {k: style.get(k) for k in ('fill', 'fill_opacity', 'stroke', 'dash', 'dash_pattern_px')},
            'review': feedback or None,
            'source_pattern': source_pattern,
            'width_revision_baseline': style.get('width_px')
            if any(r.get('expected_stroke_width') for r in (feedback or []))
            else None,
            'visibility': visibility_id,
        }
        root = self.folder / digest(key)[:16] / digest(identity)[:16]
        path = root / 'result.json'
        if path.exists():
            saved = read(path)
            return saved['style'], saved['measurement']
        compact = self.compact_fill(key, style, excluded)
        measurement, out = fit_stroke_or_fill(
            compact=compact, excluded=excluded, feedback=feedback, key=key, self=self, style=style
        )
        source_fit = self.table[key].get('diagnostics_local', {}).get('source_primitive_registration', {})
        if (
            source_fit.get('perimeter_support', 0) >= 0.8
            and source_fit.get('source_width_px') is not None
            and source_fit.get('source_stroke') is not None
            and style.get('stroke')
            and np.linalg.norm(lines.rgb(style['stroke']) - source_fit['source_stroke']) < 25
        ):
            out['width_px'] = source_fit['source_width_px']
            measurement.update(width_px=out['width_px'], width_reliable=True, source_perimeter_width_applied=True)
        # A fully observed continuous stroke is not a dotted line merely
        # because enlarged antialiasing looks periodic. Numeric categories with
        # gaps, foreign ink or SAM/RGB conflicts remain open to visual review.
        visual = [
            r['expected_line_pattern']
            for r in (feedback or [])
            if r.get('verdict') == 'revise'
            and (r.get('sam_visual_evidence') or (r.get('source_evidence') and r.get('rendered_difference')))
            and 'line_pattern' in r.get('affected_fields', [])
            and r.get('expected_line_pattern') in ('solid', 'dash', 'dot', 'dash_dot')
        ]
        continuous = (
            measurement.get('dash_reliable')
            and measurement.get('dash') == 'solid'
            and measurement.get('coverage', 0) >= 1.0 - 1e-6
            and measurement.get('width_reliable')
            and measurement.get('pattern_stroke_localized')
            and measurement.get('pattern_foreign_samples') == 0
            and measurement.get('pattern_sam_rgb_conflicts') == 0
        )
        apply_visual_pattern(continuous=continuous, feedback=feedback, measurement=measurement, out=out, visual=visual)
        explicit_pattern = any(
            r.get('verdict') == 'revise'
            and 'line_pattern' in r.get('affected_fields', [])
            and r.get('expected_line_pattern') in ('solid', 'dash', 'dot', 'dash_dot')
            for r in (feedback or [])
        )
        conflicted = (
            measurement.get('pattern_sam_rgb_conflicts', 0) > 0 or measurement.get('pattern_foreign_samples', 0) > 0
        )
        if (
            source_pattern in ('solid', 'dash', 'dot', 'dash_dot')
            and out.get('stroke')
            and out.get('dash') != source_pattern
            and conflicted
            and not explicit_pattern
        ):
            # Crossing ink or a displaced path can imitate periodic gaps.
            # An ambiguous numeric category must not silently replace the
            # existing source-only style selection. Keep measuring width;
            # the ordinary rendered critic can still revise the category.
            measurement.update(
                pattern_origin='source_style_with_conflicting_numeric_pattern',
                numeric_pattern=out.get('dash'),
                source_pattern=source_pattern,
                dash_reliable=False,
            )
            out['dash'] = source_pattern
            out.pop('dash_pattern_px', None)
        measurement.update(protocol=PROTOCOL, geometry_unchanged=True)
        save(path, {'identity': identity, 'style': out, 'measurement': measurement})
        return out, measurement
