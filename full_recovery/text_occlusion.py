"""Source-grounded text-frame paint inside the existing composition stage.

Geometry and typography are inputs, never corrections. Only labels crossing a
frame or shaft are reviewed; all other text remains transparent. No raster mask,
shape trimming, broad image-error optimisation or extra pipeline is involved.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import copy
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw
from shapely import affinity
from shapely.geometry import Polygon, LineString, box
from shapely.ops import unary_union
from .handoff import strokes, arrow_strokes, json_part_id, surviving_scene
from .text_occlusion_geometry import (
    arrow_region,
    frame_candidates,
    head_region,
    part_geometry,
    part_strokes,
    region,
    stroke_backing,
    stroke_candidates,
)  # noqa: F401  older modules import them from here
from .text_occlusion_fill import safe_fill, visible_padding_stroke, visible_source_stroke  # noqa: F401  older modules import them from here

PROTOCOL = 'source_text_stroke_fill.8'


def write_backings(path: Path, rows: List[Any], size: Tuple[Any, ...]) -> None:
    """Native label backings precede every glyph, including Office equations."""
    from zipfile import ZipFile, ZIP_DEFLATED
    from lxml import etree
    from .compose import P, A

    NS = {'p': P, 'a': A}
    with ZipFile(path) as archive:
        package = {name: archive.read(name) for name in archive.namelist()}
    slide = etree.fromstring(package['ppt/slides/slide1.xml'])
    presentation = etree.fromstring(package['ppt/presentation.xml'])
    canvas = presentation.find('p:sldSz', NS)
    sx, sy = int(canvas.get('cx')) / size[0], int(canvas.get('cy')) / size[1]
    tree = slide.find('p:cSld/p:spTree', NS)
    # These generated backings are owned by this step. Reapplication starts
    # from glyphs, rather than accumulating stale opaque rectangles.
    for node in list(tree)[2:]:
        names = {n.get('name', '') for n in node.findall('.//p:cNvPr', NS)}
        if names and all(name.startswith('label backing ') for name in names):
            tree.remove(node)
    ident = max(int(e.get('id')) for e in tree.findall('.//p:cNvPr', NS)) + 1
    insertion = 2
    for row in rows:
        if not row.get('background_fill') or not row.get('background_box_px'):
            continue
        x0, y0, x1, y1 = row['background_box_px']
        color = row['background_fill'].lstrip('#')
        shape = etree.fromstring(f'''<p:sp xmlns:p="{NS['p']}" xmlns:a="{NS['a']}">
          <p:nvSpPr><p:cNvPr id="{ident}" name="label backing {ident}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
          <p:spPr><a:xfrm><a:off x="{round(x0*sx)}" y="{round(y0*sy)}"/><a:ext cx="{round((x1-x0)*sx)}" cy="{round((y1-y0)*sy)}"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>
        </p:sp>''')
        tree.insert(insertion, shape)
        insertion += 1
        ident += 1
    package['ppt/slides/slide1.xml'] = etree.tostring(slide, xml_declaration=True, encoding='UTF-8', standalone=True)
    with ZipFile(path, 'w', ZIP_DEFLATED) as archive:
        for name, data in package.items():
            archive.writestr(name, data)


def validate(raw: Dict[str, Any], candidates: Dict[str, Any], palette: List[Any]) -> Dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != {'decision', 'fill', 'occluded_parts', 'evidence'}:
        raise ValueError('Return decision, fill, occluded_parts and evidence only')
    if raw['decision'] not in ('transparent', 'fill', 'unresolved'):
        raise ValueError('Unsupported decision')
    # Harmless wire-format repair only; never change a paint decision or its
    # evidence to make the response fit the schema.
    if raw['decision'] != 'fill' and raw['fill'] == 'null':
        raw = {**raw, 'fill': None}
    if not isinstance(raw['evidence'], str) or not raw['evidence'].strip():
        raise ValueError('Visible source evidence is required')
    ids = raw['occluded_parts']
    if not isinstance(ids, list) or any(k not in candidates for k in ids) or len(set(ids)) != len(ids):
        raise ValueError('Reference only the supplied frame parts')
    if raw['decision'] == 'fill':
        if not ids or not isinstance(raw['fill'], str) or raw['fill'].upper() not in palette:
            raise ValueError('Fill needs source-palette pigment and explicit occluded frame parts')
    elif raw['fill'] is not None or ids:
        raise ValueError('Transparent/unresolved must have null fill and no occluded parts')
    return raw


def occlusion_prompt(
    *,
    aliases: Any,
    arrow_aliases: Any,
    arrow_lookup: Any,
    palette: Any,
    row: Any,
    scene: Dict[str, Any],
    styles: Dict[str, Any],
) -> Dict[str, Any]:
    """The prompt that asks which paint covers one text row."""
    prompt = {
        'protocol': PROTOCOL,
        'text': row.get('text', ''),
        'frame_parts': [
            {
                'id': ident,
                'kind': scene['parts'][key]['kind'],
                'recovered_stroke_color': styles[key].get('stroke'),
                'recovered_line_pattern': styles[key].get('dash'),
                'role': 'Fitted identity hint; verify corresponding border in CLEAN',
            }
            for ident, key in aliases.items()
        ],
        'arrow_shafts': [
            {
                'id': ident,
                'role': 'Possible shaft hidden by this label; endpoint heads remain protected',
                'style': arrow_lookup[key].get('style', {}),
            }
            for ident, key in arrow_aliases.items()
        ],
        'source_palette': palette,
        'images': ['CLEAN original crop', 'Identification only: magenta text frame and blue fitted frame parts'],
        'task': 'Does this label hide a border or line in CLEAN? Choose transparent or a uniform native backing.',
        'rules': [
            'Read CLEAN first. Use fill only when a uniform label backing interrupts a named stroke; otherwise transparent. If unclear use unresolved.',
            'A border stopping before the label and resuming after it along the same contour is evidence of a label interruption. No stroke under the glyphs is EXPECTED for an opaque backing; do not reject fill for that reason. For dashed borders distinguish one normal dash gap from a label-width interruption spanning multiple expected dashes. Check both continuations in CLEAN.',
            'Confirm the same border/shaft in CLEAN, with a visible interruption caused by a uniform label backing. Blank background between characters or a fitted stroke crossing a glyph does not establish backing. Continuous source borders, nodes and arrowheads remain visible. Magenta is a paint proposal, not source ink.',
            'Choose the backing pigment from source_palette, measured inside this label. The backing is below every text glyph; do not change text, geometry or fix an unrelated misplaced shape.',
        ],
        'output_schema': {
            'type': 'object',
            'additionalProperties': False,
            'required': ['decision', 'fill', 'occluded_parts', 'evidence'],
            'properties': {
                'decision': {'enum': ['transparent', 'fill', 'unresolved']},
                'fill': {
                    'anyOf': [{'type': 'null'}, {'enum': palette}],
                    'description': 'Use JSON null without quotes for transparent or unresolved.',
                },
                'occluded_parts': {
                    'type': 'array',
                    'uniqueItems': True,
                    'items': {'enum': list(aliases) + list(arrow_aliases)},
                },
                'evidence': {'type': 'string', 'minLength': 1},
            },
        },
    }
    return prompt


def review_rows(
    *,
    arrows: Any,
    folder: Path,
    glyph_pixels: Any,
    images: Any,
    original: Any,
    result: Any,
    review_ids: Any,
    runtime: Any,
    scene: Dict[str, Any],
    source_pixels: Any,
    styles: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Review the paint under each text row, eight at a time; return one audit row per text."""

    def review(row: Dict[str, Any]) -> Dict[str, Any]:
        if review_ids is not None and row['id'] not in review_ids:
            return {'text_id': row['id'], 'applied': False, 'model_calls': 0, 'selection': 'outside_requested_review'}
        keys = frame_candidates(row, scene, styles)
        lines, arrow_ids = stroke_candidates(row, scene, styles, arrows)
        record = {
            'text_id': row['id'],
            'candidate_frame_parts': keys,
            'candidate_shape_lines': lines,
            'candidate_arrows': arrow_ids,
            'applied': False,
            'model_calls': 0,
        }
        if not keys and not lines and not arrow_ids:
            return record
        root = folder / row['id']
        root.mkdir(exist_ok=True)
        x0, y0, x1, y1 = region(row).bounds
        pad = max(24, (y1 - y0) * 2)
        crop = [
            max(0, math.floor(x0 - pad)),
            max(0, math.floor(y0 - pad)),
            min(original.width, math.ceil(x1 + pad)),
            min(original.height, math.ceil(y1 + pad)),
        ]
        clean = original.crop(crop)
        overlay = clean.copy()
        draw = ImageDraw.Draw(overlay)
        draw.polygon([(x - crop[0], y - crop[1]) for x, y in region(row).exterior.coords], outline='#E00090', width=1)
        aliases = {f'F{i+1}': k for i, k in enumerate(keys)}
        aliases.update({f'L{i+1}': k for i, k in enumerate(lines)})
        arrow_aliases = {f'A{i+1}': ident for i, ident in enumerate(arrow_ids)}
        arrow_lookup = {a['id']: a for a in arrows}
        for ident, key in aliases.items():
            paths = part_strokes(scene['parts'][key])
            for points in paths:
                draw.line([(float(x - crop[0]), float(y - crop[1])) for x, y in points], fill='#0080DB', width=1)
            points = np.concatenate(paths)
            near = points[np.argmin(np.linalg.norm(points - [(x0 + x1) / 2, (y0 + y1) / 2], axis=1))]
            draw.text(
                (
                    float(np.clip(near[0] - crop[0], 0, clean.width - 20)),
                    float(np.clip(near[1] - crop[1], 0, clean.height - 15)),
                ),
                ident,
                fill='#0080DB',
            )
        for ident, key in arrow_aliases.items():
            for points in arrow_strokes(arrow_lookup[key]):
                draw.line([(float(x - crop[0]), float(y - crop[1])) for x, y in points], fill='#C45B00', width=1)
                near = points[len(points) // 2]
                draw.text(
                    (
                        float(np.clip(near[0] - crop[0], 0, clean.width - 20)),
                        float(np.clip(near[1] - crop[1], 0, clean.height - 15)),
                    ),
                    ident,
                    fill='#C45B00',
                )
        model_scale = min(4.0, max(1.0, 1080 / max(clean.size)))
        model_size = tuple(max(2, round(v * model_scale)) for v in clean.size)
        clean.resize(model_size, Image.Resampling.LANCZOS).save(root / 'clean.png')
        overlay.resize(model_size, Image.Resampling.LANCZOS).save(root / 'identity.png')
        record.update(source_crop_half_open=crop, model_image_size=list(model_size))
        pixels = np.asarray(
            original.crop(
                (
                    max(0, int(x0)),
                    max(0, int(y0)),
                    min(original.width, math.ceil(x1)),
                    min(original.height, math.ceil(y1)),
                )
            )
        ).reshape(-1, 3)
        quant = pixels // 8
        colors, counts = np.unique(quant, axis=0, return_counts=True)
        palette = []
        for index in np.argsort(-counts)[:8]:
            rgb = np.median(pixels[np.all(quant == colors[index], axis=1)], axis=0).round().astype(int)
            palette.append('#' + ''.join(f'{v:02X}' for v in rgb))
        prompt = occlusion_prompt(
            aliases=aliases,
            arrow_aliases=arrow_aliases,
            arrow_lookup=arrow_lookup,
            palette=palette,
            row=row,
            scene=scene,
            styles=styles,
        )
        record['model_calls'] = 1
        try:
            reply = runtime.call(
                root / 'calls',
                'text_fill',
                'Judge local text/frame occlusion from CLEAN. Return one JSON only.',
                prompt,
                [('CLEAN', root / 'clean.png'), ('IDENTITY', root / 'identity.png')],
                lambda raw: validate(raw, {**aliases, **arrow_aliases}, palette),
                4096,
            )
            record['review'] = reply
            if reply['decision'] == 'fill':
                approved = [aliases[k] for k in reply['occluded_parts'] if k in aliases]
                approved_arrows = [arrow_aliases[k] for k in reply['occluded_parts'] if k in arrow_aliases]
                backing = stroke_backing(row, approved, approved_arrows, scene, styles, arrows)
                rejection = safe_fill(
                    backing,
                    approved,
                    reply['fill'],
                    scene,
                    styles,
                    arrows,
                    result,
                    images,
                    approved_arrows=approved_arrows,
                    source_pixels=source_pixels,
                    glyph_pixels=glyph_pixels,
                )
                if rejection:
                    record['unresolved'] = rejection
                else:
                    if backing.get('background_box_px'):
                        row['background_box_px'] = backing['background_box_px']
                    row['background_fill'] = reply['fill'].upper()
                    row['background_evidence'] = reply['evidence']
                    record.update(
                        applied=True,
                        occluded_parts=approved,
                        occluded_arrows=approved_arrows,
                        fill=row['background_fill'],
                    )
        except (RuntimeError, ValueError) as exc:
            record['unresolved'] = str(exc)
        return record

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(result)))) as pool:
        audit = list(pool.map(review, result))
    return audit


def select(
    rows,
    scene,
    style_data,
    arrow_scene,
    plan,
    source,
    folder,
    runtime,
    save,
    images=(),
    *,
    review_ids=None,
    glyph_native=None,
):
    folder.mkdir(parents=True, exist_ok=True)
    scene = surviving_scene(scene, plan)
    suppressed = plan.get('shape_segment_suppression', {})
    scene = {
        **scene,
        'parts': {
            k: {
                **p,
                '_composition_suppressed_segments': suppressed.get(
                    p['object_id'] + '/' + p.get('id', json_part_id(k)), []
                ),
            }
            for k, p in scene['parts'].items()
        },
    }
    styles = {k: v['style'] for k, v in style_data['parts'].items()}
    arrows = [r for r in arrow_scene['arrows'] if r['id'] not in set(plan.get('drop_arrow_names', []))]
    result = copy.deepcopy(rows)
    audit = []
    with Image.open(source) as opened:
        original = opened.convert('RGB')
    source_pixels = np.asarray(original)
    glyph_pixels = np.asarray(glyph_native.convert('RGB')) if glyph_native is not None else None
    for row in result:
        # Nominate and paint the observed label, not the typography frame's
        # ascent/descent padding. Backings are exported below ALL glyphs.
        row.pop('background_box_px', None)
        if row.get('bbox_2d') and not row.get('rotation_deg', 0):
            row['background_box_px'] = list(box(*row['bbox_2d']).buffer(1.0).bounds)
        row['background_fill'] = None
        row['background_evidence'] = 'Composition default: transparent; no approved source-grounded knockout.'

    audit = review_rows(
        arrows=arrows,
        folder=folder,
        glyph_pixels=glyph_pixels,
        images=images,
        original=original,
        result=result,
        review_ids=review_ids,
        runtime=runtime,
        scene=scene,
        source_pixels=source_pixels,
        styles=styles,
    )
    report = {
        'protocol': PROTOCOL,
        'background_policy': 'transparent_unless_source_confirmed_and_geometry_safe',
        'model_calls': sum(r['model_calls'] for r in audit),
        'filled': sum(r['applied'] for r in audit),
        'reviews': audit,
        'shape_arrow_geometry_and_styles_unchanged': True,
        'text_geometry_and_typography_unchanged': True,
    }
    save(folder / 'selection.json', report)
    return result, report
