"""Crops and context images for fitting one object, and the request to crop again."""

from typing import Any, Dict, List
from pathlib import Path

import math
from urllib.parse import quote
import shutil
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from PIL import Image, ImageDraw, ImageFont
from ..common import read, save, overlay, valid_box
from .local import prepare_candidate
from .observation import sanitize, sanitize_feedback, source_clipping
from .contracts import protocol_error
from .paths import sample_commands, command_strokes
from .views import REVIEW_PALETTE as PALETTE, FONT, inspection_style
from .assets import render_asset_source
from .coordinates import coordinate_mode, model_size, to_pixels, NORM1000_BOX_CONVENTION


SYSTEM = 'Inspect figure geometry using the supplied images. Return only JSON matching the schema. Distinguish source geometry from annotations. Preserve uncertainty.'


def needs_more_source(bounds: List[Any], job: Dict[str, Any]) -> bool:
    """A source-image edge cannot be repaired by requesting a larger crop."""
    if not bounds:
        return False
    w, h = job['frame']['actual_crop_input_size_px']
    eps = max(2.0, 0.005 * min(w, h))
    fixed = set((source_clipping(job) or {}).get('image_edges', []))
    touches = (bounds[0] <= eps, bounds[1] <= eps, bounds[2] >= w - 1 - eps, bounds[3] >= h - 1 - eps)
    return any(at_edge and name not in fixed for name, at_edge in zip(('left', 'top', 'right', 'bottom'), touches))


def withheld_source_context(job: Dict[str, Any]) -> bool:
    """A partial fit may omit the very member that crosses its crop edge."""
    support = job.get('sam_support') or {}
    bounds = support.get('context_bbox_original')
    if not support.get('context_expansion_withheld') or not bounds:
        return False
    crop = job['frame']['source_crop_half_open']
    size = job['frame']['original_image_size_px']
    return any(
        (bounds[i] < crop[i] and crop[i] > 0) or (bounds[i + 2] > crop[i + 2] and crop[i + 2] < size[i]) for i in (0, 1)
    )


def schema(properties: Dict[str, Any]) -> Dict[str, Any]:
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def validate(raw: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    try:
        Draft202012Validator(spec).validate(raw)
    except ValidationError as exc:
        raise ValueError(protocol_error(exc)) from exc
    return raw


def safe_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {'.', '..'}
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError('Unsafe case/object ID')
    return quote(value, safe='-_.~')


def prepared(
    source,
    candidate,
    item,
    folder,
    options,
    crop=None,
    feedback=(),
    input_context=None,
    spatial_evidence=None,
    revision_context=None,
):
    """Atomic image preparation; interrupted staging directories are disposable."""
    input_context = input_context or {}
    mode = coordinate_mode(options)
    descriptions = input_context.get('identity_descriptions', [])
    if (folder / 'job.json').exists():
        job = read(folder / 'job.json')
        if revision_context is not None:
            from .revision import reframe_context

            revision_context = reframe_context(revision_context, job['frame'])
        if coordinate_mode(job) != mode:
            raise ValueError('Prepared coordinate mode changed')
        if (
            job['candidate'] != candidate
            or job['identity_descriptions'] != descriptions
            or job.get('input_context', {}) != input_context
            or job.get('revision_feedback', []) != list(feedback)
            or job.get('revision_context') != revision_context
        ):
            raise ValueError('Prepared target identity changed')
        return job
    stage = folder.with_name(folder.name + '.preparing')
    if stage.exists():
        shutil.rmtree(stage)
    with Image.open(source) as image:
        job = prepare_candidate(
            image,
            candidate,
            item['input_size'],
            stage,
            padding=options['crop_padding'],
            scale=options['crop_scale'],
            min_long_edge=options['crop_min_long_edge'],
            max_long_edge=options['crop_max_long_edge'],
            crop_bounds_original=crop,
            descriptions=descriptions,
            input_context=input_context,
            feedback=feedback,
            coordinate_mode=mode,
            spatial_evidence=spatial_evidence,
            revision_context=revision_context,
        )
    stage.rename(folder)
    return job


def inspection_images(folder: Path, *, show_samples: bool = True) -> None:
    local = read(folder / 'fit_local.json')
    with Image.open(folder / 'clean.png') as im:
        fit_view = im.convert('RGB')
        points_view = im.convert('RGB')
    frame = read(folder / 'frame.json') if (folder / 'frame.json').exists() else local['frame']
    style = inspection_style(fit_view.size, frame.get('sizing', {}))
    radius = style['point_radius_px']
    fd, pd = ImageDraw.Draw(fit_view), ImageDraw.Draw(points_view)
    font = ImageFont.truetype(FONT, max(12, fit_view.width // 90))
    table = {p['id']: p['xy'] for p in local['observation']['points']}
    labels = []
    for i, part in enumerate(local['parts']):
        color = PALETTE[i % len(PALETTE)]
        if part['status'] == 'ok':
            coords = [tuple(p) for p in sample_commands(part['commands'], 64)]
            if len(coords) > 1:
                for stroke in command_strokes(part['commands'], 64):
                    if len(stroke) > 1:
                        fd.line([tuple(p) for p in stroke], fill=color, width=style['line_width_px'])
                # Shared vertices are common in projected faces. Labels at
                # those vertices overwrite each other and misidentify faces.
                refs = list(dict.fromkeys(part['observed_point_ids']))
                x = sum(table[pid][0] for pid in refs) / len(refs)
                y = sum(table[pid][1] for pid in refs) / len(refs)
                labels.append(
                    ((max(0, min(x, fit_view.width - 45)), max(0, min(y, fit_view.height - 20))), f'F{i+1}', color)
                )
        for pid in part['observed_point_ids']:
            x, y = table[pid]
            box = (x - radius, y - radius, x + radius, y + radius)
            pd.ellipse(box, fill=color)
            if show_samples:
                fd.ellipse(box, outline=color, width=style['point_outline_width_px'])
    for position, label, color in labels:
        fd.text(position, label, fill=color, font=font, stroke_width=1, stroke_fill='white')
    fit_view.save(folder / 'fit_overlay.png')
    points_view.save(folder / 'observed_points.png')
    from .views import geometry_only

    geometry_only(local, fit_view.size, folder / 'fit_geometry.png', style['line_width_px'])
    save(folder / 'inspection.json', {**style, 'sample_points_shown': show_samples})
    render_asset_source(folder)


def recrop(candidate, item, source, input_path, folder, runtime, options, reason):
    """Only this planning request sees the full view; fitting remains local."""
    folder.mkdir(parents=True, exist_ok=True)
    mode = coordinate_mode(options)
    with Image.open(input_path) as image:
        size = image.size
        box = [(v + 0.5) * size[i % 2] / item['source_size'][i % 2] - 0.5 for i, v in enumerate(candidate['bbox_2d'])]
        overlay(image, [{**candidate, 'bbox_2d': box}], folder / 'target.png')
    spec = schema(
        {
            'bbox_2d': {'type': 'array', 'minItems': 4, 'maxItems': 4, 'items': {'type': 'number'}},
            'reason': {'type': 'string', 'minLength': 1},
        }
    )
    prompt = {
        'version': 'shape_integration.recrop.1',
        'target': {'id': candidate['id'], 'label': sanitize(candidate['label'])[0]},
        'image_size': list(size),
        'context_request': sanitize_feedback(reason),
        'task': 'Choose a crop enclosing the COMPLETE intended target and sufficient context. The magenta box is a fallible identity hint; observe the clean full image. Return inclusive pixel-center crop endpoints in THIS supplied full image. Do not fit parts. Avoid unnecessarily large views.',
        'output_schema': spec,
    }
    if mode == 'norm1000':
        prompt.pop('image_size')
        prompt['local_coordinates'] = {'convention': NORM1000_BOX_CONVENTION}
        prompt['task'] = prompt['task'].replace(
            'Return inclusive pixel-center crop endpoints in THIS supplied full image. ', ''
        )
        spec['properties']['bbox_2d']['items'].update(minimum=0, maximum=1000)
    else:
        prompt['coordinate_bounds'] = {
            'convention': 'inclusive pixel centers',
            'x': [0, size[0] - 1],
            'y': [0, size[1] - 1],
            'rule': 'Image width/height are not valid endpoints. Use these inclusive maxima at image edges.',
        }

    def check(raw: Dict[str, Any]) -> Dict[str, Any]:
        validate(raw, spec)
        if not valid_box(raw['bbox_2d'], model_size(size, mode)):
            limits = model_size(size, mode)
            raise ValueError(
                f'Invalid proposed context crop {raw["bbox_2d"]}: require xmin<xmax, ymin<ymax; '
                f'inclusive x=0..{limits[0]-1}, y=0..{limits[1]-1}. '
                'Width/height are not valid endpoints; correct the out-of-range coordinate.'
            )
        return raw

    raw = runtime.call(
        folder / 'calls',
        'plan',
        SYSTEM,
        prompt,
        [('Clean full image', input_path), ('Target identity', folder / 'target.png')],
        check,
        options['plan_max_tokens'],
    )
    if mode == 'norm1000':
        save(folder / 'plan_wire.json', raw)
        raw = {**raw, 'bbox_2d': to_pixels(raw['bbox_2d'], size, mode)}
    # Inclusive centers -> outward pixel edges -> original edges; never expose this transform to fitting.
    b = raw['bbox_2d']
    sw, sh = item['source_size']
    crop = [
        max(0, math.floor(math.floor(b[0]) * sw / size[0])),
        max(0, math.floor(math.floor(b[1]) * sh / size[1])),
        min(sw, math.ceil((math.ceil(b[2]) + 1) * sw / size[0])),
        min(sh, math.ceil((math.ceil(b[3]) + 1) * sh / size[1])),
    ]
    save(folder / 'plan.json', {**raw, 'source_crop_half_open': crop})
    return crop


def context_crop(candidate, item, source, input_path, folder, runtime, options, reason, job):
    crop = recrop(candidate, item, source, input_path, folder, runtime, options, reason)
    if options.get('recover_clipped_partial'):
        previous = job['frame']['source_crop_half_open']
        margin = 0.25 * max(previous[2] - previous[0], previous[3] - previous[1])
        sw, sh = item['source_size']
        crop = [
            max(0, min(crop[0], math.floor(previous[0] - margin))),
            max(0, min(crop[1], math.floor(previous[1] - margin))),
            min(sw, max(crop[2], math.ceil(previous[2] + margin))),
            min(sh, max(crop[3], math.ceil(previous[3] + margin))),
        ]
    return crop
