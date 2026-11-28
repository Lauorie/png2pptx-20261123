"""Extract one picture element: prepare the edit request, run it, keep the result."""

import math
import shutil
import numpy as np
from PIL import Image, ImageDraw
from ..frames import resized_size
from ..scene import new_scene, save
from .clients import EDIT_ENDPOINT, EDIT_MODEL, SenseNovaClient, digest, file_sha, make_detector
from .planning import plan_edit, NeedsContext
from .matte import checkerboard, choose_key, chroma_alpha


def prepare_edit(source, asset, folder, context_padding=0.15):
    box = asset['source_box_half_open']
    margin = max(8, round(max(box[2] - box[0], box[3] - box[1]) * context_padding))
    context_box = [
        max(0, box[0] - margin),
        max(0, box[1] - margin),
        min(source.width, box[2] + margin),
        min(source.height, box[3] + margin),
    ]
    crop, context = source.crop(box), source.crop(context_box)
    crop.save(folder / 'source_crop.png')
    context.save(folder / 'source_context.png')
    writer_size = resized_size(context.size, 2048)
    context.resize(writer_size, Image.Resampling.LANCZOS).save(folder / 'writer_input_2048.png')
    key, key_info = choose_key(crop)
    resized = resized_size(context.size, 1024)
    canvas_size = tuple(max(64, math.ceil(v / 16) * 16) for v in resized)
    pad = [(canvas_size[i] - resized[i]) // 2 for i in (0, 1)]
    canvas = Image.new('RGB', canvas_size, tuple(key) if asset.get('background') == 'alpha' else 'white')
    canvas.paste(context.resize(resized, Image.Resampling.LANCZOS), tuple(pad))
    canvas.save(folder / 'input.png')
    scale = [resized[i] / context.size[i] for i in (0, 1)]
    target = [pad[i % 2] + (v - context_box[i % 2]) * scale[i % 2] for i, v in enumerate(box)]
    placement = [context_box[i] - pad[i] / scale[i] for i in (0, 1)]
    placement += [placement[i] + canvas_size[i] / scale[i] for i in (0, 1)]
    frame = {
        'source_box_half_open': box,
        'context_box_source_half_open': context_box,
        'edit_input_size': list(canvas.size),
        'resized_context_size': list(resized),
        'source_to_edit': {
            'scale_xy': scale,
            'padding_xy': pad,
            'formula': '(source-context_origin+0.5)*scale-0.5+padding',
        },
        'target_box_edit_half_open': target,
        'placement_source_half_open': placement,
        'writer_input_size': list(writer_size),
        'global_input_size': list(resized_size(source.size, 2048)),
        'context_padding_fraction': context_padding,
        'minimum_context_padding_px': 8,
        'editor_long_edge': 1024,
        'key_rgb': key,
        'key_selection': key_info,
    }
    save(folder / 'transform.json', frame)
    return frame


def extract_one(source, asset, folder, editor, planner=None, context_padding=0.15):
    folder.mkdir(parents=True, exist_ok=True)
    if planner is None:
        raise ValueError('A visual prompt writer is required; no generic-template fallback')
    for context_attempt in range(2):
        local = folder / f'context_{context_attempt:02d}'
        local.mkdir(parents=True, exist_ok=True)
        padding = context_padding if context_attempt == 0 else max(0.45, context_padding * 2)
        frame = prepare_edit(source, asset, local, padding)
        try:
            asset, prompt = plan_edit(planner, source, asset, frame, local)
        except NeedsContext:
            if context_attempt == 0:
                continue
            raise
        for path in local.iterdir():
            if path.is_file():
                shutil.copyfile(path, folder / path.name)
        break
    asset['provenance'] = {
        **asset.get('provenance', {}),
        'context_attempt': context_attempt,
        'context_padding_used': padding,
    }
    (folder / 'prompt.txt').write_text(prompt)
    raw_path, call = editor.edit(folder / 'input.png', prompt)
    shutil.copyfile(raw_path, folder / 'edit_raw.png')
    with Image.open(raw_path) as opened:
        raw = opened.copy()
    if asset['background'] == 'alpha':
        rgba, matte = chroma_alpha(raw, frame['key_rgb'], source.crop(asset['source_box_half_open']))
    else:
        # Whole panels are opaque. Only exterior canvas is transparent, including white content.
        rgba = raw.convert('RGBA')
        a = Image.new('L', rgba.size, 0)
        b = frame['target_box_edit_half_open']
        rect = [
            max(0, math.floor(b[0])),
            max(0, math.floor(b[1])),
            min(rgba.width, math.ceil(b[2])),
            min(rgba.height, math.ceil(b[3])),
        ]
        ImageDraw.Draw(a).rectangle([rect[0], rect[1], rect[2] - 1, rect[3] - 1], fill=255)
        rgba.putalpha(a)
        pixels = np.asarray(rgba.crop(rect).convert('RGB'), dtype=float)
        key_fraction = float((np.linalg.norm(pixels - np.array(frame['key_rgb']), axis=2) < 50).mean())
        matte = {
            'method': 'opaque_panel_rectangle',
            'panel_key_fraction': key_fraction,
            'quality_flags': ['key_inside_opaque_panel'] if key_fraction > 0.005 else [],
        }
    if frame['key_selection']['source_near_key_fraction'] > 0.001:
        matte['quality_flags'].append('source_color_close_to_key')
    if rgba.getbbox() is None:
        raise ValueError('Empty result after alpha extraction; raw response retained')
    rgba.save(folder / 'rgba.png')
    checkerboard(rgba).save(folder / 'alpha_preview.png')
    save(folder / 'matte.json', matte)
    return {
        **asset,
        'status': 'needs_review' if matte['quality_flags'] else 'extracted_unverified',
        'rgba': str((folder / 'rgba.png').resolve()),
        'rgba_sha256': file_sha(folder / 'rgba.png'),
        'placement_source_half_open': frame['placement_source_half_open'],
        'export_enabled': True,
        'visual_fidelity_verified': False,
        'quality_flags': matte['quality_flags'],
        'provenance': {
            **asset.get('provenance', {}),
            'editor_call': call,
            'input_sha256': file_sha(folder / 'input.png'),
            'prompt_sha256': file_sha(folder / 'prompt.txt'),
            'transform': str((folder / 'transform.json').resolve()),
            'alpha_method': matte['method'],
        },
    }
