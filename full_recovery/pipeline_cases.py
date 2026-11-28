"""Per-figure steps of the staged pipeline: run the text stage, then compose."""

from typing import Any, Dict, Tuple
import json
import os
from pathlib import Path
import shutil
import sys
import time
from .compose import merge, sha, COMPOSITION_PROTOCOL
from .handoff import reconcile


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def paint_text_and_compare(
    *,
    Image: Any,
    arrow: Any,
    code: Any,
    command: Any,
    folder: Path,
    ident: Any,
    item: Dict[str, Any],
    run: Any,
    shape_case: Any,
    text_scene: Any,
) -> Any:
    """Paint the selected text, merge it into the combined deck and save the comparison panel; return the merge result."""
    selected_text = folder / 'selected_text'
    command(
        'text_paint_' + ident,
        [
            code / 'full_recovery/text_stage.py',
            '--backend',
            run / 'backends/text',
            '--paint-on-base',
            folder / 'images.pptx',
            '--text-scene',
            text_scene,
            '--source-image',
            item['original'],
            '--shape-scene',
            shape_case / 'fitting/scene.json',
            '--shape-styles',
            shape_case / 'styling/styles.json',
            '--arrow-scene',
            arrow / 'scene.json',
            '--ownership-plan',
            folder / 'ownership.json',
            '--output',
            selected_text,
        ],
    )
    second = merge(folder / 'images.pptx', [('text', selected_text / 'text.pptx')], folder / 'combined.pptx')
    command(
        'render_' + ident,
        [
            code / 'full_recovery/text_stage.py',
            '--backend',
            run / 'backends/text',
            '--render-pptx',
            folder / 'combined.pptx',
            '--output',
            folder / 'native',
            '--size',
            *item['source_size'],
        ],
    )
    # The text backend's preview uses its own OMML compatibility copy.
    # The delivered combined.pptx always retains editable Office Math.
    from PIL import ImageDraw

    with Image.open(item['original']) as opened:
        original = opened.convert('RGB')
    with Image.open(folder / 'native/native.png') as opened:
        restored = opened.convert('RGB')
    width = min(1400, original.width)
    height = round(original.height * width / original.width)
    panel = Image.new('RGB', (2 * width, height + 30), 'white')
    draw = ImageDraw.Draw(panel)
    panel.paste(original.resize((width, height)), (0, 30))
    panel.paste(restored.resize((width, height)), (width, 30))
    draw.text((8, 8), ident + ' Original', fill='black')
    draw.text((width + 8, 8), 'Recovered PPT', fill='black')
    panel.save(folder / 'comparison.png')
    return second


def choose_and_place_images(
    *,
    arrow: Any,
    editor: Any,
    folder: Path,
    ident: Any,
    item: Dict[str, Any],
    run: Any,
    settings: Any,
    shape: Any,
    shape_case: Any,
    text_scene: Any,
) -> Tuple[Any, Dict[str, Any], Any]:
    """Choose between native shapes and images for the case, place the images and return the first merge, the plan and the shape deck."""
    sys.path[:0] = [str(run / 'shape/code/src'), str(run / 'shape/code/vendor')]
    from shape_integration.common import Runtime
    from .quality_choice import review as choose_native
    from .image_assets import review as choose_texture, commit as commit_assets
    from shape_integration.composition import extract

    scene = read(shape_case / 'fitting/scene.json')
    style_data = read(shape_case / 'styling/styles.json')
    styles = {k: v['style'] for k, v in style_data['parts'].items()}
    arrow_scene = read(arrow / 'scene.json')
    texts = read(text_scene)
    from .native_paint import bind as bind_native_paint

    arrow_scene, paint_receipt = bind_native_paint(arrow_scene, arrow / 'arrows.pptx')
    save(folder / 'native_arrow_paint.json', paint_receipt)
    config = read(run / 'shape/pipeline_config.json')
    reviewer = Runtime(
        {
            **config,
            'api_concurrency': 4,
            'shape_schema_retries': 1,
            'reasoning_effort': 'high',
            'request_timeout_seconds': 360,
        },
        settings['glm_url'],
        '',
    )
    from .handoff import surviving_scene

    registered = extract(
        Path(settings['project_root']),
        item,
        run / 'shape/localization/cases' / ident / 'dedup/image_boxes_original.json',
        folder / 'images',
    )
    texture = choose_texture(
        scene,
        styles,
        arrow_scene['arrows'],
        texts['texts'],
        item['original'],
        shape_case / 'styling/native.png',
        folder / 'texture_fallback',
        reviewer,
        images=registered,
        editor=editor,
    )
    active_scene = surviving_scene(scene, texture)
    active_arrows = [r for r in arrow_scene['arrows'] if r['id'] not in texture.get('drop_arrow_names', [])]
    quality = choose_native(
        active_scene,
        styles,
        active_arrows,
        item['original'],
        shape,
        arrow / 'arrows.pptx',
        folder / 'ownership_quality',
        reviewer,
        assets=texture.get('assets', ()),
    )
    plan = reconcile(scene, style_data, arrow_scene, texts, item['original'], quality=quality, texture=texture)
    save(folder / 'ownership.json', plan)
    if texture.get('native_patterns'):
        from .texture_fallback import apply_patterns

        shape = apply_patterns(shape, folder / 'native_patterns.pptx', texture['native_patterns'])
    placed = commit_assets(shape, folder / 'asset_shapes.pptx', texture['assets'], item['source_size'])
    shape = folder / 'asset_shapes.pptx'
    first = merge(
        shape,
        [('arrows', arrow / 'arrows.pptx')],
        folder / 'vectors.pptx',
        exclude_base_names=plan['drop_shape_names'],
        suppress_base_segments=plan['shape_segment_suppression'],
        suppress_base_subpaths=plan['shape_subpath_suppression'],
        exclude_names={'arrows': plan['drop_arrow_names']},
        between_objects={'arrows': plan['arrows_between_shape_parts']},
        suppress_round_terminals={'arrows': plan.get('arrow_round_terminal_suppression', {})},
    )
    shutil.copy2(folder / 'vectors.pptx', folder / 'images.pptx')
    save(folder / 'images/validation.json', {'assets': texture['assets'], 'placement': placed})
    return first, plan, shape


def pipeline_compose_case(item, arrow, *, Image, code, command, editor, notify, run, settings):
    """Compose one figure in the staged pipeline once its three branches are ready."""
    ident = item['id']
    folder = run / 'cases' / ident
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'completed.json'
    if marker.exists():
        completed = read(marker)
        if completed.get('composition_protocol') != COMPOSITION_PROTOCOL:
            raise ValueError('Composition policy changed; resume stages into a new run: ' + ident)
        if sha(folder / 'combined.pptx') != completed['pptx_sha256']:
            raise ValueError('Composed PPT changed')
        notify(
            ident,
            state='completed',
            composition='completed',
            arrow='completed',
            shape='completed',
            text='completed',
        )
        return completed
    if sha(item['original']) != item['source_sha256']:
        raise ValueError('Original PNG changed')
    shape = run / 'shape/geometry/cases' / ident / 'styling/styled.pptx'
    text = run / 'texts' / ident / 'final/text.pptx'
    notify(ident, composition='running')
    shape_case = run / 'shape/geometry/cases' / ident
    text_scene = run / 'texts' / ident / 'final/scene.json'
    first, plan, shape = choose_and_place_images(
        arrow=arrow,
        editor=editor,
        folder=folder,
        ident=ident,
        item=item,
        run=run,
        settings=settings,
        shape=shape,
        shape_case=shape_case,
        text_scene=text_scene,
    )
    second = paint_text_and_compare(
        Image=Image,
        arrow=arrow,
        code=code,
        command=command,
        folder=folder,
        ident=ident,
        item=item,
        run=run,
        shape_case=shape_case,
        text_scene=text_scene,
    )
    dest = run / 'delivery' / ident
    dest.mkdir(exist_ok=True)
    for src, name in (
        (folder / 'combined.pptx', 'combined.pptx'),
        (folder / 'native/native.png', 'preview.png'),
        (folder / 'comparison.png', 'comparison.png'),
    ):
        shutil.copy2(src, dest / name)
    validation = {
        'id': ident,
        'composition_protocol': COMPOSITION_PROTOCOL,
        'pptx_sha256': sha(folder / 'combined.pptx'),
        'source_sha256': item['source_sha256'],
        'shape_sha256': sha(shape),
        'arrow_sha256': sha(arrow / 'arrows.pptx'),
        'text_sha256': sha(text),
        'vectors': first,
        'text_composition': second,
        'image_composition': read(folder / 'images/validation.json'),
        'arrow_source': str(arrow),
        'arrow_status': read(arrow / 'completed.json')['state'],
        'text_quality': read(run / 'texts' / ident / 'summary.json').get('quality_status'),
        'shape_quality': read(run / 'shape/geometry/cases' / ident / 'styling/summary.json')['state'],
        'shape_geometry_quality': read(shape_case / 'fitting/summary.json')['state'],
        'native_rendered': True,
        'visual_accuracy_verified': False,
        'at': time.time(),
    }
    validation['composition_ownership'] = plan
    save(marker, validation)
    save(dest / 'validation.json', validation)
    notify(ident, state='completed', composition='completed', arrow='completed', shape='completed')
    return validation


def pipeline_text_case(item, worker_index, *, code, command, notify, run, settings):
    """Run the text stage for one figure in the staged pipeline."""
    ident = item['id']
    out = run / 'texts' / ident
    if (out / 'summary.json').exists() and (out / 'final/text.pptx').exists():
        if read(out / 'final/provenance.json')['image_sha256'] != item['source_sha256']:
            raise ValueError('Text resume input changed')
        return
    notify(ident, text='running')
    argv = [
        code / 'full_recovery/text_stage.py',
        '--backend',
        run / 'backends/text',
        '--image',
        item['original'],
        '--output',
        out,
        '--ocr-python',
        settings['text_ocr_python'],
        '--models',
        settings['text_models'],
        '--recognition-mode',
        settings['text_recognition_mode'],
        '--ocr-mode',
        settings['text_ocr_mode'],
        '--geometry-backend',
        settings.get('text_geometry_backend', 'ocr'),
        '--ocr-template-validation',
        settings['text_ocr_template_validation'],
        '--threshold',
        str(settings['text_threshold']),
        '--max-score-drop',
        str(settings['text_max_score_drop']),
        '--ocr-max-side',
        str(settings['text_ocr_max_side']),
    ]
    if settings['text_crop_refine']:
        argv.append('--glm-crop-refine')
    if out.exists():
        argv.append('--resume')
    available = sorted(os.sched_getaffinity(0))
    offset = worker_index * 2
    cpu_set = available[offset : offset + 2] or available[:2]
    command('text_' + ident, argv, affinity=cpu_set)
    notify(ident, text='completed')
