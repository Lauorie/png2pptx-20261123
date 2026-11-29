"""Compose one figure from its finished branches: ownership, pictures, text, then the slide."""

from typing import Any, Dict, List, Tuple
import json
from pathlib import Path
import shutil
import time
from .compose import merge, sha, COMPOSITION_PROTOCOL


def read(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def save(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def paint_text_and_residual(
    *,
    cid: Any,
    command: Any,
    folder: Path,
    item: Dict[str, Any],
    notify: Any,
    paths: Any,
    reuse_arguments: Any,
    run: Any,
    selected: Any,
    settings: Any,
) -> Tuple[List[Any], Any]:
    """Paint the selected text, merge it into the combined deck and recover what is still missing as pictures; return the residual and the merge result."""
    command(
        cid,
        'text_paint',
        [
            '--backend',
            run / 'backends/text',
            '--paint-on-base',
            folder / 'images.pptx',
            '--text-scene',
            paths['text_scene'],
            '--source-image',
            item['original'],
            '--shape-scene',
            paths['shape_scene'],
            '--shape-styles',
            paths['shape_styles'],
            '--arrow-scene',
            paths['arrow_scene'],
            '--ownership-plan',
            folder / 'ownership.json',
            '--output',
            selected,
            *reuse_arguments(settings, run),
        ],
    )
    second = merge(folder / 'images.pptx', [('text', selected / 'text.pptx')], folder / 'combined.pptx')
    notify(cid, stage='rendering')
    command(
        cid,
        'render',
        [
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
    # Whatever no branch recovered is kept as a picture of the source.
    residual = []
    if settings.get('source_residual_pictures', True):
        from .residual import recover_missing

        try:
            residual = recover_missing(
                folder / 'combined.pptx', Path(item['original']), folder / 'native/native.png', folder / 'residual'
            )
        except (OSError, ValueError, KeyError) as exc:
            save(folder / 'residual_failure.json', {'error': str(exc)})
    if residual:
        notify(cid, stage='rendering_residual')
        try:
            command(
                cid,
                'render_residual',
                [
                    '--backend',
                    run / 'backends/text',
                    '--render-pptx',
                    folder / 'combined.pptx',
                    '--output',
                    folder / 'native_residual',
                    '--size',
                    *item['source_size'],
                ],
            )
            shutil.copy2(folder / 'native_residual/native.png', folder / 'native/native.png')
        except (RuntimeError, OSError) as exc:
            # The deck already holds the pictures; only its preview is one render behind.
            save(folder / 'residual_failure.json', {'error': str(exc), 'preview_shows_residual_pictures': False})
    return residual, second


def choose_ownership(
    *,
    choose_native: Any,
    choose_texture: Any,
    cid: Any,
    editor: Any,
    extract: Any,
    folder: Path,
    item: Dict[str, Any],
    paths: Any,
    reconcile: Any,
    record: Dict[str, Any],
    runtime: Any,
    settings: Any,
    surviving_scene: Any,
) -> Tuple[Any, Any, Any]:
    """Read the branch products of the case, choose between native shapes and images, and reconcile them into a plan."""
    scene = read(paths['shape_scene'])
    style_data = read(paths['shape_styles'])
    styles = {k: v['style'] for k, v in style_data['parts'].items()}
    arrows = read(paths['arrow_scene'])
    texts = read(paths['text_scene'])
    from .native_paint import bind as bind_native_paint

    arrows, paint_receipt = bind_native_paint(arrows, paths['arrow_pptx'])
    save(folder / 'native_arrow_paint.json', paint_receipt)
    registered = extract(Path(settings['source_project']), item, paths['image_registry'], folder / 'images')
    cached = []
    if settings.get('reuse_assets_from'):
        cached_marker = Path(settings['reuse_assets_from']) / 'cases' / cid / 'completed.json'
        previous = read(cached_marker) if cached_marker.is_file() else None
        # A changed branch is a cache miss, not a composition failure.
        # The normal asset review below establishes the current scope.
        if previous:
            cached = previous['ownership']['texture_fallback']['assets']
            if previous['sources']['sha256'] != record['sha256']:
                # Independent registered images do not depend on native
                # shape geometry. Their source/crop/text/edit contracts and
                # bytes are still checked by the current asset review.
                cached = [
                    a
                    for a in cached
                    if a.get('registry_ids')
                    and not a.get('replace_parts')
                    and not a.get('edit', {}).get('separate_foreground_parts')
                    and not a.get('edit', {}).get('preserved_native_frames')
                ]
    texture = choose_texture(
        scene,
        styles,
        arrows['arrows'],
        texts['texts'],
        item['original'],
        paths['shape_preview'],
        folder / 'texture_fallback',
        runtime,
        images=registered,
        editor=editor,
        cached_assets=cached,
        defer_cleanup=True,
        preserve_icon_pixels=True,
    )
    save(folder / 'texture_fallback/proposed_ownership.json', texture)
    active = surviving_scene(scene, texture)
    texture['proposed_drop_arrow_names'] = texture.get('drop_arrow_names', [])
    texture['drop_arrow_names'] = []
    kept_arrows = arrows['arrows']
    quality = choose_native(
        active,
        styles,
        kept_arrows,
        item['original'],
        paths['shape_pptx'],
        paths['arrow_pptx'],
        folder / 'ownership_quality',
        runtime,
        assets=texture.get('assets', ()),
        texts=texts['texts'],
    )
    # Only image pixels consume this early plan. The final plan below
    # always reconciles the actual assets, shapes, arrows and text.
    plan = (
        reconcile(scene, style_data, arrows, texts, item['original'], quality=quality, texture=texture)
        if texture['assets']
        else {'drop_arrow_names': []}
    )
    from .asset_occlusion import reconcile as asset_occlusion

    image_order, image_audit = asset_occlusion(
        texture['assets'], arrows['arrows'], item['original'], plan['drop_arrow_names'], texts['texts']
    )
    plan['image_source_occlusion_order'] = image_order
    from .image_realization import realize

    realize(texture, scene, styles, item['original'], plan, editor)
    if texture.get('realization_failures'):
        save(folder / 'ownership_quality/before_image_fallback_audit.json', quality)
        quality = choose_native(
            surviving_scene(scene, texture),
            styles,
            arrows['arrows'],
            item['original'],
            paths['shape_pptx'],
            paths['arrow_pptx'],
            folder / 'ownership_quality_after_image_fallback',
            runtime,
            assets=texture.get('assets', ()),
            texts=texts['texts'],
        )
        quality['source_ledger_root'] = 'ownership_quality_after_image_fallback'
        quality['image_realization_failures'] = texture['realization_failures']
        save(folder / 'ownership_quality/audit.json', quality)
    # Final ownership consumes only realized images. This is deterministic
    # bookkeeping, not another model choice; failed assets retain native
    # content, successful ones retire exactly their reviewed replacements.
    plan = reconcile(scene, style_data, arrows, texts, item['original'], quality=quality, texture=texture)
    image_order, image_audit = asset_occlusion(
        texture['assets'], arrows['arrows'], item['original'], plan['drop_arrow_names'], texts['texts']
    )
    for ident, spec in image_order.items():
        target = plan['arrows_between_shape_parts'].setdefault(ident, {'before': [], 'after': []})
        for side, refs in spec.items():
            target[side] = sorted(set(target.get(side, [])) | set(refs))
    plan['image_source_occlusion_audit'] = image_audit
    save(folder / 'texture_fallback/audit.json', texture)
    save(folder / 'ownership.json', plan)
    return plan, quality, texture


def compose_case(
    record,
    *,
    Image,
    ImageDraw,
    choose_native,
    choose_texture,
    code,
    command,
    commit_assets,
    editor,
    extract,
    notify,
    reconcile,
    run,
    runtime,
    settings,
    surviving_scene,
):
    """Compose one figure from its finished branches: ownership, pictures, text, then the slide."""
    item = record['item']
    cid = item['id']
    paths = {k: Path(p) for k, p in record['paths'].items()}
    folder = run / 'cases' / cid
    folder.mkdir(exist_ok=True)
    marker = folder / 'completed.json'
    for key, p in paths.items():
        if sha(p) != record['sha256'][key]:
            raise ValueError('Input product changed: ' + cid + '/' + key)
    if marker.exists():
        done = read(marker)
        if done['composition_protocol'] != COMPOSITION_PROTOCOL or sha(folder / 'combined.pptx') != done['pptx_sha256']:
            raise ValueError('Completed composition changed')
        notify(cid, state='completed')
        return done
    notify(cid, state='running', stage='ownership')
    # Stroke colour, width and dash are visible facts: read them from the source.
    from .arrow_restyle import restyled
    from .replay_composition import reuse_arguments

    branch_paths = dict(paths)  # the branches' own files, checked again after composition
    paths.update(restyled(paths, Path(item['original']), folder / 'arrow_style', settings, code))
    plan, quality, texture = choose_ownership(
        choose_native=choose_native,
        choose_texture=choose_texture,
        cid=cid,
        editor=editor,
        extract=extract,
        folder=folder,
        item=item,
        paths=paths,
        reconcile=reconcile,
        record=record,
        runtime=runtime,
        settings=settings,
        surviving_scene=surviving_scene,
    )
    shape_pptx = paths['shape_pptx']
    if texture.get('native_patterns'):
        from .texture_fallback import apply_patterns

        shape_pptx = apply_patterns(shape_pptx, folder / 'native_patterns.pptx', texture['native_patterns'])
    placed = commit_assets(shape_pptx, folder / 'asset_shapes.pptx', texture['assets'], item['source_size'])
    shape_pptx = folder / 'asset_shapes.pptx'
    first = merge(
        shape_pptx,
        [('arrows', paths['arrow_pptx'])],
        folder / 'vectors.pptx',
        exclude_base_names=plan['drop_shape_names'],
        suppress_base_segments=plan['shape_segment_suppression'],
        suppress_base_subpaths=plan['shape_subpath_suppression'],
        exclude_names={'arrows': plan['drop_arrow_names']},
        between_objects={'arrows': plan['arrows_between_shape_parts']},
        suppress_round_terminals={'arrows': plan.get('arrow_round_terminal_suppression', {})},
    )
    notify(cid, stage='images')
    shutil.copy2(folder / 'vectors.pptx', folder / 'images.pptx')
    save(folder / 'images/validation.json', {'assets': texture['assets'], 'placement': placed})
    notify(cid, stage='text_paint')
    selected = folder / 'selected_text'
    residual, second = paint_text_and_residual(
        cid=cid,
        command=command,
        folder=folder,
        item=item,
        notify=notify,
        paths=paths,
        reuse_arguments=reuse_arguments,
        run=run,
        selected=selected,
        settings=settings,
    )
    with Image.open(item['original']) as im:
        original = im.convert('RGB')
    with Image.open(folder / 'native/native.png') as im:
        restored = im.convert('RGB')
    w = min(1400, original.width)
    h = round(original.height * w / original.width)
    panel = Image.new('RGB', (w * 2, h + 28), 'white')
    d = ImageDraw.Draw(panel)
    panel.paste(original.resize((w, h)), (0, 28))
    panel.paste(restored.resize((w, h)), (w, 28))
    d.text((8, 8), cid + ' SOURCE', fill='black')
    d.text((w + 8, 8), 'RECOVERED PPT', fill='black')
    panel.save(folder / 'comparison.png')
    for key, p in branch_paths.items():
        if sha(p) != record['sha256'][key]:
            raise ValueError('Input product modified during composition')
    done = {
        'id': cid,
        'composition_protocol': COMPOSITION_PROTOCOL,
        'pptx_sha256': sha(folder / 'combined.pptx'),
        'sources': record,
        'stage_sources_unchanged': True,
        'native_rendered': True,
        'visual_accuracy_verified': False,
        'shape_geometry_refitted': False,
        'shape_type_reclassified': False,
        'sam_requests': 0,
        'vectors': first,
        'text_composition': second,
        'ownership': plan,
        'text_paint': read(selected / 'composition.json'),
        'at': time.time(),
    }
    done['composition_ownership_complete'] = bool(quality.get('line_ownership_complete'))
    done['source_residual_pictures'] = [list(box) for box in residual]
    dest = run / 'delivery' / cid
    dest.mkdir(exist_ok=True)
    for source, name in [
        (folder / 'combined.pptx', 'combined.pptx'),
        (folder / 'native/native.png', 'preview.png'),
        (folder / 'comparison.png', 'comparison.png'),
    ]:
        shutil.copy2(source, dest / name)
    save(marker, done)
    save(dest / 'validation.json', done)
    notify(cid, state='completed', stage='completed')
    print('COMPOSED', cid, flush=True)
    return done
