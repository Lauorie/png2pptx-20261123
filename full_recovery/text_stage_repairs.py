"""Two repair steps of the text stage: re-read text occurrences, and refit formulas."""

import argparse
from pathlib import Path


def refit_formula_text(*, args: argparse.Namespace, p: argparse.ArgumentParser, root: Path) -> None:
    # Rendering-environment repair only. Recognition, source bboxes and
    # plain text remain unchanged; measure the existing equations again.
    """Measure the existing formulas again in this rendering environment; recognition is not repeated."""
    import threading
    from shape_integration.common import read, save, sha
    from shape_integration.texts import options
    from shape_integration.texts.equation_recovery import measure_resilient
    from shape_integration.texts.layout import fit
    from shape_integration.texts.export import write
    from shape_integration.texts.equations import render_preview

    if not all((args.text_scene, args.source_image, args.output)):
        p.error('Formula refit requires text scene, source image and output')
    scene = read(args.text_scene)
    rows = scene['texts']
    formulas = [r for r in rows if r.get('kind') == 'formula']
    if args.repair_formula_text:
        from shape_integration.texts.formula_state import adopt
        import re

        selected = {r['id'] for r in formulas if re.search(r'\\texttt\s*\{', r.get('latex', ''))}
        rows = [
            adopt(r, {'latex': r['latex'], 'reason': 'Balanced text-mode conversion repair'})
            if r['id'] in selected
            else r
            for r in rows
        ]
        formulas = [r for r in rows if r['id'] in selected]
    if scene.get('source_sha256') and scene['source_sha256'] != sha(args.source_image):
        raise ValueError('Formula source differs from the text scene')
    args.output.mkdir(parents=True, exist_ok=True)
    slots = threading.Semaphore(1)
    opt = options(read(root / 'config.json'))
    measured, audit = (
        measure_resilient(formulas, args.output / 'equations', slots, opt['render_timeout_seconds'])
        if formulas
        else ({}, [])
    )
    rows = [fit(r, measured[r['id']], opt['font_fit_fraction']) if r['id'] in measured else r for r in rows]
    write(rows, scene['source_size'], args.output / 'text.pptx')
    render_preview(
        args.output / 'text.pptx',
        args.output / 'native_render',
        scene['source_size'],
        opt['render_timeout_seconds'],
    )
    save(
        args.output / 'scene.json',
        {
            **scene,
            'texts': rows,
            'formula_measurement_repair': {
                'source_scene': str(args.text_scene),
                'source_scene_sha256': sha(args.text_scene),
                'formula_ids': list(measured),
                'measurement_audit': audit,
                'model_calls': 0,
                'balanced_text_conversion_repair': args.repair_formula_text,
                'recognition_and_source_boxes_unchanged': True,
            },
        },
    )
    return


def repair_text_occurrences(*, args: argparse.Namespace, p: argparse.ArgumentParser, root: Path) -> None:
    """Read again the text occurrences the first pass left unresolved and fit them."""
    import shutil
    from shape_integration.common import read, save, sha, Runtime
    from shape_integration.texts.layout import fit
    from shape_integration.texts.export import write, retained_images
    from full_recovery.text_occurrences import ground, reconcile_recalls, refit_position
    from full_recovery.text_product import remove_plain_text
    from full_recovery.text_occlusion import select, write_backings
    from PIL import Image

    if not all((args.text_scene, args.source_image, args.output)):
        p.error('Occurrence repair needs text scene, source PNG and output')
    args.output.mkdir(parents=True, exist_ok=True)
    scene = read(args.text_scene)
    text_pptx = args.text_scene.with_name('text.pptx')
    inputs = [args.text_scene, text_pptx, args.source_image]
    if args.paint_on_base:
        inputs.append(args.paint_on_base)
    original_hashes = {str(path): sha(path) for path in inputs}
    with Image.open(args.source_image) as image:
        source = image.convert('RGB')
    if scene['source_size'] != list(source.size):
        raise ValueError('Text source coordinate grid differs')
    rows, changed, audit = ground(scene['texts'], source)
    config = read(root / 'config.json')
    rows = [refit_position(row, fit) if row['id'] in changed else row for row in rows]
    rows, aliases = reconcile_recalls(rows, source)
    dropped = {r['id'] for r in aliases}
    if changed and args.paint_on_base:
        if not all((args.shape_scene, args.shape_styles, args.arrow_scene, args.ownership_plan)):
            p.error('Changed occurrence backings need their existing shape/arrow ownership inputs')
        runtime = Runtime(
            {
                **config,
                'api_concurrency': 4,
                'shape_schema_retries': 1,
                'reasoning_effort': 'low',
                'request_timeout_seconds': 360,
            },
            config['expected_boyue_base_url'],
            '',
        )
        old = {r['id']: r for r in rows}
        selected, fill_audit = select(
            rows,
            read(args.shape_scene),
            read(args.shape_styles),
            read(args.arrow_scene),
            read(args.ownership_plan),
            args.source_image,
            args.output / 'backing_review',
            runtime,
            save,
            retained_images(args.paint_on_base, scene['source_size']),
            review_ids=set(changed),
        )
        rows = [r if r['id'] in changed else old[r['id']] for r in selected]
    else:
        if changed and any(r.get('background_fill') or r.get('background_box_px') for r in rows):
            p.error('Painted occurrence repair needs its existing non-text base to review moved backings')
        fill_audit = {'model_calls': 0, 'unpainted_text_product': not bool(args.paint_on_base)}
    if changed or dropped:
        remove_plain_text(text_pptx, args.output / 'text.pptx', set(changed) | dropped)
        write(
            [r for r in rows if r['id'] in changed],
            scene['source_size'],
            args.output / 'text.pptx',
            base=args.output / 'text.pptx',
        )
        write_backings(args.output / 'text.pptx', rows, scene['source_size'])
    else:
        shutil.copy2(text_pptx, args.output / 'text.pptx')
    save(args.output / 'scene.json', {**scene, 'texts': rows})
    save(
        args.output / 'repair.json',
        {
            'protocol': 'source_grounded_text_occurrences.1',
            'changed_ids': changed,
            'retired_recalls': aliases,
            'observations': audit,
            'backings': fill_audit,
            'source_files_sha256': original_hashes,
            'new_text_recognition_stages': 0,
            'shape_arrow_geometry_edited': False,
            'retained_text_font_size_style_angle_unchanged': True,
        },
    )
    if any(sha(path) != digest for path, digest in original_hashes.items()):
        raise ValueError('Input changed during occurrence repair')
    return
