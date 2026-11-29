"""The paint-on-base step of the text stage: place recovered text over the composed slide."""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple


def composition_rows(scene: Dict[str, Any], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Remove registered duplicates without changing the supplied typography."""
    dropped = set(plan.get('drop_text_ids', ()))
    return [row for row in scene['texts'] if row['id'] not in dropped]


def preview_and_repair(
    *,
    args: Any,
    config: Any,
    grounded_ids: Any,
    original_ids: Any,
    rows: Any,
    select_native_text: Any,
    text_options: Any,
) -> Tuple[Any, Any]:
    """Lay out a preview of every row and repair the rows whose preview does not fit."""
    from full_recovery.math_alphabets import preview_row
    from shape_integration.texts import equation_recovery
    from shape_integration.texts.layout import fit

    repaired = {row['id']: row for row in rows if row['id'] in grounded_ids}
    preview_repairs = []
    for row in rows:
        measurement = row.get('layout', {}).get('measurement', {})
        if (
            row.get('kind') != 'formula'
            or not measurement.get('preview_degraded')
            or measurement.get('math_alphabet_fallback')
            or not preview_row(row)[1]
        ):
            continue
        metric = equation_recovery.runs_preview(row, args.output / 'formula_preview_repair')
        repaired[row['id']] = fit(row, metric, text_options(config)['font_fit_fraction'])
        preview_repairs.append(
            {
                'text_id': row['id'],
                'glyph_changes': metric['math_alphabet_fallback'],
                'native_formula_and_source_box_unchanged': True,
                'preview_remains_explicitly_degraded': True,
            }
        )
    select_native_text(
        args.text_scene.with_name('text.pptx'),
        args.output / 'text.pptx',
        [r for r in rows if r['id'] in original_ids and r['id'] not in repaired],
    )
    return preview_repairs, repaired


def paint_text_on_base(*, args: argparse.Namespace, p: argparse.ArgumentParser, root: Path) -> None:
    """Place the recovered text over a composed slide and write the audited result."""
    from shape_integration.common import read, save, sha, Runtime
    from shape_integration.texts.export import retained_images
    from full_recovery.text_product import select_native_text
    from full_recovery.text_occlusion import select, write_backings

    if not all((args.shape_scene, args.shape_styles, args.arrow_scene, args.source_image)):
        p.error('Composition paint requires original image and shape/style/arrow scenes')
    scene = read(args.text_scene)
    plan = read(args.ownership_plan)
    rows = composition_rows(scene, plan)
    args.output.mkdir(parents=True, exist_ok=True)
    config = read(root / 'config.json')
    # Retry an incomplete/invalid response once; valid visual decisions stay cached.
    config.update(api_concurrency=8, shape_schema_retries=1, reasoning_effort='low', request_timeout_seconds=360)
    if args.reuse_output_root and args.reuse_request_root:
        config.update(
            reuse_output_root=str(args.reuse_output_root),
            reuse_request_roots=[str(r) for r in args.reuse_request_root],
        )
    runtime = Runtime(config, config['expected_boyue_base_url'], '')
    from PIL import Image
    from full_recovery.text_coverage import candidates as coverage_candidates, observe as observe_text_coverage
    from shape_integration.styling.export import render_native
    from shape_integration.texts.layout import fit_all
    from shape_integration.texts import options as text_options
    import threading

    with Image.open(args.source_image) as opened:
        clean = opened.convert('RGB')
    from full_recovery.text_occurrences import ground as ground_occurrences, reconcile_recalls, refit_position

    rows, grounded_ids, grounding = ground_occurrences(rows, clean)
    from shape_integration.texts.layout import fit

    rows = [refit_position(row, fit) if row['id'] in grounded_ids else row for row in rows]
    rows, grounded_aliases = reconcile_recalls(rows, clean)
    save(
        args.output / 'source_occurrence_grounding.json',
        {
            'observations': grounding,
            'changed_ids': grounded_ids,
            'retired_recalls': grounded_aliases,
            'extra_model_stages': 0,
        },
    )
    extra = []
    marks = []
    coverage = {'model_calls': 0, 'added_text': []}
    native = None
    region_rows = []
    region_audit = {'regions': 0}
    if coverage_candidates(clean, rows):
        preview = render_native(
            args.paint_on_base, args.output / 'source_coverage/base/native_render', scene['source_size'], 180
        )
        with Image.open(preview) as opened:
            native = opened.convert('RGB')
        from full_recovery.source_marks import recover as recover_marks

        marks = recover_marks(clean, native, coverage_candidates(clean, rows, native))
        save(args.output / 'source_coverage/source_marks.json', marks)
        known = [*rows, *[{'id': m['id'], 'bbox_2d': m['bbox_2d'], 'font': 'Arial'} for m in marks]]
        # Dense lettering nobody recovered: left out by the text branch as picture-internal, not kept as a picture.
        from full_recovery.text_regions import observe as read_unowned_regions

        region_rows, region_audit = read_unowned_regions(
            clean, coverage_candidates(clean, known, native), known, args.output / 'source_regions', runtime, save
        )
        if region_rows:
            opt = text_options(config)
            opt['native_font_metrics'] = True
            region_rows, errors = fit_all(
                region_rows, args.output / 'source_regions/native_layout', threading.Semaphore(1), opt
            )
            region_audit['native_layout_errors'] = errors
            known = [*known, *region_rows]
        extra, coverage = observe_text_coverage(clean, native, known, args.output / 'source_coverage', runtime, save)
        if extra:
            opt = text_options(config)
            opt['native_font_metrics'] = True
            extra, errors = fit_all(extra, args.output / 'source_coverage/native_layout', threading.Semaphore(1), opt)
            coverage['native_layout_errors'] = errors
            from shape_integration.texts.export import write as write_probe
            from full_recovery.text_coverage import verify_glyphs

            probe = args.output / 'source_coverage/glyph_probe.pptx'
            write_probe(extra, scene['source_size'], probe)
            rendered = render_native(
                probe, args.output / 'source_coverage/glyphs/native_render', scene['source_size'], 180
            )
            with Image.open(rendered) as opened:
                extra, verification = verify_glyphs(clean, opened, extra)
            coverage['glyph_verification'] = verification
            coverage['added_text'] = extra
    extra = [*region_rows, *extra]
    coverage['unowned_regions'] = {k: v for k, v in region_audit.items() if k != 'added_text'}
    original_ids = {r['id'] for r in rows}
    extra_ids = {r['id'] for r in extra}
    rows += extra
    rows, new_aliases = reconcile_recalls(rows, clean)
    grounded_aliases += new_aliases
    extra_ids -= {r['id'] for r in new_aliases}
    extra = [r for r in extra if r['id'] in extra_ids]
    from full_recovery.source_punctuation import candidates as punctuation_candidates, observe as native_punctuation

    punctuation_receipts = []
    glyph_native = None
    if punctuation_candidates(rows):
        if native is None:
            preview = render_native(
                args.paint_on_base, args.output / 'source_punctuation/base/native_render', scene['source_size'], 180
            )
            with Image.open(preview) as opened:
                native = opened.convert('RGB')
        glyph_preview = render_native(
            args.text_scene.with_name('text.pptx'),
            args.output / 'source_punctuation/glyph/native_render',
            scene['source_size'],
            180,
        )
        with Image.open(glyph_preview) as opened:
            glyph_native = opened.convert('RGB')
        rows, punctuation_receipts = native_punctuation(
            clean,
            native,
            rows,
            read(args.shape_scene),
            read(args.shape_styles),
            read(args.arrow_scene),
            plan,
            glyph_native=glyph_native,
        )
        save(
            args.output / 'source_punctuation/native_replacements.json',
            {
                'native_view': str(preview),
                'native_view_sha256': sha(preview),
                'glyph_view': str(glyph_preview),
                'glyph_view_sha256': sha(glyph_preview),
                'source_sha256': sha(args.source_image),
                'receipts': punctuation_receipts,
            },
        )
    rows, review = select(
        rows,
        read(args.shape_scene),
        read(args.shape_styles),
        read(args.arrow_scene),
        plan,
        args.source_image,
        args.output / 'text_occlusion',
        runtime,
        save,
        retained_images(args.paint_on_base, scene['source_size']),
        glyph_native=glyph_native,
    )
    preview_repairs, repaired = preview_and_repair(
        args=args,
        config=config,
        grounded_ids=grounded_ids,
        original_ids=original_ids,
        rows=rows,
        select_native_text=select_native_text,
        text_options=text_options,
    )
    if repaired:
        from shape_integration.texts.export import write as append_repaired

        append_repaired(
            list(repaired.values()), scene['source_size'], args.output / 'text.pptx', base=args.output / 'text.pptx'
        )
        rows = [repaired.get(r['id'], r) for r in rows]
    from full_recovery.source_ellipsis import observe as observe_ellipsis, replace as replace_ellipsis

    ellipses = observe_ellipsis(
        clean,
        rows,
        [r for r in read(args.arrow_scene)['arrows'] if r['id'] not in set(plan.get('drop_arrow_names', []))],
    )
    if extra:
        from shape_integration.texts.export import write as append_native_text

        append_native_text(
            [r for r in rows if r['id'] in extra_ids],
            scene['source_size'],
            args.output / 'text.pptx',
            base=args.output / 'text.pptx',
        )
    if marks:
        from full_recovery.source_marks import append as append_marks

        append_marks(args.output / 'text.pptx', marks, scene['source_size'])
    # All text occurrences, including coverage additions, exist before
    # their source-dot replacement. Appending an ellipsis afterwards would
    # recreate the glyph beside its measured native triplet.
    replace_ellipsis(args.output / 'text.pptx', ellipses, scene['source_size'])
    ellipsis_aliases = {ident for mark in ellipses for ident in mark.get('duplicate_text_ids', [])}
    rows = [row for row in rows if row['id'] not in ellipsis_aliases]
    review['native_text_product_preserved'] = not bool(repaired)
    review['formula_preview_repairs'] = preview_repairs
    review['source_occurrence_grounding'] = {
        'changed_ids': grounded_ids,
        'retired_recalls': grounded_aliases,
        'observations': grounding,
        'extra_model_stages': 0,
    }
    review['source_text_coverage'] = coverage
    review['native_source_marks'] = marks
    review['source_ellipsis'] = ellipses
    review['removed_source_ellipsis_aliases'] = sorted(ellipsis_aliases)
    review['native_punctuation_replacements'] = punctuation_receipts
    review['removed_native_punctuation_duplicates'] = [
        r['text_id'] for r in punctuation_receipts if r['action'] == 'retire_duplicate_text'
    ]
    if repaired or extra or marks or ellipses or review['removed_native_punctuation_duplicates']:
        review['text_geometry_and_typography_unchanged'] = False
    write_backings(args.output / 'text.pptx', rows, scene['source_size'])
    from full_recovery.text_bounds import clamp_small_text_overflow, normalize_native_text_frames

    review['native_text_frame_normalizations'] = normalize_native_text_frames(
        args.output / 'text.pptx', scene['source_size'], texts=rows
    )
    adjustments = clamp_small_text_overflow(args.output / 'text.pptx', scene['source_size'], texts=rows)
    for change in adjustments:
        row = next(r for r in rows if r['id'] == change['text_id'])
        row['frame_px'] = [*change['after_xy_px'], *row['frame_px'][2:]]
    review['text_frame_adjustments'] = adjustments
    if adjustments:
        review['text_geometry_and_typography_unchanged'] = False
    save(args.output / 'scene.json', {**scene, 'texts': rows, 'native_source_marks': marks})
    save(args.output / 'composition.json', {**review, 'removed_duplicate_ids': plan.get('drop_text_ids', [])})
    return
