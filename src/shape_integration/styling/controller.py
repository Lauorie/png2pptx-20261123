"""One case: immutable geometry -> measured lines -> one select -> render -> critic -> one refine -> render.

Phases run as batches. After refinement, review every unit whose crop can see a
changed shape, so a previously accepted neighbour cannot retain stale context.
Pixel measurement along the fixed contour
measures stroke width and proposes line patterns; explicit SAM/RGB visual review
resolves categorical conflicts. The model decides fill, stroke presence and colours.
Model requests are cached by identity, so a
rerun replays completed work and continues at the first missing request.
"""

import copy
import time
from contextlib import nullcontext
from concurrent.futures import as_completed
from pathlib import Path
import numpy as np
from PIL import Image
from shapely.geometry import box as shape_box
from shapely.ops import unary_union
from ..common import read, save, sha, digest, now
from . import rules, occlusion, views, model, grouping, lines
from .geometry import parts, closed, raster, bounds
from .export import export, pattern
from .live import publish
from .native_stroke import NativeFitter, PROTOCOL as NATIVE_PROTOCOL
from .width_limit import limit as limit_width
from .stroke_fit import fit as fit_stroke
import functools
from .controller_steps import apply_style, fit_style_key, observed_order, render_style  # noqa: F401  older modules import them from here
from .controller_rules import rule_styles  # noqa: F401  older modules import them from here
from .controller_overlaps import resolve_overlaps  # noqa: F401  older modules import them from here
from .controller_report import SCHEDULING_PROTOCOL, write_case_report  # noqa: F401  older modules import them from here
from .controller_findings import numeric_findings_only
from .controller_batch import style_batch, style_floor  # noqa: F401  older modules import them from here
from .controller_request import style_lookup, style_request  # noqa: F401  older modules import them from here
from .controller_refinement import (
    affected_review_units,
    commit_refinement,
    order_feedback,
    resolve_pattern_consensus,
    visibility_changes,
)  # noqa: F401  older modules import them from here
from .controller_review import review_and_refine  # noqa: F401  older modules import them from here
from .controller_policy import LINE_PROTOCOL, LINE_REASONS, bounded_units, style_policy, unchanged_styles  # noqa: F401  older modules import them from here
from .controller_select import select_styles  # noqa: F401  older modules import them from here
from .controller_seeded import seeded_case  # noqa: F401  older modules import them from here
from .controller_bind import bind_stage_steps  # noqa: F401  older modules import them from here


def run_case(
    scene,
    source,
    folder,
    runtime,
    options,
    pool,
    render_slots,
    *,
    assets=(),
    selected_objects=None,
    rules_only=False,
    pixel_slots=None,
    progress=lambda *a: None,
    line_evidence=None,
):
    if options.get('semantic_seed_root'):
        return seeded_case(
            assets=assets,
            folder=folder,
            line_evidence=line_evidence,
            options=options,
            pixel_slots=pixel_slots,
            pool=pool,
            progress=progress,
            render_slots=render_slots,
            rules_only=rules_only,
            runtime=runtime,
            scene=scene,
            selected_objects=selected_objects,
            source=source,
        )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table = parts(scene)
    source = Path(source)
    if sha(source) != scene['source_sha256']:
        raise ValueError('Style source pixels do not match geometry')
    line_evidence = line_evidence or options.get('sam_evidence_root')
    fitter = NativeFitter(source, table, line_evidence, scene.get('case_id', 'unknown'), folder)
    supports = {
        k: row for k, row in fitter.evidence['parts'].items() if k in table and any(t['target'] for t in row['tiles'])
    }
    support_identity = fitter.identity
    seeded, seed_identity = unchanged_styles(scene, table, options.get('style_seed_root'), assets)
    identity = {
        'scene_sha256': digest(scene),
        'source_sha256': sha(source),
        'options': options,
        'style_protocol': model.PROTOCOL,
        'component_group_protocol': grouping.PROTOCOL,
        'scheduling_protocol': SCHEDULING_PROTOCOL,
        'line_protocol': LINE_PROTOCOL,
        'line_evidence': support_identity,
        'pdf_crop_protocol': views.PDF_CROP_PROTOCOL,
        'assets_sha256': digest(list(assets)),
        'selected_objects': selected_objects,
        'rules_only': rules_only,
        'model': runtime.config['model'] if runtime else None,
        'timeout': runtime.config.get('request_timeout_seconds') if runtime else None,
        'style_seed': seed_identity,
        'style_policy': style_policy(),
    }
    if (folder / 'identity.json').exists() and read(folder / 'identity.json') != identity:
        raise ValueError('Style case identity changed; create a new run')
    save(folder / 'identity.json', identity)
    save(folder / 'scene_source.json', scene)
    if (folder / 'summary.json').exists():
        existing = read(folder / 'summary.json')
        if existing['state'] in ('completed', 'completed_with_unresolved', 'rules_only'):
            if existing.get('styles_sha256') != sha(folder / 'styles.json'):
                raise ValueError('Saved styles changed')
            return existing
    started = time.monotonic()
    timings = []

    def elapsed(stage: str, beginning: float) -> None:
        timings.append({'stage': stage, 'wall_seconds': time.monotonic() - beginning})
        save(folder / 'timings.json', {'stages': timings, 'elapsed_wall_seconds': time.monotonic() - started})

    selected = {k for k, p in table.items() if selected_objects is None or p['object_id'] in selected_objects}
    if selected_objects and not set(selected_objects) <= {p['object_id'] for p in table.values()}:
        raise ValueError('Selected object has no exportable geometry')
    model_enabled = runtime is not None and not rules_only
    calls = {'relations': 0, 'group': 0, 'select': 0, 'critic': 0, 'refine': 0, 'pattern_observation': 0}

    # 1. Whole-component occlusion; unresolved overlaps retain unknown order.
    progress('relations', 0, len(table))
    stage_start = time.monotonic()
    geoms, relations = occlusion.discover(table, options)
    selected_components = {table[k]['object_id'] for k in selected}
    overlap = [
        p for p in relations['pending'] if p['kind'] == 'partial_overlap' and ({p['a'], p['b']} & selected_components)
    ]
    resolve_overlaps(
        assets=assets,
        calls=calls,
        folder=folder,
        model_enabled=model_enabled,
        options=options,
        overlap=overlap,
        pool=pool,
        relations=relations,
        runtime=runtime,
        scene=scene,
        source=source,
        table=table,
    )
    # Uncertain visual order remains unknown; smaller area is not occlusion evidence.
    relations = occlusion.order(scene, table, relations)
    save(folder / 'occlusion.json', relations)
    elapsed('relations', stage_start)

    # 2. Rules for fill evidence and contour measurement for strokes, front to back.
    stage_start = time.monotonic()
    image = Image.open(source).convert('RGB')
    _unused = None
    asset_masks = (
        []
        if options.get('image_ownership_stage') == 'composition'
        else [shape_box(*a['bbox_2d']) for a in assets if len(a.get('bbox_2d', [])) == 4]
    )

    def excluded(key, current):
        masks = [occlusion.exclusions(key, geoms, relations, current)]
        # Asset bboxes are conservative unknown regions, never claimed exact opaque masks.
        masks.extend(g for g in asset_masks if geoms[key].intersects(g))
        return unary_union(masks)

    lookup = functools.partial(style_lookup, image=image)

    styles = {}
    evidence = {}
    records = {}
    rule_styles(
        evidence=evidence,
        excluded=excluded,
        image=image,
        options=options,
        pixel_slots=pixel_slots,
        progress=progress,
        records=records,
        relations=relations,
        scene=scene,
        selected=selected,
        styles=styles,
        table=table,
    )
    for key, style in seeded.items():
        styles[key] = style
        records[key]['origin'] = 'unchanged_geometry_style_seed'
        records[key]['history'].append({'stage': 'style_seed', 'style': copy.deepcopy(style)})
    save(folder / 'rules.json', evidence)
    elapsed('rules_and_lines', stage_start)

    # 3. Component groups and whole-object units (unchanged protocol).
    stage_start = time.monotonic()
    group_audit = grouping.discover(
        scene,
        source,
        table,
        selected,
        folder / 'component_groups',
        runtime if model_enabled else None,
        options,
        pool,
        assets,
    )
    calls['group'] = len(group_audit['proposals']) if model_enabled else 0
    elapsed('component_groups', stage_start)
    grouped = {k for group in group_audit['groups'] for k in group['members']}
    work_units = []
    for obj in scene['objects'].values():
        keys = [k for k in obj['part_keys'] if k in table and k in selected]
        if keys and not grouped.intersection(keys):
            work_units.append({'id': obj['id'], 'keys': keys, 'root': folder / 'objects' / obj['id'], 'kind': 'object'})
    for group in group_audit['groups']:
        keys = [group['representative']] + [k for k in group['members'] if k != group['representative']]
        work_units.append(
            {
                'id': group['id'],
                'keys': keys,
                'root': folder / 'component_groups' / group['id'],
                'kind': 'shared_component_style',
            }
        )
        for key in keys:
            records[key]['style_group'] = group['id']
    work_units = bounded_units(work_units, options['max_target_parts'])
    save(folder / 'style_units.json', [{**u, 'root': str(u['root'].relative_to(folder))} for u in work_units])

    floor = functools.partial(style_floor, options=options, records=records, styles=styles)

    floor(list(table), 'rules_baseline')

    apply, batch, confirmed_patterns, fit_key, render, snapshots, visual_pattern_feedback = bind_stage_steps(
        assets=assets,
        calls=calls,
        elapsed=elapsed,
        evidence=evidence,
        excluded=excluded,
        fitter=fitter,
        floor=floor,
        folder=folder,
        geoms=geoms,
        image=image,
        lookup=lookup,
        options=options,
        pixel_slots=pixel_slots,
        pool=pool,
        progress=progress,
        records=records,
        relations=relations,
        render_slots=render_slots,
        runtime=runtime,
        scene=scene,
        source=source,
        styles=styles,
        supports=supports,
        table=table,
    )

    checks = {}
    selection_errors = {}
    select_styles(
        apply=apply,
        batch=batch,
        elapsed=elapsed,
        evidence=evidence,
        model_enabled=model_enabled,
        relations=relations,
        seeded=seeded,
        selection_errors=selection_errors,
        table=table,
        work_units=work_units,
    )
    # 5. Render all final first-pass styles once, then critic every unit on it.
    # All semantic styles and observed face orders are now available. Resolve
    # their attached dividers before measuring, using the same order as render.
    relations.update(
        occlusion.order_internal_by_paint(
            scene, table, relations, styles, geoms, options['geometry_tolerance_px'], source=image
        )
    )
    progress('native_fit', 0, len(table))
    stage_start = time.monotonic()
    for i, key in enumerate(table):
        if key not in seeded:
            styles[key] = fit_key(key, styles[key])
        if i % 10 == 0:
            progress('native_fit', i + 1, len(table))
    save(folder / 'rules.json', evidence)
    elapsed('native_fit', stage_start)
    first = render('initial')
    review_and_refine(
        apply=apply,
        assets=assets,
        batch=batch,
        calls=calls,
        checks=checks,
        confirmed_patterns=confirmed_patterns,
        elapsed=elapsed,
        evidence=evidence,
        first=first,
        fit_key=fit_key,
        fitter=fitter,
        floor=floor,
        folder=folder,
        geoms=geoms,
        image=image,
        model_enabled=model_enabled,
        options=options,
        pool=pool,
        records=records,
        relations=relations,
        render=render,
        runtime=runtime,
        scene=scene,
        selected=selected,
        selection_errors=selection_errors,
        source=source,
        styles=styles,
        supports=supports,
        table=table,
        visual_pattern_feedback=visual_pattern_feedback,
        work_units=work_units,
    )
    latest = snapshots[-1]
    if latest['styles'] != styles:
        raise AssertionError('Published snapshot does not hold the final styles')

    summary = write_case_report(
        calls=calls,
        checks=checks,
        evidence=evidence,
        folder=folder,
        group_audit=group_audit,
        grouped=grouped,
        identity=identity,
        latest=latest,
        model_enabled=model_enabled,
        options=options,
        records=records,
        relations=relations,
        scene=scene,
        selected=selected,
        snapshots=snapshots,
        styles=styles,
        supports=supports,
        table=table,
        work_units=work_units,
    )
    progress('completed', len(selected), len(selected))
    return summary
